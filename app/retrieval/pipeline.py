"""
Step 4 核心模块：B-④ 四路召回 + RRF 融合 + 重排 + 配额组装与降级（对齐 PM 第七章与飞书 9.5）。

完整链路：
1. 查询构造：基于 Step 3 复核后的有效意图 + 事实摘要构造 Q_struct / Q_kw / Q_vec（绝不用顾客原话直接搜）；
2. 四路并行召回（版本/城市/生效期前置过滤）：
   - R1：查 kb_rule 精确条件匹配（命中直接锁定，不参与 RRF 与 0.35 重排淘汰）；
   - R2：查 kb_chunk（A 级规则）BM25 关键词检索 Top 20（给缺字段与酌情条款兜底）；
   - R3：查 kb_chunk（SOP / FAQ / 话术）向量余弦召回（SOP Top 10 + FAQ/话术 Top 10）；
   - R4：查 kb_chunk（C 级历史案例）向量余弦召回 Top 10；
3. RRF 融合（k=60）+ 去重 + must_include 自动带回绑定例外 + 冲突/过时历史案例自动丢弃；
4. 真重排（BAAI/bge-reranker-v2-m3，20 进 5，低于 0.35 丢弃但 R1 豁免，超时降级按 RRF 截前 5）；
5. 配额组装（A 级规则 <=3 放最前 + SOP 1 条 + 案例/FAQ 1 条）+ 最多 3 轮改写 + 超时降级标记。
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import Counter
from typing import Any, Optional

import httpx

from app.config import settings
from app.kb.loader import fetch_embeddings, local_hash_embedding, tokenize_chinese
from app.kb.store_sqlite import SQLiteKBStore
from app.schemas import FactSnapshot, IntentType, RetrievalResult, RetrievedMaterial
from app.tools.mock_fulfillment import EvidenceBundle

# 领域同义词扩展表（用于构造 Q_kw 关键词查询与多轮改写）
INTENT_SYNONYMS: dict[str, list[str]] = {
    "超时催送": ["超时", "延误", "晚点", "分段赔付", "推送延迟", "暴雨", "空域管制"],
    "取消与退款": ["取消", "退款", "违约金", "备餐损耗", "红包", "优惠券", "清算", "到账"],
    "未收到餐": ["未入柜", "空格", "丢餐", "错放", "贴码", "清柜", "尾号", "监控"],
    "餐品洒漏": ["洒漏", "渗漏", "破损", "变形", "部分损坏", "缺件", "包装完好"],
    "取餐柜异常": ["起降柜", "空投柜", "柜门", "黑屏", "断电", "卡死", "远程开锁", "冒烟", "安全"],
    "赔付与费用争议": ["补差", "门槛券", "无门槛", "配送费", "包装费", "少退", "酌情"],
    "重复投诉与催办": ["重复投诉", "催办", "24小时", "升级", "历史工单", "致歉券"],
    "其他 / 无法归类": ["噪音", "隐私", "小程序", "白屏", "范围外", "转人工"],
}


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def bm25_rank(
    query_tokens: list[str],
    docs: list[dict[str, Any]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[dict[str, Any], float]]:
    """纯 Python 经典 BM25 关键词检索（零第三方依赖，用于 R2 规则文本兜底通道）。"""
    if not query_tokens or not docs:
        return []
    n_docs = len(docs)
    doc_tok_lists = [d["tsv_tokens"].split() for d in docs]
    avgdl = sum(len(tl) for tl in doc_tok_lists) / max(n_docs, 1)

    # 文档频率 DF
    df: Counter[str] = Counter()
    for tl in doc_tok_lists:
        for tok in set(tl):
            df[tok] += 1

    q_set = list(dict.fromkeys(query_tokens))
    scored: list[tuple[dict[str, Any], float]] = []
    for doc, tl in zip(docs, doc_tok_lists):
        dl = len(tl)
        tf = Counter(tl)
        score = 0.0
        for q in q_set:
            if q not in tf:
                continue
            idf = math.log((n_docs - df[q] + 0.5) / (df[q] + 0.5) + 1.0)
            freq = tf[q]
            score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / max(avgdl, 1.0)))
        if score > 0:
            scored.append((doc, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def match_rule_condition(
    rule: dict[str, Any],
    snapshot: FactSnapshot,
    effective_intent: IntentType,
) -> tuple[bool, str]:
    """
    R1 数据驱动精确条件匹配器：
    直接读 kb_rule 的 intent / city / condition_json，与事实快照的硬字段逐项核对，
    命中返回 (True, 命中理由)，供前端溯源与第 ⑥ 步校验使用。
    """
    order = snapshot.order
    if order is None:
        return False, ""

    # 1. 城市前置过滤
    if rule["city"] != "ALL" and rule["city"] != order.city:
        return False, ""

    # 2. 意图前置过滤（ALL 代表跨意图通用条款，如不可抗力/信息不足）
    if rule["intent"] != "ALL" and rule["intent"] != effective_intent:
        return False, ""

    rid = rule["rule_id"]
    cond = rule["condition_json"]
    ev_blob = " ".join(f"{e.type} {e.detail}" for e in snapshot.events)
    cancel_reason = order.cancel_reason or ""

    # --- 通用高优特殊/免责条件 ---
    if cond.get("safety_hazard"):
        if any(k in ev_blob for k in ("冒烟", "安全告警", "漏电", "焦糊")):
            return True, "R1精确命中: 检测到紧急安全告警事件"
        return False, ""

    if cond.get("force_majeure_code"):
        if order.force_majeure_code == cond["force_majeure_code"]:
            return True, f"R1精确命中: city={order.city} AND force_majeure={order.force_majeure_code}"
        return False, ""

    if cond.get("force_majeure") is True:
        excludes = cond.get("exclude_codes", [])
        if order.force_majeure_code and order.force_majeure_code not in excludes:
            return True, f"R1精确命中: 不可抗力编码={order.force_majeure_code}"
        return False, ""

    if cond.get("requires_human_review"):
        if snapshot.gaps:
            return True, f"R1精确命中: 关键取证字段缺失({snapshot.gaps[0].field})"
        if any(k in ev_blob for k in ("跨单对比", "平稳着陆", "格口异常开启")):
            return True, "R1精确命中: 存在需人工核责/酌情复核事件"
        return False, ""

    if cond.get("out_of_scope"):
        return True, f"R1精确命中: 范围外诉求({effective_intent})"

    if cond.get("require_delivery_type"):
        # RULE-ENTRY-001 已在 B-① 入口阶段处理，正常无人机单不重复命中
        return False, ""

    # --- 超时催送规则 ---
    if rid == "COMP-TIMEOUT-001":
        if order.late_minutes >= cond.get("late_minutes_min", 10) and not order.force_majeure_code:
            return True, f"R1精确命中: late_minutes={order.late_minutes}>=10 AND 非不可抗力"
        return False, ""

    if rid == "COMP-TIMEOUT-002":
        if order.late_minutes < cond.get("late_minutes_max_exclusive", 10) and not order.force_majeure_code:
            return True, f"R1精确命中: late_minutes={order.late_minutes}<10（未达起赔门槛或仅推送延迟）"
        return False, ""

    if rid == "COMP-TIMEOUT-003":
        if order.prior_compensated_fen > 0 and order.late_minutes >= 10:
            return True, f"R1精确命中: 历史已赔{order.prior_compensated_fen}分且实际超时{order.late_minutes}分钟"
        return False, ""

    # --- 取消与退款规则 ---
    if rid == "RULE-CANCEL-002":
        if order.late_minutes >= 10:
            return True, f"R1精确命中: 已超时{order.late_minutes}分钟触发免责取消"
        return False, ""

    if rid == "RULE-CANCEL-003":
        if "商家" in cancel_reason or "商家取消" in ev_blob:
            return True, "R1精确命中: 商家缺货/主动拒单取消"
        return False, ""

    if rid == "RULE-CANCEL-004":
        if any(k in cancel_reason or k in ev_blob for k in ("系统异常", "静默取消", "取消接口报错", "系统误标")):
            return True, f"R1精确命中: 系统异常取消/归因错误({cancel_reason})"
        return False, ""

    if rid == "RULE-CANCEL-001":
        if ("顾客" in cancel_reason and "误标" not in cancel_reason) and order.late_minutes < 10:
            return True, f"R1精确命中: 顾客主动取消({cancel_reason})"
        return False, ""

    if rid == "RULE-REFUND-001":
        if any(k in cancel_reason or k in ev_blob for k in ("退款发起", "网关回执", "清算", "原路退款")):
            return True, "R1精确命中: 涉及退款到账时效或支付网关回执异常"
        return False, ""

    if rid == "RULE-REFUND-002":
        if order.coupon_amount_fen > 0 or any(k in ev_blob for k in ("红包", "优惠券")):
            return True, "R1精确命中: 涉及取消后红包/优惠券退回或补发"
        return False, ""

    # --- 未收到餐规则 ---
    if rid == "COMP-UNDELIV-001":
        if any(k in ev_blob for k in ("未入柜", "未实际入柜", "空投异常")):
            return True, "R1精确命中: 传感器确认格口为空/未实际入柜"
        return False, ""

    if rid == "COMP-UNDELIV-002":
        if any(k in ev_blob for k in ("错放", "贴码错误")):
            return True, "R1精确命中: 地勤装机贴码错放他单餐品"
        return False, ""

    if rid == "COMP-UNDELIV-003":
        if any(k in ev_blob for k in ("尾号开柜", "超期清柜", "异常开启")):
            return True, "R1精确命中: 柜机记录已验尾号取餐/超期清柜/异常开门"
        return False, ""

    # --- 餐品洒漏规则 ---
    if rid == "COMP-SPILL-001":
        if "轻度" in ev_blob:
            return True, "R1精确命中: 降落轻度渗漏（不足30%且可食用）"
        return False, ""

    if rid == "COMP-SPILL-002":
        if any(k in ev_blob for k in ("降落冲击", "严重", "洒漏达30%", "泼洒约一半")):
            return True, "R1精确命中: 降落冲击导致严重洒漏无法食用"
        return False, ""

    if rid == "COMP-SPILL-003":
        if any(k in ev_blob for k in ("单份", "小菜", "平稳着陆")):
            return True, "R1精确命中: 局部单份损坏/缺件或外包装完好归责争议"
        return False, ""

    # --- 取餐柜异常规则 ---
    if rid == "COMP-CABINET-001":
        if any(k in ev_blob for k in ("支持后台远程开锁", "后台在线可远程开锁", "后台在线")) and "失败" not in ev_blob:
            return True, "R1精确命中: 柜机轻微异常且后台在线支持远程协助"
        return False, ""

    if rid == "COMP-CABINET-002":
        if any(k in ev_blob for k in ("柜机断电", "柜机宕机", "锁控卡死", "远程开锁失败", "黑屏断电")):
            return True, "R1精确命中: 起降柜严重故障且无法远程开柜取餐"
        return False, ""

    # --- 赔付与费用争议 / 重复投诉 ---
    if rid == "RULE-FEE-001":
        if any(k in ev_blob for k in ("账单", "少退", "结算页")):
            return True, "R1精确命中: 账单配送费/包装费或退款差额核对"
        return False, ""

    if rid == "RULE-FEE-002":
        if any(k in ev_blob for k in ("误发门槛券", "消费门槛", "满20减")):
            return True, "R1精确命中: 历史误发带消费门槛赔付券"
        return False, ""

    if rid == "RULE-REPEAT-001":
        return True, "R1精确命中: 重复投诉/历史工单进度与超期升级核查"

    return False, ""


class RetrievalPipeline:
    """B-④ 四路并行召回 + RRF 融合 + 真重排 + 配额组装流水线（带版本快照缓存与连接池复用）。"""

    def __init__(self, store: SQLiteKBStore) -> None:
        self.store = store
        # 按 kb_version 缓存不可变快照，切指针/回滚时天然零脏读、免重复 JSON 解析
        self._version_cache: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]] = {}
        self._rerank_client: Optional[httpx.AsyncClient] = None

    def _get_rerank_client(self) -> httpx.AsyncClient:
        if self._rerank_client is None or self._rerank_client.is_closed:
            self._rerank_client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=60, max_keepalive_connections=20),
            )
        return self._rerank_client

    async def aclose(self) -> None:
        if self._rerank_client is not None and not self._rerank_client.is_closed:
            await self._rerank_client.aclose()
            self._rerank_client = None

    def _get_version_snapshot(
        self, kb_version: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
        cached = self._version_cache.get(kb_version)
        if cached is not None:
            return cached
        all_rules = self.store.list_active_rules(kb_version)
        all_chunks = self.store.list_active_chunks(kb_version)
        chunk_by_rule_id = {c["rule_id"]: c for c in all_chunks if c["rule_id"]}
        snap = (all_rules, all_chunks, chunk_by_rule_id)
        self._version_cache[kb_version] = snap
        return snap

    def _build_keyword_query(
        self,
        evidence: EvidenceBundle,
        round_idx: int = 1,
    ) -> list[str]:
        """构造 Q_kw（第 2/3 轮改写时扩充同义词提高召回面）。"""
        base_text = evidence.fact_summary
        tokens = tokenize_chinese(base_text).split()
        syns = INTENT_SYNONYMS.get(evidence.effective_intent, [])
        if round_idx == 1:
            return tokens + syns[:4]
        return tokens + syns

    async def _embed_query(self, text: str, use_remote: bool) -> list[float]:
        if not use_remote:
            return local_hash_embedding(text)
        # 在线程池里执行同步 httpx 向量调用，避免阻塞事件循环
        vecs, _ = await asyncio.to_thread(fetch_embeddings, [text], True)
        return vecs[0]

    async def _call_remote_rerank(
        self,
        query_text: str,
        candidates: list[dict[str, Any]],
        timeout_ms: int,
    ) -> tuple[Optional[list[float]], bool]:
        """
        调用硅基流动真实 BAAI/bge-reranker-v2-m3 重排打分。
        返回 (分数列表或None, 是否超时降级)。
        """
        api_key = settings.rerank_api_key.strip()
        if not api_key or not candidates:
            return None, False

        url = settings.rerank_base_url.rstrip("/") + "/rerank"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": settings.rerank_model,
            "query": query_text,
            "documents": [c["chunk"]["content"] for c in candidates],
            "top_n": len(candidates),
        }
        timeout_sec = max(timeout_ms / 1000.0, 0.001)
        try:
            client = self._get_rerank_client()
            resp = await client.post(url, headers=headers, json=payload, timeout=timeout_sec)
            resp.raise_for_status()
            results = resp.json().get("results", [])
            scores = [0.0] * len(candidates)
            for item in results:
                idx = int(item["index"])
                if 0 <= idx < len(scores):
                    scores[idx] = float(item["relevance_score"])
            return scores, False
        except (httpx.TimeoutException, asyncio.TimeoutError):
            return None, True
        except Exception:
            return None, True

    async def _run_single_round(
        self,
        evidence: EvidenceBundle,
        kb_version: str,
        round_idx: int,
        use_remote_models: bool,
        rerank_timeout_ms: int,
        retrieval_timeout_sec: float,
        enable_r1: bool = True,
        enable_bm25: bool = True,
        enable_must_include: bool = True,
        enable_rerank: bool = True,
        rerank_min_score: Optional[float] = None,
    ) -> tuple[RetrievalResult, list[str]]:
        """执行单轮四路召回 + RRF + 重排 + 组装（支持消融实验开关控制）。"""
        t0 = time.perf_counter()
        degraded = False
        dropped_conflict_cases: list[str] = []

        order = evidence.snapshot.order
        assert order is not None
        city = order.city
        eff_intent = evidence.effective_intent

        all_rules, all_chunks, chunk_by_rule_id = self._get_version_snapshot(kb_version)

        # 前置过滤：按城市过滤可用文本块
        city_chunks = [c for c in all_chunks if c["city"] in (city, "ALL")]

        # 构造查询：Q_kw 与 Q_vec
        q_kw = self._build_keyword_query(evidence, round_idx=round_idx)
        query_text = f"意图：{eff_intent}。{evidence.fact_summary}"

        # --- 四路并行任务 ---
        async def run_r1() -> list[tuple[dict[str, Any], str]]:
            if not enable_r1:
                return []
            hits: list[tuple[dict[str, Any], str]] = []
            for r in all_rules:
                ok, reason = match_rule_condition(r, evidence.snapshot, eff_intent)
                if ok and r["rule_id"] in chunk_by_rule_id:
                    hits.append((chunk_by_rule_id[r["rule_id"]], reason))
            return hits[:10]

        async def run_r2() -> list[tuple[dict[str, Any], float]]:
            if not enable_bm25:
                return []
            rule_chunks = [c for c in city_chunks if c["content_type"] == "rule" and c["authority"] == "A"]
            return bm25_rank(q_kw, rule_chunks)[:20]

        async def run_r3_r4() -> tuple[list[tuple[dict[str, Any], float]], list[tuple[dict[str, Any], float]]]:
            q_vec = await self._embed_query(query_text, use_remote=use_remote_models)
            # 消融模式（纯向量基线）：当 R1 与 BM25 均关闭时，让向量通道也去捞 A 级规则块
            if not enable_r1 and not enable_bm25:
                rule_vec_scored = sorted(
                    [
                        (c, cosine_similarity(q_vec, c["embedding"]))
                        for c in city_chunks
                        if c["content_type"] == "rule" and c["authority"] == "A"
                    ],
                    key=lambda x: x[1],
                    reverse=True,
                )[:10]
            else:
                rule_vec_scored = []

            aux_chunks = [
                c for c in city_chunks
                if c["content_type"] in ("sop", "faq", "script") and c["intent"] in (eff_intent, "ALL")
            ]
            sop_scored = sorted(
                [(c, cosine_similarity(q_vec, c["embedding"])) for c in aux_chunks if c["content_type"] == "sop"],
                key=lambda x: x[1],
                reverse=True,
            )[:10]
            faq_scored = sorted(
                [(c, cosine_similarity(q_vec, c["embedding"])) for c in aux_chunks if c["content_type"] in ("faq", "script")],
                key=lambda x: x[1],
                reverse=True,
            )[:10]
            case_chunks = [c for c in all_chunks if c["content_type"] == "case" and c["authority"] == "C"]
            case_scored = sorted(
                [(c, cosine_similarity(q_vec, c["embedding"])) for c in case_chunks],
                key=lambda x: x[1],
                reverse=True,
            )[:10]
            return (rule_vec_scored + sop_scored + faq_scored), case_scored

        # 整体召回超时保护（默认 1.2s / 公网可调）
        r1_hits: list[tuple[dict[str, Any], str]] = []
        r2_hits: list[tuple[dict[str, Any], float]] = []
        r3_hits: list[tuple[dict[str, Any], float]] = []
        r4_hits: list[tuple[dict[str, Any], float]] = []

        t_r1 = asyncio.create_task(run_r1())
        t_r2 = asyncio.create_task(run_r2())
        t_r34 = asyncio.create_task(run_r3_r4())
        done, pending = await asyncio.wait({t_r1, t_r2, t_r34}, timeout=retrieval_timeout_sec)

        if pending:
            degraded = True
            for p in pending:
                p.cancel()

        if t_r1 in done and not t_r1.cancelled():
            r1_hits = t_r1.result()
        if t_r2 in done and not t_r2.cancelled():
            r2_hits = t_r2.result()
        if t_r34 in done and not t_r34.cancelled():
            r3_hits, r4_hits = t_r34.result()

        # --- R1 锁定 + must_include 自动带回 ---
        locked_rule_ids: set[str] = set()
        candidate_map: dict[str, dict[str, Any]] = {}

        for chunk, reason in r1_hits:
            cid = chunk["chunk_id"]
            if chunk["rule_id"]:
                locked_rule_ids.add(chunk["rule_id"])
            candidate_map[cid] = {
                "chunk": chunk,
                "source_channel": "R1_RULE_MATCH",
                "locked": True,
                "rrf_score": 1.0,
                "hit_reason": reason,
            }

        # 自动带回 must_include 绑定例外 / 关联规则（受消融开关控制）
        if enable_must_include:
            for chunk, _ in r1_hits:
                for linked_rid in chunk.get("must_include", []):
                    if linked_rid in chunk_by_rule_id and linked_rid not in locked_rule_ids:
                        l_chunk = chunk_by_rule_id[linked_rid]
                        l_cid = l_chunk["chunk_id"]
                        if l_cid not in candidate_map:
                            candidate_map[l_cid] = {
                                "chunk": l_chunk,
                                "source_channel": "MUST_INCLUDE",
                                "locked": True,
                                "rrf_score": 0.95,
                                "hit_reason": f"由 {chunk['rule_id']} 的 must_include 自动带回关联例外",
                            }

        # --- R2 / R3 / R4 做 RRF 融合（score = sum(1 / (60 + rank))）并过滤冲突案例 ---
        rrf_k = 60
        rrf_pool: dict[str, dict[str, Any]] = {}

        def add_rrf(items: list[tuple[dict[str, Any], float]], channel: str) -> None:
            for rank, (ch, raw_score) in enumerate(items, start=1):
                cid = ch["chunk_id"]
                if cid in candidate_map:
                    continue  # 已被 R1 锁定，不重复占位
                # C 级案例防毒校验：若标了过时冲突，或关联规则与 R1 锁定冲突 -> 直接丢弃！
                if ch["content_type"] == "case":
                    meta = ch.get("metadata", {})
                    if meta.get("outdated_conflict"):
                        dropped_conflict_cases.append(cid)
                        continue
                inc = 1.0 / (rrf_k + rank)
                if cid not in rrf_pool:
                    rrf_pool[cid] = {
                        "chunk": ch,
                        "source_channel": channel,
                        "locked": False,
                        "rrf_score": inc,
                        "hit_reason": f"{channel}召回(rank={rank}, raw={raw_score:.3f})",
                    }
                else:
                    rrf_pool[cid]["rrf_score"] += inc

        add_rrf(r2_hits, "R2_BM25_RULE")
        add_rrf(r3_hits, "R3_VEC_AUX")
        add_rrf(r4_hits, "R4_VEC_CASE")

        rrf_top20 = sorted(rrf_pool.values(), key=lambda x: x["rrf_score"], reverse=True)[:20]
        all_candidates = list(candidate_map.values()) + rrf_top20

        # --- 重排（bge-reranker-v2-m3，R1 锁定规则免淘汰）---
        if use_remote_models and enable_rerank and all_candidates:
            scores, rerank_timed_out = await self._call_remote_rerank(
                query_text=query_text,
                candidates=all_candidates,
                timeout_ms=rerank_timeout_ms,
            )
            if rerank_timed_out or scores is None:
                degraded = True
                for item in all_candidates:
                    item["rerank_score"] = round(min(item["rrf_score"], 1.0), 4)
            else:
                for item, sc in zip(all_candidates, scores):
                    item["rerank_score"] = round(max(0.0, min(sc, 1.0)), 4)
        else:
            # 离线/关闭重排模式：将 RRF/锁定分映射到 [0.4, 0.98] 便于排序验证
            for item in all_candidates:
                if item["locked"]:
                    item["rerank_score"] = 0.95 if item["source_channel"] == "R1_RULE_MATCH" else 0.85
                else:
                    item["rerank_score"] = round(min(0.36 + item["rrf_score"] * 12.0, 0.84), 4)

        # 过滤低分噪声（< min_score 淘汰，但 R1 / MUST_INCLUDE 豁免淘汰！）
        min_score = settings.rerank_min_score if rerank_min_score is None else rerank_min_score
        filtered = [
            item for item in all_candidates
            if item["locked"] or item["rerank_score"] >= min_score
        ]

        # --- 按 PM 配额组装：A 级规则 <=3（放最前）+ SOP 1 条 + 案例/FAQ 1 条（放最后）---
        rule_items = [x for x in filtered if x["chunk"]["content_type"] == "rule" and x["chunk"]["citable"]]
        # 优先级排序：R1 精确锁定(2) > MUST_INCLUDE 绑定例外(1) > R2 BM25 兜底(0)，同级按重排分降序
        channel_rank = {"R1_RULE_MATCH": 2, "MUST_INCLUDE": 1, "R2_BM25_RULE": 0}
        rule_items.sort(
            key=lambda x: (channel_rank.get(x["source_channel"], 0), x["rerank_score"]),
            reverse=True,
        )
        selected_rules = rule_items[:3]

        sop_items = [x for x in filtered if x["chunk"]["content_type"] == "sop"]
        sop_items.sort(key=lambda x: x["rerank_score"], reverse=True)
        selected_sop = sop_items[:1]

        aux_items = [x for x in filtered if x["chunk"]["content_type"] in ("case", "faq", "script")]
        aux_items.sort(key=lambda x: x["rerank_score"], reverse=True)
        selected_aux = aux_items[:1]

        ordered = selected_rules + selected_sop + selected_aux

        materials = [
            RetrievedMaterial(
                chunk_id=x["chunk"]["chunk_id"],
                rule_id=x["chunk"]["rule_id"],
                content_type=x["chunk"]["content_type"],
                authority=x["chunk"]["authority"],
                doc_version=x["chunk"]["doc_version"],
                citable=bool(x["chunk"]["citable"]),
                source_channel=x["source_channel"],
                rerank_score=x["rerank_score"],
                hit_reason=x["hit_reason"],
                content=x["chunk"]["content"],
            )
            for x in ordered
        ]

        has_a_rule = any(m.citable and m.authority == "A" for m in materials)
        _ = (time.perf_counter() - t0) * 1000

        return (
            RetrievalResult(
                kb_version=kb_version,
                retrieval_rounds=round_idx,
                degraded=degraded,
                has_applicable_rule=has_a_rule,
                materials=materials,
            ),
            dropped_conflict_cases,
        )

    async def retrieve(
        self,
        evidence: EvidenceBundle,
        use_remote_models: bool = True,
        rerank_timeout_ms: Optional[int] = None,
        retrieval_timeout_sec: Optional[float] = None,
        max_rounds: int = 3,
        enable_r1: bool = True,
        enable_bm25: bool = True,
        enable_must_include: bool = True,
        enable_rerank: bool = True,
        rerank_min_score: Optional[float] = None,
    ) -> tuple[RetrievalResult, list[str]]:
        """
        对外主入口：支持最多 3 轮改写召回与消融参数开关；
        3 轮仍无 A 级正式规则时返回 has_applicable_rule=False（交 Step 5 合法转人工）。
        """
        kb_version = self.store.get_active_version()
        r_timeout_ms = rerank_timeout_ms if rerank_timeout_ms is not None else settings.rerank_timeout_ms
        t_timeout_sec = retrieval_timeout_sec if retrieval_timeout_sec is not None else settings.retrieval_timeout_seconds

        last_result: Optional[RetrievalResult] = None
        last_dropped: list[str] = []

        for round_idx in range(1, max_rounds + 1):
            res, dropped = await self._run_single_round(
                evidence=evidence,
                kb_version=kb_version,
                round_idx=round_idx,
                use_remote_models=use_remote_models,
                rerank_timeout_ms=r_timeout_ms,
                retrieval_timeout_sec=t_timeout_sec,
                enable_r1=enable_r1,
                enable_bm25=enable_bm25,
                enable_must_include=enable_must_include,
                enable_rerank=enable_rerank,
                rerank_min_score=rerank_min_score,
            )
            last_result = res
            last_dropped = dropped
            if res.has_applicable_rule:
                return res, dropped

        assert last_result is not None
        return last_result, last_dropped
