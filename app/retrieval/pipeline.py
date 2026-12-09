"""
Step 4 生产级核心模块：B-④ 四路召回 + RRF 融合 + 重排 + 配额组装与降级（对齐 PM 第七章与飞书 9.5）。

生产级架构亮点：
1. 纯数据驱动 R1 通用 JSON 条件解释器（evaluate_rule_expr）：直接解析执行 kb_rule.condition_json，
   零 rule_id 代码硬编码，运营/PM 新增规则免发版生效；
2. 外置领域同义词（cfg_synonyms）+ 领域自定义分词词典/停用词（loader.py）+ 3 轮梯度改写：
   - 第 1 轮：tier1 核心同义词 + 严格城市/意图过滤；
   - 第 2 轮：全量口语同义词 + 放宽 R3 辅助材料意图过滤；
   - 第 3 轮：全量同义词 + 放宽 R2 跨城兜底规则检索；
3. 两级缓存 + 连接池：kb_version 不可变快照缓存 + Query Embedding LRU/TTL 缓存 + Rerank 连接池复用；
4. 存储层向量自动下推：检测底层 store 是否具备 search_vector_chunks()（如 PGVectorKBStore），
   有则直接下推 PostgreSQL pgvector HNSW (<=>) 索引，否则回退本地余弦扫描；
5. 检索内部子阶段耗时全埋点（stage_timings_ms）：精确观测 r1 / r2_bm25 / embed / r3_r4_vec / rerank 耗时与缓存命中。
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import Counter, OrderedDict
from typing import Any, Optional

import httpx

from app.config import settings
from app.kb.loader import fetch_embeddings, load_synonyms_from_disk, local_hash_embedding, tokenize_chinese
from app.kb.store_sqlite import SQLiteKBStore
from app.schemas import FactSnapshot, IntentType, RetrievalResult, RetrievedMaterial
from app.tools.mock_fulfillment import EvidenceBundle


def _group_synonym_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, list[str]]]:
    grouped: dict[str, dict[str, list[str]]] = {}
    for r in rows:
        bucket = grouped.setdefault(r["intent"], {"tier1": [], "all": []})
        term = r["term"]
        if term not in bucket["all"]:
            bucket["all"].append(term)
        if int(r.get("tier", 1)) == 1 and term not in bucket["tier1"]:
            bucket["tier1"].append(term)
    return grouped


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


# ==============================================================================
# R1 通用数据驱动 JSON 规则条件解释器（零 rule_id 硬编码）
# ==============================================================================

def _build_rule_eval_context(snapshot: FactSnapshot, effective_intent: IntentType) -> dict[str, Any]:
    """把事实快照压平成规则表达式引擎可读的只读上下文字典。"""
    order = snapshot.order
    assert order is not None
    ev_blob = " ".join(f"{e.type} {e.detail}" for e in snapshot.events)
    return {
        "effective_intent": effective_intent,
        "ev_blob": ev_blob,
        "cancel_reason": order.cancel_reason or "",
        "gaps_count": len(snapshot.gaps),
        "first_gap_field": snapshot.gaps[0].field if snapshot.gaps else "",
        "conflicts_count": len(snapshot.conflicts),
        "order": {
            "order_id": order.order_id,
            "city": order.city,
            "route_id": order.route_id,
            "cabinet_id": order.cabinet_id,
            "category_id": order.category_id,
            "status": order.status,
            "paid_amount_fen": order.paid_amount_fen,
            "delivery_fee_fen": order.delivery_fee_fen,
            "coupon_amount_fen": order.coupon_amount_fen,
            "late_minutes": order.late_minutes,
            "force_majeure_code": order.force_majeure_code,
            "prior_compensated_fen": order.prior_compensated_fen,
            "prior_ticket_id": order.prior_ticket_id,
        },
    }


def _resolve_ctx_field(ctx: dict[str, Any], field_path: str) -> Any:
    cur: Any = ctx
    for part in field_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def evaluate_rule_expr(expr: dict[str, Any], ctx: dict[str, Any]) -> bool:
    """
    递归求值声明式 JSON 规则谓词树。
    支持组合算子：all / any / not / always / never；
    支持原子比较：eq / neq / gt / gte / lt / lte / in / not_in / is_null / not_null / contains_any / not_contains_any。
    """
    if not expr:
        return False
    if expr.get("never") is True:
        return False
    if expr.get("always") is True:
        return True
    if "all" in expr:
        return all(evaluate_rule_expr(sub, ctx) for sub in expr["all"])
    if "any" in expr:
        return any(evaluate_rule_expr(sub, ctx) for sub in expr["any"])
    if "not" in expr:
        return not evaluate_rule_expr(expr["not"], ctx)

    field_path = expr.get("field")
    if not field_path:
        return False
    val = _resolve_ctx_field(ctx, field_path)

    if "is_null" in expr:
        is_empty = val is None or val == ""
        return is_empty if expr["is_null"] else (not is_empty)
    if "not_null" in expr:
        is_present = val is not None and val != ""
        return is_present if expr["not_null"] else (not is_present)
    if "eq" in expr:
        return val == expr["eq"]
    if "neq" in expr:
        return val != expr["neq"]
    if "gt" in expr:
        return val is not None and val > expr["gt"]
    if "gte" in expr:
        return val is not None and val >= expr["gte"]
    if "lt" in expr:
        return val is not None and val < expr["lt"]
    if "lte" in expr:
        return val is not None and val <= expr["lte"]
    if "in" in expr:
        return val in expr["in"]
    if "not_in" in expr:
        return val not in expr["not_in"]
    if "contains_any" in expr:
        text = str(val or "")
        return any(str(k) in text for k in expr["contains_any"])
    if "not_contains_any" in expr:
        text = str(val or "")
        return all(str(k) not in text for k in expr["not_contains_any"])
    return False


def _render_hit_reason(template: str, ctx: dict[str, Any], rule_id: str) -> str:
    if not template:
        return f"R1精确命中: {rule_id}"
    flat = {
        "effective_intent": ctx["effective_intent"],
        "cancel_reason": ctx["cancel_reason"],
        "gaps_count": ctx["gaps_count"],
        "first_gap_field": ctx["first_gap_field"],
    }
    for k, v in ctx["order"].items():
        flat[f"order.{k}"] = v
    out = template
    for k, v in flat.items():
        out = out.replace("{" + k + "}", str(v if v is not None else ""))
    return out


def match_rule_condition(
    rule: dict[str, Any],
    snapshot: FactSnapshot,
    effective_intent: IntentType,
) -> tuple[bool, str]:
    """
    R1 纯数据驱动精确条件匹配器：
    直接读 kb_rule 的 intent / city / condition_json["match"]，由通用 JSON 谓词引擎求值，
    全函数零 rule_id 硬编码，新增业务规则仅需配置 condition_json 即可生效。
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

    cond = rule.get("condition_json") or {}
    match_expr = cond.get("match")
    if not isinstance(match_expr, dict):
        return False, ""

    ctx = _build_rule_eval_context(snapshot, effective_intent)
    if evaluate_rule_expr(match_expr, ctx):
        reason = _render_hit_reason(cond.get("hit_reason", ""), ctx, rule["rule_id"])
        return True, reason
    return False, ""


class RetrievalPipeline:
    """
    B-④ 生产级四路并行召回 + RRF 融合 + 真重排 + 配额组装流水线：
    - kb_version 不可变快照缓存 + 外置同义词表缓存
    - Query Embedding TTL/LRU 缓存 + Rerank 连接池复用
    - 自动识别 PGVectorKBStore 并下推向量近邻召回至 pgvector HNSW 索引
    - 3 轮梯度改写 + 检索子阶段毫秒级埋点
    """

    def __init__(
        self,
        store: Any = None,
        embed_cache_maxsize: int = 512,
        embed_cache_ttl_sec: float = 600.0,
    ) -> None:
        self.store = store if store is not None else SQLiteKBStore()
        # 按 kb_version 缓存不可变快照，切指针/回滚时天然零脏读、免重复 JSON 解析
        self._version_cache: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]] = {}
        self._synonyms_cache: Optional[dict[str, dict[str, list[str]]]] = None
        # Query Embedding LRU + TTL 缓存：key=(use_remote, query_text) -> (expire_ts, vector)
        self._embed_cache: OrderedDict[tuple[bool, str], tuple[float, list[float]]] = OrderedDict()
        self._embed_cache_maxsize = embed_cache_maxsize
        self._embed_cache_ttl_sec = embed_cache_ttl_sec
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

    def clear_caches(self) -> None:
        """供热更新同义词或压测冷启动对照时手动清理进程内缓存。"""
        self._version_cache.clear()
        self._synonyms_cache = None
        self._embed_cache.clear()

    def _get_synonyms(self) -> dict[str, dict[str, list[str]]]:
        if self._synonyms_cache is not None:
            return self._synonyms_cache
        loaded: dict[str, dict[str, list[str]]] = {}
        if callable(getattr(self.store, "get_intent_synonyms", None)):
            try:
                loaded = self.store.get_intent_synonyms()
            except Exception:
                loaded = {}
        if not loaded:
            loaded = _group_synonym_rows(load_synonyms_from_disk())
        self._synonyms_cache = loaded
        return loaded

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
        """构造 Q_kw（从外置 cfg_synonyms 读取：第 1 轮补 tier1 核心词，第 2/3 轮补全量口语扩展词）。"""
        base_text = evidence.fact_summary
        tokens = tokenize_chinese(base_text).split()
        syn_map = self._get_synonyms()
        bucket = syn_map.get(evidence.effective_intent, {"tier1": [], "all": []})
        if round_idx == 1:
            return tokens + bucket.get("tier1", [])
        return tokens + bucket.get("all", [])

    async def _embed_query(self, text: str, use_remote: bool) -> tuple[list[float], bool]:
        """带 TTL + LRU 缓存的查询向量计算，返回 (1024维向量, 是否命中缓存)。"""
        key = (use_remote, text)
        now = time.monotonic()
        entry = self._embed_cache.get(key)
        if entry is not None:
            expire_at, vec = entry
            if now < expire_at:
                self._embed_cache.move_to_end(key)
                return vec, True
            self._embed_cache.pop(key, None)

        if not use_remote:
            vec = local_hash_embedding(text)
        else:
            # 在线程池里执行同步 httpx 向量调用，避免阻塞事件循环
            vecs, _ = await asyncio.to_thread(fetch_embeddings, [text], True)
            vec = vecs[0]

        self._embed_cache[key] = (now + self._embed_cache_ttl_sec, vec)
        while len(self._embed_cache) > self._embed_cache_maxsize:
            self._embed_cache.popitem(last=False)
        return vec, False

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
        """执行单轮四路召回 + RRF + 重排 + 组装（支持消融实验开关、3 轮梯度放宽与 PG HNSW 自动下推）。"""
        t0 = time.perf_counter()
        sub_timings: dict[str, float] = {}
        degraded = False
        dropped_conflict_cases: list[str] = []

        order = evidence.snapshot.order
        assert order is not None
        city = order.city
        eff_intent = evidence.effective_intent

        t_snap = time.perf_counter()
        all_rules, all_chunks, chunk_by_rule_id = self._get_version_snapshot(kb_version)
        sub_timings["snapshot_cache_ms"] = round((time.perf_counter() - t_snap) * 1000, 2)

        # 前置过滤：第 1/2 轮按城市严格过滤；第 3 轮兜底放宽城市限制以防漏召通用规则
        city_chunks = all_chunks if round_idx >= 3 else [c for c in all_chunks if c["city"] in (city, "ALL")]
        # 检测存储后端是否支持原生向量索引下推（如 PGVectorKBStore.search_vector_chunks）
        use_pg_pushdown = callable(getattr(self.store, "search_vector_chunks", None))
        sub_timings["vector_pushdown"] = 1.0 if use_pg_pushdown else 0.0

        # 构造查询：Q_kw 与 Q_vec
        q_kw = self._build_keyword_query(evidence, round_idx=round_idx)
        query_text = f"意图：{eff_intent}。{evidence.fact_summary}"

        # --- 四路并行任务 ---
        async def run_r1() -> list[tuple[dict[str, Any], str]]:
            t_r1_s = time.perf_counter()
            if not enable_r1:
                sub_timings["r1_ms"] = 0.0
                return []
            hits: list[tuple[dict[str, Any], str]] = []
            for r in all_rules:
                ok, reason = match_rule_condition(r, evidence.snapshot, eff_intent)
                if ok and r["rule_id"] in chunk_by_rule_id:
                    hits.append((chunk_by_rule_id[r["rule_id"]], reason))
            sub_timings["r1_ms"] = round((time.perf_counter() - t_r1_s) * 1000, 2)
            return hits[:10]

        async def run_r2() -> list[tuple[dict[str, Any], float]]:
            t_r2_s = time.perf_counter()
            if not enable_bm25:
                sub_timings["r2_bm25_ms"] = 0.0
                return []
            rule_chunks = [c for c in city_chunks if c["content_type"] == "rule" and c["authority"] == "A"]
            res = bm25_rank(q_kw, rule_chunks)[:20]
            sub_timings["r2_bm25_ms"] = round((time.perf_counter() - t_r2_s) * 1000, 2)
            return res

        async def run_r3_r4() -> tuple[list[tuple[dict[str, Any], float]], list[tuple[dict[str, Any], float]]]:
            t_emb = time.perf_counter()
            q_vec, cache_hit = await self._embed_query(query_text, use_remote=use_remote_models)
            sub_timings["embed_ms"] = round((time.perf_counter() - t_emb) * 1000, 2)
            sub_timings["embed_cache_hit"] = 1.0 if cache_hit else 0.0

            t_vec = time.perf_counter()
            # 第 1 轮按意图精准过滤辅助材料；第 2/3 轮放宽意图过滤扩大召回面
            aux_intent_filter = eff_intent if round_idx == 1 else None
            city_filter = city if round_idx < 3 else None

            if use_pg_pushdown:
                # 生产级下推：直接走 PostgreSQL pgvector HNSW (<=>) 索引，仅将 Top-K 传回 Python 内存
                def _pg_query_all() -> tuple[list[tuple[dict[str, Any], float]], list[tuple[dict[str, Any], float]]]:
                    rule_vec_rows: list[dict[str, Any]] = []
                    if not enable_r1 and not enable_bm25:
                        rule_vec_rows = self.store.search_vector_chunks(
                            query_vec=q_vec, content_types=["rule"], city=city_filter,
                            intent=None, authority="A", limit=10, kb_version=kb_version,
                        )
                    sop_rows = self.store.search_vector_chunks(
                        query_vec=q_vec, content_types=["sop"], city=city_filter,
                        intent=aux_intent_filter, limit=10, kb_version=kb_version,
                    )
                    faq_rows = self.store.search_vector_chunks(
                        query_vec=q_vec, content_types=["faq", "script"], city=city_filter,
                        intent=aux_intent_filter, limit=10, kb_version=kb_version,
                    )
                    case_rows = self.store.search_vector_chunks(
                        query_vec=q_vec, content_types=["case"], city=None,
                        intent=None, authority="C", limit=10, kb_version=kb_version,
                    )
                    r3_list = [(row, float(row.get("score", 0.0))) for row in (rule_vec_rows + sop_rows + faq_rows)]
                    r4_list = [(row, float(row.get("score", 0.0))) for row in case_rows]
                    return r3_list, r4_list

                r3_out, r4_out = await asyncio.to_thread(_pg_query_all)
                sub_timings["r3_r4_vec_ms"] = round((time.perf_counter() - t_vec) * 1000, 2)
                return r3_out, r4_out

            # SQLite 本地路径：基于版本快照内存余弦扫描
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
                if c["content_type"] in ("sop", "faq", "script")
                and (aux_intent_filter is None or c["intent"] in (aux_intent_filter, "ALL"))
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
            sub_timings["r3_r4_vec_ms"] = round((time.perf_counter() - t_vec) * 1000, 2)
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
                # C 级案例防毒校验：若标了过时冲突 -> 直接丢弃！
                if ch["content_type"] == "case":
                    meta = ch.get("metadata") or {}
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
        t_rr = time.perf_counter()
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
        sub_timings["rerank_ms"] = round((time.perf_counter() - t_rr) * 1000, 2)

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
        sub_timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        return (
            RetrievalResult(
                kb_version=kb_version,
                retrieval_rounds=round_idx,
                degraded=degraded,
                has_applicable_rule=has_a_rule,
                materials=materials,
                stage_timings_ms=sub_timings,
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
        对外主入口：支持最多 3 轮梯度改写召回与消融参数开关；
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
