"""
知识库离线解析器（A 阶段：把 知识库/ 里的 .md 与 .csv 加工成可入库的 kb_rule / kb_chunk / 配置表）。

核心职责：
1. 读取 知识库/manifest.json，自动过滤无用目录/修订记录/空章节，按 ### 编号切块（整条规则不拆散）；
2. 对 A 级正式规则做「双写」：结构化条件写 kb_rule，完整原文 + jieba 分词 + 向量 + must_include 写 kb_chunk；
3. 自动抽取 must_include（含显式「绑定例外」与规则正文里的 [参见 RULE/COMP-XXX] 引用），零代码硬编码；
4. 向量支持双模式：有 EMBEDDING_API_KEY 且联网时调真实云端 BGE-M3（1024 维）；否则平滑降级到本地确定性中文词向量。
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import jieba

from app.config import settings
from app.kb.rule_conditions import RULE_STRUCTURED_SPECS

# 匹配 ### COMP-TIMEOUT-001 标题
SECTION_HEADING_RE = re.compile(r"^###\s+([A-Z]+-[A-Z0-9-]+)\s+(.+)$")
# 匹配文件名版本号（如 _v3.3.md）
DOC_VER_RE = re.compile(r"_(v\d+(?:\.\d+)*)\.md$")
# 匹配正文 [参见 COMP-TIMEOUT-001] 跨文档引用
SEE_REF_RE = re.compile(r"\[参见\s+([A-Z]+-[A-Z0-9-]+)\]")
# 匹配反引号里的编号（如 `COMP-EX-001`）
BACKTICK_ID_RE = re.compile(r"`([A-Z]+-[A-Z0-9-]+)`")

# 需要跳过的噪声章节标题
NOISE_HEADINGS = {"目录", "修订记录", "变更记录", "版本历史"}
EMBEDDING_DIM = 1024
RESOURCES_DIR = Path(__file__).resolve().parent / "resources"
USERDICT_PATH = RESOURCES_DIR / "drone_userdict.txt"
STOPWORDS_PATH = RESOURCES_DIR / "stopwords.txt"
SYNONYMS_PATH = RESOURCES_DIR / "synonyms.csv"

_TOKENIZER_INITIALIZED = False
_STOPWORDS: frozenset[str] = frozenset()


def _init_tokenizer_resources() -> None:
    """一次性加载无人机领域自定义词典（锁专词）与停用词表（去废词）。"""
    global _TOKENIZER_INITIALIZED, _STOPWORDS
    if _TOKENIZER_INITIALIZED:
        return
    if USERDICT_PATH.exists():
        # 按行手动 add_word，跳过注释行，避免 jieba 把 # 注释当词条
        for raw in USERDICT_PATH.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            word = parts[0]
            freq = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 5000
            tag = parts[2] if len(parts) >= 3 else None
            jieba.add_word(word, freq=freq, tag=tag)
    if STOPWORDS_PATH.exists():
        sw = {
            ln.strip()
            for ln in STOPWORDS_PATH.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        }
        _STOPWORDS = frozenset(sw)
    _TOKENIZER_INITIALIZED = True


def load_synonyms_from_disk(synonyms_path: Path | None = None) -> list[dict[str, Any]]:
    """从外置 synonyms.csv 加载领域同义词扩展表（支持改表不改代码）。"""
    path = synonyms_path or SYNONYMS_PATH
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            intent = (r.get("intent") or "").strip()
            term = (r.get("term") or "").strip()
            if not intent or not term:
                continue
            rows.append(
                {
                    "intent": intent,
                    "term": term,
                    "tier": int((r.get("tier") or "1").strip()),
                    "weight": float((r.get("weight") or "1.0").strip()),
                }
            )
    return rows


@dataclass
class ParsedKBBundle:
    """一次解析产出的一整包知识库对象，可直接交给 SQLite 或 PostgreSQL 存储层原子入库。"""
    kb_version: str
    embedding_source: str  # "remote_bge_m3" 或 "local_jieba_hash"
    rules: list[dict[str, Any]]
    chunks: list[dict[str, Any]]
    configs: dict[str, list[dict[str, Any]]]
    synonyms: list[dict[str, Any]] = field(default_factory=list)


def tokenize_chinese(text: str) -> str:
    """用 jieba（领域自定义词典 + 停用词过滤 + 完整编号保留）做中文分词，返回空格拼接串。"""
    _init_tokenizer_resources()
    # 先把连字符编号（如 COMP-TIMEOUT-001、SZ-001、WX-RAIN-ORANGE）完整保留
    code_tokens = re.findall(r"[A-Z]+-[A-Z0-9-]+", text)
    words = [
        w.strip()
        for w in jieba.lcut_for_search(text)
        if w.strip() and not re.match(r"^[\W_]+$", w) and w.strip() not in _STOPWORDS
    ]
    all_tokens = code_tokens + words
    return " ".join(all_tokens)


def local_hash_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """
    零依赖本地确定性中文词向量（仅在无 API Key 或离线测试时作为兜底）。
    原理：对 jieba 切出的每个词做 MD5 哈希映射到 1024 维桶里累加 TF，最后做 L2 归一化，
    保证余弦相似度在语义关键词重合时有合理区分度，且维度与真实 BGE-M3（1024 维）完全一致。
    """
    vec = [0.0] * dim
    tokens = tokenize_chinese(text).split()
    if not tokens:
        return vec
    for tok in tokens:
        digest = hashlib.md5(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] % 2 == 0) else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def fetch_embeddings(texts: list[str], use_remote: bool = True) -> tuple[list[list[float]], str]:
    """
    批量生成 1024 维向量：
    - 当 use_remote=True 且配置了 EMBEDDING_API_KEY 时，调真实云端 BGE-M3 接口；
    - 否则（或网络不可达时）自动降级到本地确定性词向量，并如实返回向量来源标记。
    """
    api_key = settings.embedding_api_key.strip()
    if use_remote and api_key:
        url = settings.embedding_base_url.rstrip("/") + "/embeddings"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        vectors: list[list[float]] = []
        batch_size = 16
        try:
            with httpx.Client(timeout=20.0) as client:
                for i in range(0, len(texts), batch_size):
                    batch = texts[i : i + batch_size]
                    resp = client.post(
                        url,
                        headers=headers,
                        json={"model": settings.embedding_model, "input": batch},
                    )
                    resp.raise_for_status()
                    data = resp.json()["data"]
                    data.sort(key=lambda x: x["index"])
                    for item in data:
                        vectors.append(item["embedding"])
            if len(vectors) == len(texts):
                return vectors, f"remote:{settings.embedding_model}"
        except Exception as exc:
            print(f"[WARN] 云端向量接口调用失败，自动降级为本地词向量（原因: {exc}）")

    return [local_hash_embedding(t) for t in texts], "local_jieba_hash"


def _detect_content_type(rel_path: str) -> str:
    if rel_path.startswith(("01_平台规则/", "02_赔付制度/")):
        return "rule"
    if rel_path.startswith("03_处置SOP/"):
        return "sop"
    if rel_path.startswith("04_话术/"):
        return "script"
    if rel_path.startswith("05_FAQ/"):
        return "faq"
    return "case"


def _extract_doc_version(rel_path: str) -> str:
    m = DOC_VER_RE.search(rel_path)
    return m.group(1) if m else "v1.0"


def _parse_md_file(file_entry: dict[str, Any], kb_dir: Path, kb_version: str) -> tuple[list[dict], list[dict]]:
    """解析单份 .md 文件，返回 (kb_rule 列表, kb_chunk 列表)。"""
    rel_path = file_entry["path"]
    full_path = kb_dir / rel_path
    text = full_path.read_text(encoding="utf-8")

    content_type = _detect_content_type(rel_path)
    doc_version = _extract_doc_version(rel_path)
    doc_id = full_path.stem
    authority = file_entry["authority"]
    source_hash = file_entry["sha256_16"]
    effective_from = f"{file_entry['effective_from']}T00:00:00+08:00"
    effective_to = f"{file_entry['effective_to']}T23:59:59+08:00"

    # 解析文档一级标题（如 # 超时赔付制度（v3.3））
    doc_title = doc_id
    for ln in text.splitlines():
        if ln.startswith("# "):
            doc_title = ln[2:].strip()
            break

    # 按 ### 编号切出各个条款/小节（跳过目录、修订记录、空章节）
    sections: list[tuple[str, str, list[str]]] = []
    cur_id: str | None = None
    cur_title = ""
    cur_lines: list[str] = []
    skip_noise = False

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if line.startswith("## "):
            h2_title = line[3:].strip()
            skip_noise = h2_title in NOISE_HEADINGS
            continue
        if skip_noise:
            continue

        m = SECTION_HEADING_RE.match(line)
        if m:
            if cur_id and any(l.strip() for l in cur_lines):
                sections.append((cur_id, cur_title, cur_lines))
            cur_id = m.group(1).strip()
            cur_title = m.group(2).strip()
            cur_lines = []
        elif cur_id is not None:
            cur_lines.append(line)

    if cur_id and any(l.strip() for l in cur_lines):
        sections.append((cur_id, cur_title, cur_lines))

    rules: list[dict[str, Any]] = []
    chunks: list[dict[str, Any]] = []

    for item_id, item_title, body_lines in sections:
        body_text = "\n".join(body_lines).strip()
        if not body_text:
            continue

        # 提取小节元数据（意图、城市、绑定例外、needs_human）
        intent = "ALL"
        city = "ALL"
        needs_human = False
        explicit_excepts: list[str] = []

        for ln in body_lines:
            s = ln.strip()
            if "**适用意图**" in s:
                # 兼容「- **适用意图**：超时催送｜**引用规则**：...」
                part = s.split("**适用意图**", 1)[1].lstrip("：:").split("｜")[0].strip()
                if part:
                    intent = part
            if "**适用城市**" in s:
                part = s.split("**适用城市**", 1)[1].lstrip("：:").split("｜")[0].strip()
                if part:
                    city = part
            if "**needs_human**" in s and "true" in s.lower():
                needs_human = True
            if "**绑定例外**" in s:
                explicit_excepts.extend(BACKTICK_ID_RE.findall(s))

        # 自动提取 must_include：绑定例外 + 正式规则正文中 [参见 RULE/COMP-XXX] 指向的关联规则
        must_include: list[str] = []
        if content_type == "rule":
            inline_rule_refs = [
                ref for ref in SEE_REF_RE.findall(body_text)
                if ref.startswith(("RULE-", "COMP-"))
            ]
            for ref in explicit_excepts + inline_rule_refs:
                if ref != item_id and ref not in must_include:
                    must_include.append(ref)

        heading_path = f"{doc_title} > {item_id} {item_title}"
        full_content = f"【{item_id} {item_title}】\n{body_text}"
        citable = (content_type == "rule" and authority == "A")

        chunks.append(
            {
                "chunk_id": f"{item_id}#p0",
                "kb_version": kb_version,
                "doc_id": doc_id,
                "rule_id": item_id if content_type == "rule" else None,
                "parent_chunk_id": f"{item_id}#p0",
                "must_include": must_include,
                "heading_path": heading_path,
                "content_type": content_type,
                "intent": intent,
                "city": city,
                "authority": authority,
                "citable": citable,
                "doc_version": doc_version,
                "source_hash": source_hash,
                "effective_from": effective_from,
                "effective_to": effective_to,
                "status": "published",
                "content": full_content,
                "tsv_tokens": tokenize_chinese(full_content),
                "metadata": {"source_file": rel_path, "title": item_title},
            }
        )

        # A 级正式规则额外双写一份到 kb_rule
        if content_type == "rule":
            if item_id not in RULE_STRUCTURED_SPECS:
                raise ValueError(f"规则 {item_id} 缺少对应的结构化条件定义，请在 rule_conditions.py 中补齐！")
            spec = RULE_STRUCTURED_SPECS[item_id]
            rules.append(
                {
                    "rule_id": item_id,
                    "kb_version": kb_version,
                    "doc_version": doc_version,
                    "intent": intent,
                    "city": city,
                    "priority": spec["priority"],
                    "condition_json": spec["condition"],
                    "action_json": spec["action"],
                    "except_rule_ids": must_include,
                    "needs_human": needs_human,
                    "authority": authority,
                    "effective_from": effective_from,
                    "effective_to": effective_to,
                    "status": "published",
                }
            )

    return rules, chunks


def _parse_csv_files(manifest_files: list[dict[str, Any]], kb_dir: Path, kb_version: str) -> tuple[dict[str, list[dict]], list[dict]]:
    """解析 90_配置表/ 和 91_数据表/ 下的全部 CSV，返回 (配置表字典, 辅助/案例文本块列表)。"""
    configs: dict[str, list[dict[str, Any]]] = {}
    extra_chunks: list[dict[str, Any]] = []

    for entry in manifest_files:
        if entry["format"] != "csv":
            continue
        rel_path = entry["path"]
        full_path = kb_dir / rel_path
        stem = full_path.stem
        effective_from = f"{entry['effective_from']}T00:00:00+08:00"
        effective_to = f"{entry['effective_to']}T23:59:59+08:00"

        with full_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        # 91_数据表/cases_sample.csv -> 转为 C 级历史案例文本块进 kb_chunk（不作为配置表）
        if rel_path.startswith("91_数据表/"):
            for row in rows:
                cid = row["case_id"].strip()
                content = (
                    f"【历史案例 {cid}】城市：{row['city']}｜意图：{row['intent']}\n"
                    f"案情摘要：{row['summary']}\n历史处理：{row['resolution']}"
                )
                extra_chunks.append(
                    {
                        "chunk_id": f"{cid}#c0",
                        "kb_version": kb_version,
                        "doc_id": stem,
                        "rule_id": None,
                        "parent_chunk_id": f"{cid}#c0",
                        "must_include": [],
                        "heading_path": f"历史案例库 > {cid}",
                        "content_type": "case",
                        "intent": row["intent"].strip(),
                        "city": row["city"].strip(),
                        "authority": "C",
                        "citable": False,
                        "doc_version": "v1.0",
                        "source_hash": entry["sha256_16"],
                        "effective_from": effective_from,
                        "effective_to": effective_to,
                        "status": "published",
                        "content": content,
                        "tsv_tokens": tokenize_chinese(content),
                        "metadata": {
                            "source_file": rel_path,
                            "linked_rule_id": row["linked_rule_id"].strip(),
                            "outdated_conflict": row["outdated_conflict"].strip().lower() == "true",
                        },
                    }
                )
            continue

        configs[stem] = rows

        # 按 PM 第五章设计：航线和柜机把可读说明句入检索块，原始行完整保留在 metadata.payload
        if stem == "routes":
            for row in rows:
                rid = row["route_id"].strip()
                sentence = (
                    f"{row['city']} {rid} 无人机航线：{row['origin_hub']} → {row['target_cabinet_id']}，"
                    f"承诺时效 {row['promise_minutes']} 分钟，服务时间 {row['service_hours']}。"
                )
                extra_chunks.append(
                    {
                        "chunk_id": f"ENT-{rid}#e0",
                        "kb_version": kb_version,
                        "doc_id": "routes",
                        "rule_id": None,
                        "parent_chunk_id": f"ENT-{rid}#e0",
                        "must_include": [],
                        "heading_path": f"配置表 > 航线 > {rid}",
                        "content_type": "entity",
                        "intent": "ALL",
                        "city": row["city"].strip(),
                        "authority": "A",
                        "citable": False,
                        "doc_version": "v1.0",
                        "source_hash": entry["sha256_16"],
                        "effective_from": effective_from,
                        "effective_to": effective_to,
                        "status": "published",
                        "content": sentence,
                        "tsv_tokens": tokenize_chinese(sentence),
                        "metadata": {"source_file": rel_path, "payload": row},
                    }
                )
        elif stem == "cabinets":
            for row in rows:
                cab_id = row["cabinet_id"].strip()
                sentence = (
                    f"{row['city']} {cab_id} 起降柜：{row['location_name']}，"
                    f"共 {row['slot_count']} 格口，免费保管 {row['pickup_hold_minutes']} 分钟。"
                )
                extra_chunks.append(
                    {
                        "chunk_id": f"ENT-{cab_id}#e0",
                        "kb_version": kb_version,
                        "doc_id": "cabinets",
                        "rule_id": None,
                        "parent_chunk_id": f"ENT-{cab_id}#e0",
                        "must_include": [],
                        "heading_path": f"配置表 > 起降柜 > {cab_id}",
                        "content_type": "entity",
                        "intent": "ALL",
                        "city": row["city"].strip(),
                        "authority": "A",
                        "citable": False,
                        "doc_version": "v1.0",
                        "source_hash": entry["sha256_16"],
                        "effective_from": effective_from,
                        "effective_to": effective_to,
                        "status": "published",
                        "content": sentence,
                        "tsv_tokens": tokenize_chinese(sentence),
                        "metadata": {"source_file": rel_path, "payload": row},
                    }
                )

    return configs, extra_chunks


def load_kb_from_disk(
    kb_dir: Path | None = None,
    kb_version_override: str | None = None,
    use_remote_embedding: bool = True,
) -> ParsedKBBundle:
    """一键从 知识库/ 解析全部文件并生成向量，返回完整的入库数据包。"""
    target_dir = kb_dir or settings.kb_path
    manifest = json.loads((target_dir / "manifest.json").read_text(encoding="utf-8"))
    kb_version = kb_version_override or manifest["kb_version"]

    all_rules: list[dict[str, Any]] = []
    all_chunks: list[dict[str, Any]] = []

    for entry in manifest["files"]:
        if entry["format"] == "md":
            rules, chunks = _parse_md_file(entry, target_dir, kb_version)
            all_rules.extend(rules)
            all_chunks.extend(chunks)

    # 强制双向核对：md 里的全部正式规则与 rule_conditions.py 必须 100% 一一对应
    parsed_rule_ids = {r["rule_id"] for r in all_rules}
    spec_rule_ids = set(RULE_STRUCTURED_SPECS.keys())
    if parsed_rule_ids != spec_rule_ids:
        raise ValueError(
            f"规则映射未对齐！md 多出={parsed_rule_ids - spec_rule_ids}，"
            f"spec 多出={spec_rule_ids - parsed_rule_ids}"
        )

    configs, extra_chunks = _parse_csv_files(manifest["files"], target_dir, kb_version)
    all_chunks.extend(extra_chunks)

    # 批量生成向量（有 Key 且联网走真实 BGE-M3，否则走本地词向量）
    texts = [c["content"] for c in all_chunks]
    vectors, emb_source = fetch_embeddings(texts, use_remote=use_remote_embedding)
    for chunk, vec in zip(all_chunks, vectors):
        chunk["embedding"] = vec

    return ParsedKBBundle(
        kb_version=kb_version,
        embedding_source=emb_source,
        rules=all_rules,
        chunks=all_chunks,
        configs=configs,
        synonyms=load_synonyms_from_disk(),
    )
