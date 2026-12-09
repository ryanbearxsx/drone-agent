"""
PostgreSQL + pgvector 知识库存储适配层（与 SQLiteKBStore 保持 100% 同名接口）。

设计目的：
- 本地笔记本默认跑 SQLiteKBStore（零安装）；
- 切换 PostgreSQL + pgvector（或本机 pgserver / 云服务器 PG）时，只需把 .env 的 KB_STORAGE_BACKEND 改成 pgvector，
  执行 sql/init_pgvector.sql 建表，业务层（入库 / 召回 / 裁定 / 校验）零改动，且向量检索自动下推到 pgvector HNSW 索引！
"""

from __future__ import annotations

import json
from typing import Any, Optional

from app.kb.loader import ParsedKBBundle


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


class PGVectorKBStore:
    """PostgreSQL + pgvector 0.6/0.8 知识库适配器（按需延迟导入 psycopg）。"""

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg  # type: ignore
            from psycopg.rows import dict_row  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "启用 pgvector 存储前请先安装 psycopg：pip install 'psycopg[binary]' pgvector"
            ) from exc
        self._psycopg = psycopg
        self._dict_row = dict_row
        self.dsn = dsn

    def _connect(self):
        return self._psycopg.connect(self.dsn, row_factory=self._dict_row)

    def ingest_bundle(
        self,
        bundle: ParsedKBBundle,
        env_channel: str = "prod",
        updated_by: str = "kb_loader",
        activate_pointer: bool = True,
    ) -> dict[str, int]:
        """
        在单个 PostgreSQL 事务中原子写入一整版知识库：
        - kb_rule（JSONB 条件 + TEXT[] 例外数组）
        - kb_chunk（TEXT[] must_include + to_tsvector('simple', tsv_tokens) GIN 索引 + vector(1024) HNSW 索引）
        - 5 张业务配置表 + cfg_synonyms 同义词表 + kb_release_pointer 版本指针
        """
        with self._connect() as conn:
            conn.execute("DELETE FROM kb_rule WHERE kb_version = %s", (bundle.kb_version,))
            conn.execute("DELETE FROM kb_chunk WHERE kb_version = %s", (bundle.kb_version,))

            for r in bundle.rules:
                conn.execute(
                    """
                    INSERT INTO kb_rule (
                        rule_id, kb_version, doc_version, intent, city, priority,
                        condition_json, action_json, except_rule_ids, needs_human,
                        authority, effective_from, effective_to, status
                    ) VALUES (
                        %s, %s, %s, %s, %s, %s,
                        %s::jsonb, %s::jsonb, %s, %s,
                        %s, %s, %s, %s
                    )
                    """,
                    (
                        r["rule_id"], r["kb_version"], r["doc_version"], r["intent"],
                        r["city"], int(r["priority"]),
                        json.dumps(r["condition_json"], ensure_ascii=False),
                        json.dumps(r["action_json"], ensure_ascii=False),
                        r["except_rule_ids"], bool(r["needs_human"]),
                        r["authority"], r["effective_from"], r["effective_to"], r["status"],
                    ),
                )

            for c in bundle.chunks:
                conn.execute(
                    """
                    INSERT INTO kb_chunk (
                        chunk_id, kb_version, doc_id, rule_id, parent_chunk_id,
                        must_include, heading_path, content_type, intent, city,
                        authority, citable, doc_version, source_hash,
                        effective_from, effective_to, status, content,
                        tsv_tokens, tsv, embedding, metadata
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, to_tsvector('simple', %s), %s::vector, %s::jsonb
                    )
                    """,
                    (
                        c["chunk_id"], c["kb_version"], c["doc_id"], c["rule_id"],
                        c["parent_chunk_id"], c["must_include"], c["heading_path"],
                        c["content_type"], c["intent"], c["city"],
                        c["authority"], bool(c["citable"]), c["doc_version"],
                        c["source_hash"], c["effective_from"], c["effective_to"],
                        c["status"], c["content"], c["tsv_tokens"], c["tsv_tokens"],
                        _vec_literal(c["embedding"]),
                        json.dumps(c["metadata"], ensure_ascii=False),
                    ),
                )

            cfg_count = self._upsert_configs(conn, bundle.configs)
            syn_count = self._upsert_synonyms(conn, bundle.synonyms)

            if activate_pointer:
                conn.execute(
                    """
                    INSERT INTO kb_release_pointer (env_channel, kb_version, updated_by, updated_at)
                    VALUES (%s, %s, %s, NOW())
                    ON CONFLICT (env_channel) DO UPDATE SET
                        kb_version = EXCLUDED.kb_version,
                        updated_by = EXCLUDED.updated_by,
                        updated_at = NOW()
                    """,
                    (env_channel, bundle.kb_version, updated_by),
                )
            conn.commit()

        return {
            "rules": len(bundle.rules),
            "chunks": len(bundle.chunks),
            "configs": cfg_count,
            "synonyms": syn_count,
        }

    def _upsert_configs(self, conn: Any, configs: dict[str, list[dict[str, Any]]]) -> int:
        total = 0
        if "routes" in configs:
            conn.execute("DELETE FROM cfg_routes")
            for row in configs["routes"]:
                conn.execute(
                    "INSERT INTO cfg_routes VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (
                        row["route_id"], row["city"], row["origin_hub"],
                        row["target_cabinet_id"], int(row["promise_minutes"]),
                        row["service_hours"], row["status"],
                    ),
                )
                total += 1
        if "cabinets" in configs:
            conn.execute("DELETE FROM cfg_cabinets")
            for row in configs["cabinets"]:
                conn.execute(
                    "INSERT INTO cfg_cabinets VALUES (%s, %s, %s, %s, %s, %s)",
                    (
                        row["cabinet_id"], row["city"], row["location_name"],
                        int(row["slot_count"]), int(row["pickup_hold_minutes"]),
                        row["status"],
                    ),
                )
                total += 1
        if "categories" in configs:
            conn.execute("DELETE FROM cfg_categories")
            for row in configs["categories"]:
                conn.execute(
                    "INSERT INTO cfg_categories VALUES (%s, %s, %s, %s, %s)",
                    (
                        row["category_id"], row["category_name"], row["spill_risk"],
                        row["temp_sensitive"], row["sample_items"],
                    ),
                )
                total += 1
        if "weather_airspace" in configs:
            conn.execute("DELETE FROM cfg_weather_airspace")
            for row in configs["weather_airspace"]:
                conn.execute(
                    "INSERT INTO cfg_weather_airspace VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        row["weather_code"], row["city"], row["event_type"],
                        row["severity"], row["valid_from"], row["valid_to"],
                        row["force_majeure"].strip().lower() == "true",
                        row["linked_rule_id"],
                    ),
                )
                total += 1
        if "action_whitelist" in configs:
            conn.execute("DELETE FROM cfg_action_whitelist")
            for row in configs["action_whitelist"]:
                conn.execute(
                    "INSERT INTO cfg_action_whitelist VALUES (%s, %s, %s, %s, %s, %s)",
                    (
                        row["action_code"], row["action_name"],
                        row["requires_seat_confirm"].strip().lower() == "true",
                        row["involves_fund"].strip().lower() == "true",
                        int(row["max_amount_fen"]), row["description"],
                    ),
                )
                total += 1
        return total

    def _upsert_synonyms(self, conn: Any, synonyms: list[dict[str, Any]]) -> int:
        if not synonyms:
            return 0
        conn.execute("DELETE FROM cfg_synonyms")
        for row in synonyms:
            conn.execute(
                """
                INSERT INTO cfg_synonyms (intent, term, tier, weight)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (intent, term) DO UPDATE SET
                    tier = EXCLUDED.tier,
                    weight = EXCLUDED.weight
                """,
                (row["intent"], row["term"], int(row.get("tier", 1)), float(row.get("weight", 1.0))),
            )
        return len(synonyms)

    def get_active_version(self, env_channel: str = "prod") -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT kb_version FROM kb_release_pointer WHERE env_channel = %s",
                (env_channel,),
            ).fetchone()
            if not row:
                raise RuntimeError(f"未找到发布通道 {env_channel} 的生效版本")
            return row["kb_version"]

    def switch_release_pointer(
        self,
        target_version: str,
        env_channel: str = "prod",
        updated_by: str = "ops_rollback",
    ) -> str:
        with self._connect() as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM kb_chunk WHERE kb_version = %s",
                (target_version,),
            ).fetchone()["c"]
            if cnt == 0:
                raise ValueError(f"目标版本 {target_version} 在库中不存在")
            conn.execute(
                """
                UPDATE kb_release_pointer
                SET kb_version = %s, updated_by = %s, updated_at = NOW()
                WHERE env_channel = %s
                """,
                (target_version, updated_by, env_channel),
            )
            conn.commit()
        return target_version

    def list_active_rules(self, kb_version: str | None = None) -> list[dict[str, Any]]:
        ver = kb_version or self.get_active_version()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM kb_rule
                WHERE kb_version = %s AND status = 'published'
                  AND effective_from <= NOW() AND effective_to >= NOW()
                ORDER BY priority ASC
                """,
                (ver,),
            ).fetchall()
        return list(rows)

    def list_active_chunks(self, kb_version: str | None = None) -> list[dict[str, Any]]:
        ver = kb_version or self.get_active_version()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM kb_chunk
                WHERE kb_version = %s AND status = 'published'
                  AND effective_from <= NOW() AND effective_to >= NOW()
                """,
                (ver,),
            ).fetchall()
        return list(rows)

    def search_vector_chunks(
        self,
        query_vec: list[float],
        content_types: list[str],
        city: Optional[str] = None,
        intent: Optional[str] = None,
        authority: Optional[str] = None,
        limit: int = 10,
        kb_version: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        利用 pgvector 原生 HNSW 余弦距离运算符 (<=>) 做前置过滤 + 向量近邻召回。
        当 city / intent / authority 为 None 或 'ALL' 时自动放宽对应 WHERE 过滤，支持 R3 宽松改写与 R4 跨城案例召回。
        """
        ver = kb_version or self.get_active_version()
        vec_literal = _vec_literal(query_vec)
        clauses = [
            "kb_version = %s",
            "status = 'published'",
            "content_type = ANY(%s)",
            "effective_from <= NOW()",
            "effective_to >= NOW()",
        ]
        params: list[Any] = [vec_literal, ver, content_types]

        if city and city != "ALL":
            clauses.append("city IN (%s, 'ALL')")
            params.append(city)
        if intent and intent != "ALL":
            clauses.append("intent IN (%s, 'ALL')")
            params.append(intent)
        if authority:
            clauses.append("authority = %s")
            params.append(authority)

        params.extend([vec_literal, limit])
        sql = f"""
            SELECT chunk_id, rule_id, content_type, authority, citable, doc_version,
                   must_include, content, metadata,
                   1 - (embedding <=> %s::vector) AS score
            FROM kb_chunk
            WHERE {' AND '.join(clauses)}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return list(rows)

    def get_rule_with_must_include(self, rule_id: str, kb_version: str | None = None) -> dict[str, Any]:
        ver = kb_version or self.get_active_version()
        with self._connect() as conn:
            main_chunk = conn.execute(
                "SELECT * FROM kb_chunk WHERE kb_version = %s AND rule_id = %s AND status = 'published'",
                (ver, rule_id),
            ).fetchone()
            if not main_chunk:
                raise KeyError(f"版本 {ver} 中未找到规则 {rule_id}")
            linked = []
            for lid in main_chunk.get("must_include") or []:
                row = conn.execute(
                    "SELECT * FROM kb_chunk WHERE kb_version = %s AND rule_id = %s AND status = 'published'",
                    (ver, lid),
                ).fetchone()
                if row:
                    linked.append(dict(row))
        return {"main": dict(main_chunk), "must_include_chunks": linked}

    def get_action_whitelist(self) -> dict[str, dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM cfg_action_whitelist").fetchall()
        return {r["action_code"]: dict(r) for r in rows}

    def get_intent_synonyms(self) -> dict[str, dict[str, list[str]]]:
        """从 PostgreSQL cfg_synonyms 读取按意图分组的同义词（与 SQLiteKBStore 同签名）。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT intent, term, tier, weight FROM cfg_synonyms ORDER BY intent ASC, tier ASC, weight DESC"
            ).fetchall()
        grouped: dict[str, dict[str, list[str]]] = {}
        for r in rows:
            bucket = grouped.setdefault(r["intent"], {"tier1": [], "all": []})
            term = r["term"]
            if term not in bucket["all"]:
                bucket["all"].append(term)
            if int(r["tier"]) == 1 and term not in bucket["tier1"]:
                bucket["tier1"].append(term)
        return grouped
