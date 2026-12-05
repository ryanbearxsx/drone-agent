"""
PostgreSQL + pgvector 知识库存储适配层（与 SQLiteKBStore 保持 100% 同名接口）。

设计目的：
- 本地笔记本默认跑 SQLiteKBStore（零安装）；
- 以后装了 PostgreSQL + pgvector 或搬上云服务器，只需把 .env 的 KB_STORAGE_BACKEND 改成 pgvector，
  并执行 sql/init_pgvector.sql 建表，业务层（召回 / 裁定 / 校验）一行代码都不用改！
"""

from __future__ import annotations

import json
from typing import Any


class PGVectorKBStore:
    """PostgreSQL + pgvector 0.8 知识库适配器（按需延迟导入 psycopg）。"""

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
        city: str,
        intent: str,
        limit: int = 10,
        kb_version: str | None = None,
    ) -> list[dict[str, Any]]:
        """利用 pgvector 原生 HNSW 余弦距离运算符 (<=>) 做前置过滤 + 向量近邻召回。"""
        ver = kb_version or self.get_active_version()
        vec_literal = "[" + ",".join(f"{x:.6f}" for x in query_vec) + "]"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT chunk_id, rule_id, content_type, authority, citable, doc_version,
                       must_include, content, metadata,
                       1 - (embedding <=> %s::vector) AS score
                FROM kb_chunk
                WHERE kb_version = %s
                  AND status = 'published'
                  AND content_type = ANY(%s)
                  AND city IN (%s, 'ALL')
                  AND intent IN (%s, 'ALL')
                  AND effective_from <= NOW()
                  AND effective_to >= NOW()
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vec_literal, ver, content_types, city, intent, vec_literal, limit),
            ).fetchall()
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
