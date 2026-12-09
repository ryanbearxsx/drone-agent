"""
本地零安装知识库存储层（基于 Python 自带 SQLite，表名与字段名 100% 对齐 sql/init_pgvector.sql）。

核心能力：
1. 原子写入整版知识库（kb_rule + kb_chunk + 5 张配置表）并更新版本指针 kb_release_pointer；
2. 过期版本只归档不删除，切指针即可秒级回滚；
3. 提供「查规则自动带回 must_include 绑定例外」的通用方法，零业务代码硬编码。
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from app.config import settings
from app.kb.loader import ParsedKBBundle

TZ = timezone(timedelta(hours=8))


class SQLiteKBStore:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.sqlite_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """创建与 PostgreSQL 版 100% 同名的 8 张表。"""
        ddl = """
        CREATE TABLE IF NOT EXISTS kb_rule (
            rule_id         TEXT NOT NULL,
            kb_version      TEXT NOT NULL,
            doc_version     TEXT NOT NULL,
            intent          TEXT NOT NULL,
            city            TEXT NOT NULL DEFAULT 'ALL',
            priority        INTEGER NOT NULL DEFAULT 100,
            condition_json  TEXT NOT NULL,
            action_json     TEXT NOT NULL,
            except_rule_ids TEXT NOT NULL DEFAULT '[]',
            needs_human     INTEGER NOT NULL DEFAULT 0,
            authority       TEXT NOT NULL DEFAULT 'A',
            effective_from  TEXT NOT NULL,
            effective_to    TEXT NOT NULL,
            status          TEXT NOT NULL,
            PRIMARY KEY (rule_id, kb_version)
        );

        CREATE TABLE IF NOT EXISTS kb_chunk (
            chunk_id        TEXT NOT NULL,
            kb_version      TEXT NOT NULL,
            doc_id          TEXT NOT NULL,
            rule_id         TEXT,
            parent_chunk_id TEXT,
            must_include    TEXT NOT NULL DEFAULT '[]',
            heading_path    TEXT NOT NULL,
            content_type    TEXT NOT NULL,
            intent          TEXT NOT NULL,
            city            TEXT NOT NULL DEFAULT 'ALL',
            authority       TEXT NOT NULL,
            citable         INTEGER NOT NULL DEFAULT 0,
            doc_version     TEXT NOT NULL,
            source_hash     TEXT NOT NULL,
            effective_from  TEXT NOT NULL,
            effective_to    TEXT NOT NULL,
            status          TEXT NOT NULL,
            content         TEXT NOT NULL,
            tsv_tokens      TEXT NOT NULL,
            embedding       TEXT NOT NULL,
            metadata        TEXT NOT NULL DEFAULT '{}',
            PRIMARY KEY (chunk_id, kb_version)
        );

        CREATE TABLE IF NOT EXISTS kb_release_pointer (
            env_channel     TEXT PRIMARY KEY,
            kb_version      TEXT NOT NULL,
            updated_by      TEXT NOT NULL,
            updated_at      TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cfg_routes (
            route_id          TEXT PRIMARY KEY,
            city              TEXT NOT NULL,
            origin_hub        TEXT NOT NULL,
            target_cabinet_id TEXT NOT NULL,
            promise_minutes   INTEGER NOT NULL,
            service_hours     TEXT NOT NULL,
            status            TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cfg_cabinets (
            cabinet_id          TEXT PRIMARY KEY,
            city                TEXT NOT NULL,
            location_name       TEXT NOT NULL,
            slot_count          INTEGER NOT NULL,
            pickup_hold_minutes INTEGER NOT NULL,
            status              TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cfg_categories (
            category_id    TEXT PRIMARY KEY,
            category_name  TEXT NOT NULL,
            spill_risk     TEXT NOT NULL,
            temp_sensitive TEXT NOT NULL,
            sample_items   TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cfg_weather_airspace (
            weather_code   TEXT PRIMARY KEY,
            city           TEXT NOT NULL,
            event_type     TEXT NOT NULL,
            severity       TEXT NOT NULL,
            valid_from     TEXT NOT NULL,
            valid_to       TEXT NOT NULL,
            force_majeure  INTEGER NOT NULL,
            linked_rule_id TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cfg_action_whitelist (
            action_code           TEXT PRIMARY KEY,
            action_name           TEXT NOT NULL,
            requires_seat_confirm INTEGER NOT NULL,
            involves_fund         INTEGER NOT NULL,
            max_amount_fen        INTEGER NOT NULL,
            description           TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cfg_synonyms (
            intent          TEXT NOT NULL,
            term            TEXT NOT NULL,
            tier            INTEGER NOT NULL DEFAULT 1,
            weight          REAL NOT NULL DEFAULT 1.0,
            PRIMARY KEY (intent, term)
        );
        """
        with self._connect() as conn:
            conn.executescript(ddl)

    def ingest_bundle(
        self,
        bundle: ParsedKBBundle,
        env_channel: str = "prod",
        updated_by: str = "kb_loader",
        activate_pointer: bool = True,
    ) -> dict[str, int]:
        """在单个数据库事务中写入一整版知识库，保证 kb_rule、kb_chunk 与版本指针强一致。"""
        now_iso = datetime.now(TZ).isoformat()
        with self._connect() as conn:
            # 清理同一版本号的旧草稿以便幂等重跑（保留其他历史版本号，永不删历史版）
            conn.execute("DELETE FROM kb_rule WHERE kb_version = ?", (bundle.kb_version,))
            conn.execute("DELETE FROM kb_chunk WHERE kb_version = ?", (bundle.kb_version,))

            for r in bundle.rules:
                conn.execute(
                    """
                    INSERT INTO kb_rule (
                        rule_id, kb_version, doc_version, intent, city, priority,
                        condition_json, action_json, except_rule_ids, needs_human,
                        authority, effective_from, effective_to, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r["rule_id"], r["kb_version"], r["doc_version"], r["intent"],
                        r["city"], r["priority"],
                        json.dumps(r["condition_json"], ensure_ascii=False),
                        json.dumps(r["action_json"], ensure_ascii=False),
                        json.dumps(r["except_rule_ids"], ensure_ascii=False),
                        1 if r["needs_human"] else 0,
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
                        tsv_tokens, embedding, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        c["chunk_id"], c["kb_version"], c["doc_id"], c["rule_id"],
                        c["parent_chunk_id"],
                        json.dumps(c["must_include"], ensure_ascii=False),
                        c["heading_path"], c["content_type"], c["intent"], c["city"],
                        c["authority"], 1 if c["citable"] else 0,
                        c["doc_version"], c["source_hash"],
                        c["effective_from"], c["effective_to"], c["status"],
                        c["content"], c["tsv_tokens"],
                        json.dumps(c["embedding"]),
                        json.dumps(c["metadata"], ensure_ascii=False),
                    ),
                )

            # 写入 5 张配置表 + 外置领域同义词表
            cfg_count = self._upsert_configs(conn, bundle.configs)
            syn_count = self._upsert_synonyms(conn, bundle.synonyms)

            if activate_pointer:
                conn.execute(
                    """
                    INSERT INTO kb_release_pointer (env_channel, kb_version, updated_by, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(env_channel) DO UPDATE SET
                        kb_version = excluded.kb_version,
                        updated_by = excluded.updated_by,
                        updated_at = excluded.updated_at
                    """,
                    (env_channel, bundle.kb_version, updated_by, now_iso),
                )

        return {
            "rules": len(bundle.rules),
            "chunks": len(bundle.chunks),
            "configs": cfg_count,
            "synonyms": syn_count,
        }

    def _upsert_synonyms(self, conn: sqlite3.Connection, synonyms: list[dict[str, Any]]) -> int:
        if not synonyms:
            return 0
        conn.execute("DELETE FROM cfg_synonyms")
        for row in synonyms:
            conn.execute(
                "INSERT OR REPLACE INTO cfg_synonyms (intent, term, tier, weight) VALUES (?, ?, ?, ?)",
                (row["intent"], row["term"], int(row.get("tier", 1)), float(row.get("weight", 1.0))),
            )
        return len(synonyms)

    def _upsert_configs(self, conn: sqlite3.Connection, configs: dict[str, list[dict]]) -> int:
        total = 0
        if "routes" in configs:
            conn.execute("DELETE FROM cfg_routes")
            for row in configs["routes"]:
                conn.execute(
                    "INSERT INTO cfg_routes VALUES (?, ?, ?, ?, ?, ?, ?)",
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
                    "INSERT INTO cfg_cabinets VALUES (?, ?, ?, ?, ?, ?)",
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
                    "INSERT INTO cfg_categories VALUES (?, ?, ?, ?, ?)",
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
                    "INSERT INTO cfg_weather_airspace VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        row["weather_code"], row["city"], row["event_type"],
                        row["severity"], row["valid_from"], row["valid_to"],
                        1 if row["force_majeure"].strip().lower() == "true" else 0,
                        row["linked_rule_id"],
                    ),
                )
                total += 1
        if "action_whitelist" in configs:
            conn.execute("DELETE FROM cfg_action_whitelist")
            for row in configs["action_whitelist"]:
                conn.execute(
                    "INSERT INTO cfg_action_whitelist VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        row["action_code"], row["action_name"],
                        1 if row["requires_seat_confirm"].strip().lower() == "true" else 0,
                        1 if row["involves_fund"].strip().lower() == "true" else 0,
                        int(row["max_amount_fen"]), row["description"],
                    ),
                )
                total += 1
        return total

    def get_active_version(self, env_channel: str = "prod") -> str:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT kb_version FROM kb_release_pointer WHERE env_channel = ?",
                (env_channel,),
            ).fetchone()
            if not row:
                raise RuntimeError(f"未找到发布通道 {env_channel} 的生效版本，请先导入知识库！")
            return row["kb_version"]

    def switch_release_pointer(
        self,
        target_version: str,
        env_channel: str = "prod",
        updated_by: str = "ops_rollback",
    ) -> str:
        """
        5 分钟回滚（实际毫秒级）的工程实现：
        先校验目标版本在库中存在，再原子切换 kb_release_pointer，旧数据丝毫不删。
        """
        now_iso = datetime.now(TZ).isoformat()
        with self._connect() as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) AS c FROM kb_chunk WHERE kb_version = ?",
                (target_version,),
            ).fetchone()["c"]
            if cnt == 0:
                raise ValueError(f"目标版本 {target_version} 在库中不存在，拒绝切换指针！")
            conn.execute(
                """
                UPDATE kb_release_pointer
                SET kb_version = ?, updated_by = ?, updated_at = ?
                WHERE env_channel = ?
                """,
                (target_version, updated_by, now_iso, env_channel),
            )
        return target_version

    def _row_to_chunk(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["must_include"] = json.loads(d["must_include"])
        d["citable"] = bool(d["citable"])
        d["embedding"] = json.loads(d["embedding"])
        d["metadata"] = json.loads(d["metadata"])
        return d

    def _row_to_rule(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["condition_json"] = json.loads(d["condition_json"])
        d["action_json"] = json.loads(d["action_json"])
        d["except_rule_ids"] = json.loads(d["except_rule_ids"])
        d["needs_human"] = bool(d["needs_human"])
        return d

    def get_rule_with_must_include(
        self,
        rule_id: str,
        kb_version: str | None = None,
    ) -> dict[str, Any]:
        """
        通用关联查询：查到某条规则时，自动读取它的 must_include 数组，
        把绑定的例外/关联规则原文一并从数据库捞出来（绝不在代码里写死 if/else）。
        """
        ver = kb_version or self.get_active_version()
        with self._connect() as conn:
            main_chunk_row = conn.execute(
                "SELECT * FROM kb_chunk WHERE kb_version = ? AND rule_id = ? AND status = 'published'",
                (ver, rule_id),
            ).fetchone()
            if not main_chunk_row:
                raise KeyError(f"版本 {ver} 中未找到规则 {rule_id}")
            main_chunk = self._row_to_chunk(main_chunk_row)

            linked_chunks: list[dict[str, Any]] = []
            for linked_id in main_chunk["must_include"]:
                row = conn.execute(
                    "SELECT * FROM kb_chunk WHERE kb_version = ? AND rule_id = ? AND status = 'published'",
                    (ver, linked_id),
                ).fetchone()
                if row:
                    linked_chunks.append(self._row_to_chunk(row))

        return {"main": main_chunk, "must_include_chunks": linked_chunks}

    def list_active_rules(self, kb_version: str | None = None) -> list[dict[str, Any]]:
        ver = kb_version or self.get_active_version()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM kb_rule WHERE kb_version = ? AND status = 'published' ORDER BY priority ASC",
                (ver,),
            ).fetchall()
        return [self._row_to_rule(r) for r in rows]

    def list_active_chunks(self, kb_version: str | None = None) -> list[dict[str, Any]]:
        ver = kb_version or self.get_active_version()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM kb_chunk WHERE kb_version = ? AND status = 'published'",
                (ver,),
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    def get_action_whitelist(self) -> dict[str, dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM cfg_action_whitelist").fetchall()
        return {
            r["action_code"]: {
                **dict(r),
                "requires_seat_confirm": bool(r["requires_seat_confirm"]),
                "involves_fund": bool(r["involves_fund"]),
            }
            for r in rows
        }

    def get_intent_synonyms(self) -> dict[str, dict[str, list[str]]]:
        """从 cfg_synonyms 读取按意图分组的同义词（tier1=首轮核心词, all=全部扩展词）。"""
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
