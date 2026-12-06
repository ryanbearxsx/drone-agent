"""
B-⑧ 坐席确认 + B-⑨ 幂等执行（含执行前参数二次复核与 dry-run）+ 阶段 C 反馈回流与 5 类分歧台账。
"""

from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from app.config import PROJECT_ROOT
from app.schemas import (
    AdjudicationResult,
    DivergenceRecord,
    ExecutionReceipt,
    SeatConfirmRequest,
)

TZ = timezone(timedelta(hours=8))

# 5 类分歧到唯一负责模块的强制映射（防止归因混乱）
DIVERGENCE_MODULE_MAP = {
    "意图错": "意图识别模块",
    "事实错": "事实取证模块",
    "规则错": "知识库（规则库）模块",
    "检索错": "召回与重排模块",
    "表达错": "裁定与 Prompt 模块",
}


class FeedbackLedgerStore:
    """本地 SQLite 留痕与幂等账本（coding/data/feedback_ledger.db）。"""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or (PROJECT_ROOT / "data" / "feedback_ledger.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        ddl = """
        CREATE TABLE IF NOT EXISTS seat_confirm_logs (
            id                   INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id              TEXT NOT NULL,
            order_id             TEXT NOT NULL,
            seat_id              TEXT NOT NULL,
            decision             TEXT NOT NULL,     -- ACCEPT / MODIFY / REJECT
            reason               TEXT NOT NULL,
            original_action      TEXT NOT NULL,
            final_action         TEXT NOT NULL,
            final_refund_fen     INTEGER NOT NULL,
            final_coupon_fen     INTEGER NOT NULL,
            adjudication_version INTEGER NOT NULL,
            created_at           TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS execution_receipts (
            idempotency_key   TEXT PRIMARY KEY,     -- case_id:action_code:version（硬防重复发券/退款）
            case_id           TEXT NOT NULL,
            order_id          TEXT NOT NULL,
            seat_id           TEXT NOT NULL,
            action_code       TEXT NOT NULL,
            refund_amount_fen INTEGER NOT NULL,
            coupon_amount_fen INTEGER NOT NULL,
            dry_run           INTEGER NOT NULL,
            accepted          INTEGER NOT NULL,
            message           TEXT NOT NULL,
            created_at        TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS divergence_ledger (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id          TEXT NOT NULL,
            order_id         TEXT NOT NULL,
            expected_summary TEXT NOT NULL,
            actual_summary   TEXT NOT NULL,
            divergence_type  TEXT NOT NULL,         -- 意图错/事实错/规则错/检索错/表达错
            owner_module     TEXT NOT NULL,
            recorder         TEXT NOT NULL,
            status           TEXT NOT NULL,
            created_at       TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS adjudication_snapshots (
            case_id           TEXT PRIMARY KEY,
            order_id          TEXT NOT NULL,
            trace_id          TEXT NOT NULL,
            kb_version        TEXT NOT NULL,
            adjudication_json TEXT NOT NULL,
            created_at        TEXT NOT NULL,
            updated_at        TEXT NOT NULL
        );
        """
        with self._connect() as conn:
            conn.executescript(ddl)

    def save_adjudication_snapshot(
        self,
        case_id: str,
        adjudication: AdjudicationResult,
        trace_id: str = "",
        kb_version: str = "",
    ) -> None:
        """持久化最近一次裁定快照（取代进程内内存字典，服务重启或多进程不丢状态）。"""
        now_iso = datetime.now(TZ).isoformat()
        payload_json = adjudication.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO adjudication_snapshots (
                    case_id, order_id, trace_id, kb_version, adjudication_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id) DO UPDATE SET
                    order_id = excluded.order_id,
                    trace_id = excluded.trace_id,
                    kb_version = excluded.kb_version,
                    adjudication_json = excluded.adjudication_json,
                    updated_at = excluded.updated_at
                """,
                (case_id, adjudication.order_id, trace_id, kb_version, payload_json, now_iso, now_iso),
            )

    def get_adjudication_snapshot(self, case_id: str) -> Optional[AdjudicationResult]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT adjudication_json FROM adjudication_snapshots WHERE case_id = ?",
                (case_id,),
            ).fetchone()
        if not row:
            return None
        return AdjudicationResult.model_validate_json(row["adjudication_json"])

    def confirm_and_execute(
        self,
        confirm: SeatConfirmRequest,
        adjudication: AdjudicationResult,
        action_whitelist: dict[str, dict[str, Any]],
        dry_run: bool = True,
    ) -> ExecutionReceipt:
        """
        执行 B-⑧（坐席确认）-> 执行前参数二次复核 -> B-⑨（以坐席身份幂等执行）。
        """
        now_iso = datetime.now(TZ).isoformat()

        # 1. 决定最终执行参数
        if confirm.decision == "REJECT":
            final_action = "ACT-TRANSFER-HUMAN"
            final_refund = 0
            final_coupon = 0
        elif confirm.decision == "MODIFY":
            final_action = confirm.modified_action or adjudication.recommended_action
            final_refund = (
                confirm.modified_refund_fen
                if confirm.modified_refund_fen is not None
                else adjudication.refund_amount_fen
            )
            final_coupon = (
                confirm.modified_coupon_fen
                if confirm.modified_coupon_fen is not None
                else adjudication.coupon_amount_fen
            )
            # PM 收尾硬规则：坐席修改过的动作与金额，执行前必须用同一套白名单与上限二次复核！
            if final_action not in action_whitelist or final_action == "ACT-REJECT-ENTRY":
                raise ValueError(f"执行前参数复核拦截：动作编码 `{final_action}` 不在允许的白名单中")
            max_cap = action_whitelist[final_action]["max_amount_fen"]
            if final_action in ("ACT-FULL-REFUND", "ACT-PARTIAL-REFUND") and final_refund > max_cap:
                raise ValueError(f"执行前参数复核拦截：修改后退款 {final_refund} 分超过上限 {max_cap} 分")
            if final_action in ("ACT-COUPON-NO-THRESHOLD", "ACT-REISSUE-COUPON") and final_coupon > max_cap:
                raise ValueError(f"执行前参数复核拦截：修改后发券 {final_coupon} 分超过上限 {max_cap} 分")
            if final_refund > 20000 or final_coupon > 20000:
                raise ValueError("执行前参数复核拦截：单项赔付严禁超过 20000 分（200 元）")
        else:
            # ACCEPT
            final_action = adjudication.recommended_action
            final_refund = adjudication.refund_amount_fen
            final_coupon = adjudication.coupon_amount_fen

        # 2. 拼装幂等键（对齐 PM 流程规则：case_id + 动作 + 版本）
        idem_key = f"{confirm.case_id}:{final_action}:v{confirm.adjudication_version}"

        with self._connect() as conn:
            # 无论是否命中幂等，坐席确认操作都先落留痕表
            conn.execute(
                """
                INSERT INTO seat_confirm_logs (
                    case_id, order_id, seat_id, decision, reason,
                    original_action, final_action, final_refund_fen, final_coupon_fen,
                    adjudication_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    confirm.case_id, confirm.order_id, confirm.seat_id, confirm.decision,
                    confirm.reason, adjudication.recommended_action, final_action,
                    final_refund, final_coupon, confirm.adjudication_version, now_iso,
                ),
            )

            # 3. 原子幂等写入（INSERT OR IGNORE 配合 PRIMARY KEY 唯一约束，彻底杜绝高并发竞态重复发券！）
            if confirm.decision == "REJECT":
                msg = f"坐席 {confirm.seat_id} 已否决建议（理由：{confirm.reason}），工单已转人工处理"
            else:
                mode_tag = "[DRY-RUN模拟]" if dry_run else "[生产执行]"
                msg = (
                    f"{mode_tag} 已以坐席 {confirm.seat_id} 身份执行 {final_action}："
                    f"退款 {final_refund/100:.2f} 元、发券 {final_coupon/100:.2f} 元（参数核对一致）"
                )

            cur = conn.execute(
                """
                INSERT OR IGNORE INTO execution_receipts (
                    idempotency_key, case_id, order_id, seat_id, action_code,
                    refund_amount_fen, coupon_amount_fen, dry_run, accepted, message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    idem_key, confirm.case_id, confirm.order_id, confirm.seat_id,
                    final_action, final_refund, final_coupon,
                    1 if dry_run else 0, 1, msg, now_iso,
                ),
            )
            if cur.rowcount == 0:
                existing = conn.execute(
                    "SELECT * FROM execution_receipts WHERE idempotency_key = ?",
                    (idem_key,),
                ).fetchone()
                return ExecutionReceipt(
                    idempotency_key=idem_key,
                    case_id=existing["case_id"],
                    order_id=existing["order_id"],
                    seat_id=existing["seat_id"],
                    action_code=existing["action_code"],
                    refund_amount_fen=existing["refund_amount_fen"],
                    coupon_amount_fen=existing["coupon_amount_fen"],
                    dry_run=bool(existing["dry_run"]),
                    accepted=bool(existing["accepted"]),
                    duplicate_blocked=True,
                    message=f"命中幂等键 {idem_key}，已拦截重复提交（原回执：{existing['message']}）",
                )

            # 5. 阶段 C 闭环回流：坐席选择「修改」或「否决」时，自动入 5 类分歧台账待周度复盘
            if confirm.decision in ("MODIFY", "REJECT"):
                div_type = "表达错"
                if "意图" in confirm.reason:
                    div_type = "意图错"
                elif "事实" in confirm.reason or "轨迹" in confirm.reason:
                    div_type = "事实错"
                elif "规则" in confirm.reason or "口径" in confirm.reason:
                    div_type = "规则错"
                elif "召回" in confirm.reason or "检索" in confirm.reason:
                    div_type = "检索错"
                conn.execute(
                    """
                    INSERT INTO divergence_ledger (
                        case_id, order_id, expected_summary, actual_summary,
                        divergence_type, owner_module, recorder, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        confirm.case_id,
                        confirm.order_id,
                        f"坐席({confirm.decision}): {final_action} 退款{final_refund/100:.0f}元 发券{final_coupon/100:.0f}元 | 理由={confirm.reason}",
                        f"Agent建议: {adjudication.recommended_action} 退款{adjudication.refund_amount_fen/100:.0f}元 发券{adjudication.coupon_amount_fen/100:.0f}元",
                        div_type,
                        DIVERGENCE_MODULE_MAP[div_type],
                        confirm.seat_id,
                        "待处理",
                        now_iso,
                    ),
                )

        return ExecutionReceipt(
            idempotency_key=idem_key,
            case_id=confirm.case_id,
            order_id=confirm.order_id,
            seat_id=confirm.seat_id,
            action_code=final_action,
            refund_amount_fen=final_refund,
            coupon_amount_fen=final_coupon,
            dry_run=dry_run,
            accepted=True,
            duplicate_blocked=False,
            message=msg,
        )

    def record_divergence(self, record: DivergenceRecord) -> None:
        now_iso = datetime.now(TZ).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO divergence_ledger (
                    case_id, order_id, expected_summary, actual_summary,
                    divergence_type, owner_module, recorder, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.case_id, record.order_id, record.expected_summary,
                    record.actual_summary, record.divergence_type, record.owner_module,
                    record.recorder, record.status, now_iso,
                ),
            )

    def list_divergences(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM divergence_ledger ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def export_divergences_csv(self, out_path: Path) -> int:
        rows = self.list_divergences()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "id", "case_id", "order_id", "divergence_type", "owner_module",
                "expected_summary", "actual_summary", "recorder", "status", "created_at",
            ])
            for r in rows:
                w.writerow([
                    r["id"], r["case_id"], r["order_id"], r["divergence_type"], r["owner_module"],
                    r["expected_summary"], r["actual_summary"], r["recorder"], r["status"], r["created_at"],
                ])
        return len(rows)
