"""
Step 1 验收测试：
1. 验证 app/config.py 能正确加载配置并找到上级目录的 知识库/ 与 测评集/；
2. 验证 测评集/ 里的全部 105 条输入、105 条订单事实、105 条标准答案 100% 通过 app/schemas.py 校验；
3. 验证核心防错规则（金额拆分不相等、超 200 元上限、转人工乱给钱、坐席修改不填理由）能被硬拦截。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pydantic import ValidationError

# 把 coding/ 加到导入路径，方便直接 python tests/test_step1_schemas.py 运行
CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.config import settings
from app.schemas import (
    AdjudicationResult,
    EvalQueryRecord,
    FactSnapshot,
    SeatConfirmRequest,
)


def test_config_paths_exist() -> None:
    assert settings.kb_path.exists(), f"未找到知识库目录: {settings.kb_path}"
    assert settings.eval_path.exists(), f"未找到测评集目录: {settings.eval_path}"
    assert (settings.kb_path / "manifest.json").exists(), "缺少知识库 manifest.json"
    print(f"[PASS] 配置加载正常 | 存储引擎={settings.kb_storage_backend} | 无Key模拟模式={settings.is_mock_llm_mode}")
    print(f"       知识库路径: {settings.kb_path}")
    print(f"       测评集路径: {settings.eval_path}")


def test_all_105_eval_records_validate() -> None:
    q_file = settings.eval_path / "105_cockpit_queries.jsonl"
    f_file = settings.eval_path / "105_facts.jsonl"
    g_file = settings.eval_path / "105_ground_truth.jsonl"

    queries = [EvalQueryRecord.model_validate(json.loads(line)) for line in q_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    facts = [FactSnapshot.model_validate(json.loads(line)) for line in f_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    gts = [AdjudicationResult.model_validate(json.loads(line)) for line in g_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert len(queries) == 105, f"期望 105 条 query，实际 {len(queries)}"
    assert len(facts) == 105, f"期望 105 条 facts，实际 {len(facts)}"
    assert len(gts) == 105, f"期望 105 条 ground truth，实际 {len(gts)}"

    # 验证 16 位单号格式检测工具方法：前 100 条全部合法，Q104(空)/Q105(4位) 格式非法
    assert all(q.is_valid_order_id_format() for q in queries[:100])
    q_map = {q.case_id: q for q in queries}
    assert not q_map["Q104"].is_valid_order_id_format()
    assert not q_map["Q105"].is_valid_order_id_format()
    print("[PASS] 105 条座舱输入 + 105 条订单事实 + 105 条标准答案 100% 通过 Pydantic 结构校验！")


def test_guardrails_block_bad_data() -> None:
    # 1. 金额拆分不等 -> 必须拦截
    try:
        AdjudicationResult(
            case_id="T1",
            order_id="6016371053020001",
            stage_outcome="ADJUDICATED",
            intent="超时催送",
            liability="平台/运力责任",
            decision_summary="测试错误拆分",
            recommended_action="ACT-COUPON-NO-THRESHOLD",
            refund_amount_fen=0,
            coupon_amount_fen=1000,
            compensation_amount_fen=2000,  # 故意不等
        )
        raise AssertionError("金额拆分不等未被拦截！")
    except ValidationError:
        pass

    # 2. 单项金额超 200 元（20000 分）-> 必须拦截
    try:
        AdjudicationResult(
            case_id="T2",
            order_id="6016371053020001",
            stage_outcome="ADJUDICATED",
            intent="超时催送",
            liability="平台/运力责任",
            decision_summary="测试超上限",
            recommended_action="ACT-COUPON-NO-THRESHOLD",
            refund_amount_fen=0,
            coupon_amount_fen=25000,  # 250 元 > 200 元硬上限
            compensation_amount_fen=25000,
        )
        raise AssertionError("超 200 元上限未被拦截！")
    except ValidationError:
        pass

    # 3. 转人工却给了赔付金额 -> 必须拦截
    try:
        AdjudicationResult(
            case_id="T3",
            order_id="6016371053020001",
            stage_outcome="TRANSFER_HUMAN",
            intent="其他 / 无法归类",
            liability="无（范围外/入口拦截）",
            decision_summary="测试转人工带钱",
            recommended_action="ACT-TRANSFER-HUMAN",
            refund_amount_fen=0,
            coupon_amount_fen=500,
            compensation_amount_fen=500,
            needs_human=True,
        )
        raise AssertionError("转人工非 0 金额未被拦截！")
    except ValidationError:
        pass

    # 4. 坐席修改或否决却不填理由 -> 必须拦截
    try:
        SeatConfirmRequest(
            case_id="Q001",
            order_id="6016371053020001",
            decision="MODIFY",
            reason="   ",  # 空白理由
        )
        raise AssertionError("坐席修改未填理由未被拦截！")
    except ValidationError:
        pass

    print("[PASS] 4 项硬防线拦截测试全部通过（金额拆分 / 200元上限 / 转人工0元 / 修改必填理由）！")


if __name__ == "__main__":
    test_config_paths_exist()
    test_all_105_eval_records_validate()
    test_guardrails_block_bad_data()
    print("\n=== Step 1 全部验收通过！===")
