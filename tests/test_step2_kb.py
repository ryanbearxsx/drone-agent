"""
Step 2 验收测试：
1. 解析 知识库/ 全部 11 份 .md + 6 张 .csv，生成 1024 维向量并原子写入 SQLite；
2. 校验 26 条 kb_rule、80 条 kb_chunk（26规则 + 8SOP + 8话术 + 10FAQ + 8历史案例 + 20航线柜机实体）、42 条配置实体 100% 入库；
3. 验证 must_include 自动关联：查 COMP-TIMEOUT-001 自动带回 COMP-EX-001 和 COMP-EX-002；查 COMP-TIMEOUT-003 自动带回 COMP-TIMEOUT-001；
4. 验证 citable 严格权限边界：只有 A 级 rule 为 True，SOP/话术/FAQ/历史案例/实体全为 False；
5. 验证 kb_release_pointer 原子切版与回滚（v1.0.0 -> v1.0.1-canary -> 回滚回 v1.0.0）。
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.kb.loader import load_kb_from_disk
from app.kb.store_sqlite import SQLiteKBStore


def main() -> None:
    # 1. 加载知识库（自动检测 .env：有 Key 且联网时走真实云端 BGE-M3，否则降级本地词向量）
    bundle = load_kb_from_disk(use_remote_embedding=True)
    store = SQLiteKBStore()
    stats = store.ingest_bundle(bundle, env_channel="prod", updated_by="step2_test")

    print(f"[PASS] 知识库入库完成 | 版本={bundle.kb_version} | 向量来源={bundle.embedding_source}")
    print(f"       kb_rule={stats['rules']} 条 | kb_chunk={stats['chunks']} 块 | 配置表实体={stats['configs']} 行")

    assert stats["rules"] == 26, f"期望 26 条规则，实际 {stats['rules']}"
    assert stats["chunks"] == 80, f"期望 80 个文本块，实际 {stats['chunks']}"
    assert stats["configs"] == 42, f"期望 42 行配置实体，实际 {stats['configs']}"

    # 2. 校验向量维度与 citable 权限红线
    chunks = store.list_active_chunks()
    type_counts = Counter(c["content_type"] for c in chunks)
    print(f"       文本块类型分布: {dict(type_counts)}")
    for c in chunks:
        assert len(c["embedding"]) == 1024, f"{c['chunk_id']} 向量维度不是 1024"
        if c["content_type"] == "rule" and c["authority"] == "A":
            assert c["citable"] is True, f"A 级规则 {c['chunk_id']} 必须 citable=True"
        else:
            assert c["citable"] is False, f"非规则块 {c['chunk_id']} 严禁 citable=True"

    # 校验过时冲突案例 CASE-001 元数据完整入库
    case001 = next(c for c in chunks if c["chunk_id"] == "CASE-001#c0")
    assert case001["authority"] == "C" and case001["citable"] is False
    assert case001["metadata"]["outdated_conflict"] is True
    print("[PASS] 向量维度(1024)、citable 权限边界、C 级过时案例标记全部校验通过！")

    # 3. 验证 must_include 自动关联（零硬编码）
    t1 = store.get_rule_with_must_include("COMP-TIMEOUT-001")
    linked_ids_1 = [x["rule_id"] for x in t1["must_include_chunks"]]
    assert set(linked_ids_1) == {"COMP-EX-001", "COMP-EX-002"}, f"自动关联异常: {linked_ids_1}"
    print(f"[PASS] must_include 自动关联生效: COMP-TIMEOUT-001 -> {linked_ids_1}")

    t3 = store.get_rule_with_must_include("COMP-TIMEOUT-003")
    linked_ids_3 = [x["rule_id"] for x in t3["must_include_chunks"]]
    assert "COMP-TIMEOUT-001" in linked_ids_3, f"补差条款未关联主条款: {linked_ids_3}"
    print(f"[PASS] 正文引用自动关联生效: COMP-TIMEOUT-003 -> {linked_ids_3}")

    # 4. 验证动作白名单配置表查询
    whitelist = store.get_action_whitelist()
    assert len(whitelist) == 11
    assert whitelist["ACT-COUPON-NO-THRESHOLD"]["max_amount_fen"] == 20000
    assert whitelist["ACT-TRANSFER-HUMAN"]["involves_fund"] is False
    print(f"[PASS] 动作白名单表查询正常（共 {len(whitelist)} 个动作编码）！")

    # 5. 验证版本指针原子切换与秒级回滚（不删历史版本）
    # 用本地向量快速构造一个测试版 v1.0.1-test 验证切换与回滚
    test_bundle = load_kb_from_disk(kb_version_override="v1.0.1-test", use_remote_embedding=False)
    store.ingest_bundle(test_bundle, env_channel="prod", updated_by="canary_release", activate_pointer=True)
    assert store.get_active_version("prod") == "v1.0.1-test"
    store.switch_release_pointer("v1.0.0", env_channel="prod", updated_by="ops_rollback")
    assert store.get_active_version("prod") == "v1.0.0"
    print("[PASS] 版本指针切换与回滚测试通过: v1.0.0 -> v1.0.1-test -> 回滚回 v1.0.0！")

    print("\n=== Step 2 全部验收通过！===")


if __name__ == "__main__":
    main()
