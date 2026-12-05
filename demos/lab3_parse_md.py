"""
实验 3：深入理解 _parse_md_file 单遍扫描状态机 + must_include 双源防环提取

在 coding/demos/ 目录下直接运行：
    & "D:\Program Files\Python\Python\python.exe" lab3_parse_md.py

包含 3 个直观实验：
  1. 慢动作逐行直播状态机：亲眼看「目录 / 修订记录 / 空章节 / 最后一条收尾结算」怎么被 O(N) 一遍切干净
  2. 拆解 must_include 提取过程：显式绑定例外 + 正文 [参见 ...] + 过滤非规则 + 防自环去重
  3. 直调真实 _parse_md_file 解析硬盘上两份真实文档，对比「A 级规则双写」vs「SOP 单写」
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.config import settings
from app.kb.loader import (
    BACKTICK_ID_RE,
    NOISE_HEADINGS,
    SECTION_HEADING_RE,
    SEE_REF_RE,
    _parse_md_file,
)


def exp1_state_machine_trace() -> None:
    print("=" * 76)
    print("【实验 1】慢动作逐行直播：单遍扫描状态机（O(N) 一次扫完切块 + 去噪）")
    print("=" * 76)

    mock_md = """# 超时赔付制度（v3.3）
## 目录
- 1. 超时赔付
- 2. 补差核对
## 修订记录
- 2026-03-01 新增暴雨橙色预警条款
## 正式条款
### COMP-EMPTY-001 这是一个故意留空的章节

### COMP-TIMEOUT-001 超时分段赔付标准
- **适用意图**：超时催送
- **绑定例外**：`COMP-EX-001`、`COMP-EX-002`
- **条款原文**：非不可抗力超时10-15分赔40%，详见 [参见 COMP-EX-001]。
### COMP-TIMEOUT-003 超时赔付金额复核与补差
- **适用意图**：赔付与费用争议
- **条款原文**：按实际超时套用 [参见 COMP-TIMEOUT-001] 核算补差。"""

    sections: list[tuple[str, str, list[str]]] = []
    cur_id: str | None = None
    cur_title = ""
    cur_lines: list[str] = []
    skip_noise = False

    print(f"{'行号':<4} {'skip_noise':<11} {'cur_id':<18} {'动作与原因'}")
    print("-" * 76)

    for line_no, raw_line in enumerate(mock_md.splitlines(), start=1):
        line = raw_line.rstrip()

        if line.startswith("# "):
            print(f"L{line_no:<3} {str(skip_noise):<11} {str(cur_id):<18} 捕获文档主标题: {line[2:]}")
            continue

        if line.startswith("## "):
            h2_title = line[3:].strip()
            skip_noise = h2_title in NOISE_HEADINGS
            action = f"命中噪声章节「{h2_title}」-> 开启吞行模式" if skip_noise else f"进入正常章节「{h2_title}」-> 恢复解析"
            print(f"L{line_no:<3} {str(skip_noise):<11} {str(cur_id):<18} {action}")
            continue

        if skip_noise:
            print(f"L{line_no:<3} {str(skip_noise):<11} {str(cur_id):<18} [丢弃噪声行] {line}")
            continue

        m = SECTION_HEADING_RE.match(line)
        if m:
            if cur_id:
                if any(l.strip() for l in cur_lines):
                    sections.append((cur_id, cur_title, cur_lines))
                    print(f"L{line_no:<3} {str(skip_noise):<11} {str(cur_id):<18} [封箱上一条] {cur_id}（有效行数={len(cur_lines)}）")
                else:
                    print(f"L{line_no:<3} {str(skip_noise):<11} {str(cur_id):<18} [丢弃空章节] {cur_id} 没有任何正文行！")
            cur_id = m.group(1).strip()
            cur_title = m.group(2).strip()
            cur_lines = []
            print(f"L{line_no:<3} {str(skip_noise):<11} {str(cur_id):<18} [开启新条款] {cur_id} ({cur_title})")
        elif cur_id is not None:
            cur_lines.append(line)
            preview = line if len(line) <= 32 else line[:32] + "..."
            print(f"L{line_no:<3} {str(skip_noise):<11} {str(cur_id):<18} [追加正文] {preview or '(空行)'}")

    # 关键边界：循环结束时最后一条还在缓存里，必须手动做一次「收尾结算」！
    if cur_id and any(l.strip() for l in cur_lines):
        sections.append((cur_id, cur_title, cur_lines))
        print(f"EOF  {str(skip_noise):<11} {str(cur_id):<18} [收尾封箱最后一条] {cur_id}（有效行数={len(cur_lines)}）")

    print(f"\n-> 最终安全切出 {len(sections)} 条有效条款：{[s[0] for s in sections]}")
    print("   （目录、修订记录、空章节 COMP-EMPTY-001 全部自动滤除，且最后一条绝不漏！）\n")


def exp2_must_include_pipeline() -> None:
    print("=" * 76)
    print("【实验 2】慢动作拆解 must_include：双源抽取 + 过滤非规则 + 防自环保序去重")
    print("=" * 76)

    item_id = "COMP-TIMEOUT-001"
    sample_lines = [
        "- **绑定例外**：`COMP-EX-001`、`COMP-EX-002`",
        "- **条款原文**：本条 [参见 COMP-TIMEOUT-001] 自身不重复收；遇暴雨走 [参见 COMP-EX-002]；操作见 [参见 SOP-TIMEOUT-01]。",
    ]
    body_text = "\n".join(sample_lines)
    print(f"当前条款：{item_id}")
    print(f"测试文本：\n  {sample_lines[0]}\n  {sample_lines[1]}\n")

    # 源 1：显式绑定例外行
    explicit_excepts: list[str] = []
    for ln in sample_lines:
        if "**绑定例外**" in ln:
            explicit_excepts.extend(BACKTICK_ID_RE.findall(ln))
    print(f"1) 源 1（显式绑定例外行反引号抽取）      : {explicit_excepts}")

    # 源 2：正文 [参见 XXX]，只保留 RULE- / COMP- 开头的正式规则
    all_see_refs = SEE_REF_RE.findall(body_text)
    inline_rule_refs = [r for r in all_see_refs if r.startswith(("RULE-", "COMP-"))]
    print(f"2) 源 2（正文所有 [参见 XXX]）           : {all_see_refs}")
    print(f"   过滤掉 SOP/话术，只留 RULE-/COMP- 规则 : {inline_rule_refs}")

    # 合并 + 防自环(ref != item_id) + 保序去重
    must_include: list[str] = []
    for ref in explicit_excepts + inline_rule_refs:
        if ref == item_id:
            print(f"   [防自环拦截] 丢弃指向自身的引用: {ref}")
            continue
        if ref in must_include:
            print(f"   [去重拦截]   丢弃重复引用: {ref}")
            continue
        must_include.append(ref)

    print(f"3) 最终入库 must_include                 : {must_include}\n")


def exp3_real_kb_files() -> None:
    print("=" * 76)
    print("【实验 3】实跑真实 _parse_md_file：对比硬盘上的「规则文档」vs「SOP 文档」")
    print("=" * 76)

    manifest = json.loads((settings.kb_path / "manifest.json").read_text(encoding="utf-8"))
    targets = [
        "02_赔付制度/超时赔付制度_v3.3.md",
        "03_处置SOP/超时与取消处置SOP_v2.0.md",
    ]
    for target_path in targets:
        entry = next(f for f in manifest["files"] if f["path"] == target_path)
        rules, chunks = _parse_md_file(entry, settings.kb_path, kb_version="v1.0.0")
        print(f"文件：{target_path}")
        print(f"  -> 产出 kb_rule = {len(rules)} 条 | kb_chunk = {len(chunks)} 块")
        for c in chunks:
            print(
                f"     chunk={c['chunk_id']:<20} type={c['content_type']:<4} "
                f"auth={c['authority']} citable={str(c['citable']):<5} "
                f"intent={c['intent']:<8} must_include={c['must_include']}"
            )
        print()


if __name__ == "__main__":
    exp1_state_machine_trace()
    exp2_must_include_pipeline()
    exp3_real_kb_files()
