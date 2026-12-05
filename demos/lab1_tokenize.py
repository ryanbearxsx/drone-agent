"""
实验 1：深入理解 tokenize_chinese(text) 与 jieba 分词内核原理

直接运行：
    & "D:\Program Files\Python\Python\python.exe" coding/demos/lab1_tokenize.py

包含 4 个直观实验：
  1. 对比裸 jieba vs 我们的 tokenize_chinese（为什么必须先正则保护规则编号并滤标点）
  2. 对比精确模式(lcut) vs 搜索引擎模式(lcut_for_search)（为什么 BM25 必须用搜索引擎模式）
  3. 透视 jieba 底层：直接打印出内部的「DAG 有向无环图」和「动态规划最大概率路径」
  4. 调优实战：对比 jieba.add_word("起降柜") 前后的切词变化
"""

from __future__ import annotations

import sys
from pathlib import Path

import jieba

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.kb.loader import tokenize_chinese


def exp1_protect_rule_ids() -> None:
    print("=" * 72)
    print("【实验 1】裸 jieba vs 我们的 tokenize_chinese（规则编号保护与标点过滤）")
    print("=" * 72)
    sample = "【COMP-TIMEOUT-001 超时分段赔付标准】深圳SZ-001航线因暴雨橙色预警(WX-RAIN-ORANGE)触发盘旋等待"
    print(f"原文：{sample}\n")

    raw_cut = jieba.lcut(sample)
    our_tokens = tokenize_chinese(sample).split()

    print(f"1) 裸 jieba.lcut 结果（共 {len(raw_cut)} 个）：")
    print("  ", raw_cut)
    print("   -> 观察：COMP-TIMEOUT-001、SZ-001、WX-RAIN-ORANGE 全被横杠 '-' 切碎了，还混进一堆标点！\n")

    print(f"2) tokenize_chinese 结果（共 {len(our_tokens)} 个）：")
    print("  ", our_tokens)
    print("   -> 观察：最前面完整保住了 COMP-TIMEOUT-001 / SZ-001 / WX-RAIN-ORANGE，且标点已清干净！\n")


def exp2_lcut_vs_search() -> None:
    print("=" * 72)
    print("【实验 2】精确模式 (lcut) vs 搜索引擎模式 (lcut_for_search)")
    print("=" * 72)
    sample = "张江人工智能岛起降柜无人机外卖配送"
    print(f"原文：{sample}\n")
    print("1) 精确模式 lcut         :", jieba.lcut(sample))
    print("2) 搜索引擎模式 for_search:", jieba.lcut_for_search(sample))
    print("   -> 观察：'人工智能' 被二次拆出了 '人工'/'智能'，'无人机' 被二次拆出了 '无人'/'人机'，")
    print("      这样用户只搜 '智能' 或 '无人' 时，BM25 倒排索引也能召回！\n")


def exp3_peek_jieba_dag_and_dp() -> None:
    print("=" * 72)
    print("【实验 3】透视 jieba 底层内核：DAG 有向无环图 + 动态规划(DP)最大概率路径")
    print("=" * 72)
    sentence = "超时分段赔付"
    print(f"测试句子：{sentence}（下标 0~{len(sentence)-1}：{[f'{i}:{ch}' for i, ch in enumerate(sentence)]}）\n")

    # 强制先初始化词典，直接调 jieba 内部核心对象 jieba.dt
    jieba.initialize()
    dag = jieba.dt.get_DAG(sentence)
    print("1) 第 2 步生成的 DAG（字典含义：从字位置 i 出发，能组成词典里合法词的结束位置列表）：")
    for i, ends in dag.items():
        candidates = [f"{i}->{j}「{sentence[i:j+1]}」(词频={jieba.dt.FREQ.get(sentence[i:j+1], 0)})" for j in ends]
        print(f"   位置 {i}({sentence[i]}): " + "  |  ".join(candidates))

    route: dict[int, tuple[float, int]] = {}
    jieba.dt.calc(sentence, dag, route)
    print("\n2) 第 3 步从后往前动态规划(DP)算出的最优路径 route[i] = (最大对数概率, 最优词结束位置)：")
    for i in range(len(sentence)):
        prob, best_end = route[i]
        print(f"   位置 {i}({sentence[i]}): logP={prob:.4f} -> 最优选取「{sentence[i:best_end+1]}」(跳到位置 {best_end+1})")

    # 按最优路径从 0 走到末尾
    result = []
    pos = 0
    while pos < len(sentence):
        best_end = route[pos][1]
        result.append(sentence[pos : best_end + 1])
        pos = best_end + 1
    print(f"\n3) 沿着 route 顺藤摸瓜走完的最优切词结果：{result}\n")


def exp4_custom_domain_dict() -> None:
    print("=" * 72)
    print("【实验 4】实战调优：给前缀词典动态加入美团无人机业务词")
    print("=" * 72)
    sample = "餐品已降入起降柜，空投柜屏幕黑屏无法开柜"
    print(f"原文：{sample}\n")
    print("加词前 lcut:", jieba.lcut(sample))

    # 动态往内存前缀词典里注册业务专有词
    jieba.add_word("起降柜", freq=50000)
    jieba.add_word("空投柜", freq=50000)

    print("加词后 lcut:", jieba.lcut(sample))
    print("   -> 观察：'起降 / 柜'、'空投 / 柜' 瞬间合并成完整业务词 '起降柜'、'空投柜'！\n")


if __name__ == "__main__":
    exp1_protect_rule_ids()
    exp2_lcut_vs_search()
    exp3_peek_jieba_dag_and_dp()
    exp4_custom_domain_dict()
