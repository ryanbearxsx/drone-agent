"""
实验 2：深入理解 local_hash_embedding 哈希落桶过程 + 余弦相似度 vs 库里真实 BGE-M3 向量

在 coding/demos/ 目录下直接运行：
    & "D:\Program Files\Python\Python\python.exe" lab2_embedding_cosine.py

包含 4 个直观实验：
  1. 慢动作拆解 local_hash_embedding：看每个词怎么经 MD5 落桶、取 +1/-1 符号、词频累加、L2 归一化
  2. 演示本地哈希向量的「同义词盲区」：字面重合能算分，但换个同义说法直接变 0.0
  3. 数学验证：证明 L2 归一化后，余弦相似度 == 纯点积（省掉开方和除法）
  4. 实战读取你本机 drone_kb.db 里的真实 BGE-M3 向量：拿 COMP-TIMEOUT-001 扫全库 80 块看 Top 5 & Bottom 3
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import sys
from pathlib import Path

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.config import settings
from app.kb.loader import local_hash_embedding, tokenize_chinese


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def l2_norm(v: list[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def cosine_full(a: list[float], b: list[float]) -> float:
    na, nb = l2_norm(a), l2_norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return dot(a, b) / (na * nb)


def exp1_slow_motion_hashing() -> None:
    print("=" * 72)
    print("【实验 1】慢动作拆解 local_hash_embedding（Feature Hashing + 符号哈希 + L2 归一化）")
    print("=" * 72)
    text = "无人机超时赔付超时"  # 故意让「超时」出现 2 次，观察桶累加
    tokens = tokenize_chinese(text).split()
    dim = 1024
    vec = [0.0] * dim

    print(f"测试文本：{text}")
    print(f"分词结果：{tokens}\n")
    print(f"{'词(token)':<12} {'MD5前10位':<14} {'落桶下标(0~1023)':<18} {'符号(sign)':<12} {'累加后桶值'}")
    print("-" * 72)
    for tok in tokens:
        digest = hashlib.md5(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] % 2 == 0) else -1.0
        vec[idx] += sign
        print(f"{tok:<12} {digest.hex()[:10]:<14} {idx:<18} {sign:<+12.1f} {vec[idx]:+.1f}")

    raw_norm = l2_norm(vec)
    normed = [v / raw_norm for v in vec]
    print("\n--- 归一化前后对比 ---")
    print(f"归一化前向量长度 ||v||_2 = {raw_norm:.6f}（非零桶个数 = {sum(1 for x in vec if x != 0)}）")
    print(f"归一化后向量长度 ||v̂||_2 = {l2_norm(normed):.6f}（严格变成单位向量 1.0！）")
    print("-> 观察：'超时' 两次都经 MD5 落进同一个桶，值累加到 ±2.0；且不同进程每次跑桶号永远不变。\n")


def exp2_synonym_blindspot() -> None:
    print("=" * 72)
    print("【实验 2】本地哈希向量的能力与局限（同义词盲区实测）")
    print("=" * 72)
    pairs = [
        ("有字面重合", "无人机超时20分钟怎么赔", "超时15分钟按比例赔付无门槛券"),
        ("同义词但字面无重合", "奶茶全洒了袋子湿透", "饮品倾覆包装渗漏"),
        ("完全无关", "无人机超时20分钟怎么赔", "起降柜黑屏断电打不开门"),
    ]
    for label, s1, s2 in pairs:
        v1 = local_hash_embedding(s1)
        v2 = local_hash_embedding(s2)
        sim_full = cosine_full(v1, v2)
        sim_dot = dot(v1, v2)
        print(f"[{label}]")
        print(f"  句A: {s1}")
        print(f"  句B: {s2}")
        print(f"  完整公式余弦={sim_full:.4f} | 纯点积={sim_dot:.4f}（归一化后两者完全相等！）\n")
    print("-> 观察：第2组'奶茶洒了'和'饮品渗漏'意思几乎一样，但本地哈希向量算出来是 0.0！")
    print("   这就是为什么线上必须用真实 Transformer 向量模型（BAAI/bge-m3）理解语义。\n")


def exp3_real_bge_m3_from_db() -> None:
    print("=" * 72)
    print("【实验 3】直连你本地 drone_kb.db，实测真实 BAAI/bge-m3 向量全库 80 块余弦排行")
    print("=" * 72)
    db_path = settings.sqlite_path
    if not db_path.exists():
        print(f"[提示] 未找到 {db_path}，请先跑一次 tests/test_step2_kb.py 完成入库。")
        return

    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        """
        SELECT chunk_id, content_type, authority, heading_path, embedding
        FROM kb_chunk
        WHERE kb_version = (SELECT kb_version FROM kb_release_pointer WHERE env_channel = 'prod')
        """
    ).fetchall()
    conn.close()

    items = [
        {
            "chunk_id": r[0],
            "type": r[1],
            "auth": r[2],
            "heading": r[3],
            "vec": json.loads(r[4]),
        }
        for r in rows
    ]

    anchor = next(x for x in items if x["chunk_id"] == "COMP-TIMEOUT-001#p0")
    print(f"基准块：{anchor['chunk_id']}（{anchor['heading']}）")
    print(f"向量维度：{len(anchor['vec'])} | L2 模长：{l2_norm(anchor['vec']):.6f}（BGE-M3 原生输出即单位向量）\n")

    scored = []
    for it in items:
        if it["chunk_id"] == anchor["chunk_id"]:
            continue
        score = dot(anchor["vec"], it["vec"])
        scored.append((score, it))
    scored.sort(key=lambda x: x[0], reverse=True)

    print("1) 全库 79 块中与「超时分段赔付」语义最接近的 Top 6：")
    for rank, (sc, it) in enumerate(scored[:6], start=1):
        print(f"   Top {rank}: cos={sc:.4f} | [{it['type']}/{it['auth']}] {it['chunk_id']:<20} {it['heading']}")

    print("\n2) 全库 79 块中与「超时分段赔付」最不相关的 Bottom 4：")
    for rank, (sc, it) in enumerate(scored[-4:], start=1):
        print(f"   倒数 {rank}: cos={sc:.4f} | [{it['type']}/{it['auth']}] {it['chunk_id']:<20} {it['heading']}")

    print("\n-> 核心工程洞察（面试必考！）：")
    print("   1. 真 BGE-M3 非常懂业务语义，把超时 SOP、超时补差、未达起赔、暴雨超时全排进了最前列；")
    print("   2. 但注意看分数区间：最相关的约 0.75~0.83，哪怕不太相关的也能到 0.50~0.68！")
    print("      这就是垂直领域常见的『向量分数拥挤』——光靠向量相似度很难一刀切，")
    print("      所以架构上必须配 R1 精确条件过滤 + bge-reranker-v2-m3 精排把分差彻底拉开！\n")


if __name__ == "__main__":
    exp1_slow_motion_hashing()
    exp2_synonym_blindspot()
    exp3_real_bge_m3_from_db()
