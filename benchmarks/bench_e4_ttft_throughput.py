"""
实验 E4-C：真实流式推理 TTFT（首字延迟）与生成吞吐（tokens/s）实测脚本。

目标：
用 10 条跨 8 类一级意图的真实座舱工单，跑完 B-① ~ B-④ 生成真实长度的生产级 Prompt，
以 SSE 流式方式（stream=True）实测主模型 Qwen/Qwen2.5-32B-Instruct 的：
1. TTFT（首字延迟：Prefill + 网关排队耗时）；
2. Decode 耗时与真实生成速率（tokens/s）；
3. 输出 Token 分布与非大模型链路耗时占比；
从而为「公网网关实测 vs 内网专有推理集群（vLLM / TensorRT-LLM）时延推算」提供精确算术依据。
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import httpx

CODING_ROOT = Path(__file__).resolve().parent.parent
if str(CODING_ROOT) not in sys.path:
    sys.path.insert(0, str(CODING_ROOT))

from app.agent.fast_intent import try_fast_classify_intent
from app.agent.orchestrator import CockpitAgentOrchestrator
from app.agent.prompts import ADJUDICATION_SYSTEM_PROMPT, build_adjudication_user_prompt
from app.config import settings
from app.schemas import EvalQueryRecord

OUT_DIR = CODING_ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STRATIFIED_10 = [
    "Q001",  # 超时催送（正常）
    "Q004",  # 超时催送（冲突）
    "Q031",  # 超时催送 -> 事实反推取餐柜异常
    "Q036",  # 取消与退款
    "Q056",  # 未收到餐
    "Q069",  # 餐品洒漏
    "Q081",  # 取餐柜异常
    "Q088",  # 赔付与费用争议（补差）
    "Q094",  # 重复投诉与催办
    "Q098",  # 其他 / 无法归类
]


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p) - 1))
    return round(s[idx], 1)


async def stream_measure_llm(
    client: httpx.AsyncClient,
    system_prompt: str,
    user_prompt: str,
    model: str,
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key.strip()}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": settings.llm_temperature,
        "max_tokens": 900,
        "response_format": {"type": "json_object"},
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    t_start = time.perf_counter()
    t_first_token: float | None = None
    chunks_text: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0

    async with client.stream("POST", url, headers=headers, json=payload, timeout=timeout_sec) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            usage = obj.get("usage")
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    if t_first_token is None:
                        t_first_token = time.perf_counter()
                    chunks_text.append(piece)

    t_end = time.perf_counter()
    if t_first_token is None:
        t_first_token = t_end

    ttft_ms = round((t_first_token - t_start) * 1000.0, 1)
    decode_ms = round(max(1.0, (t_end - t_first_token) * 1000.0), 1)
    total_ms = round((t_end - t_start) * 1000.0, 1)
    full_text = "".join(chunks_text)

    # 若部分网关流式未返回 usage，按字符做保守兜底估算（通常硅基流动会返回精确 usage）
    if completion_tokens == 0:
        completion_tokens = max(1, len(full_text) // 2)

    decode_tps = round(completion_tokens / (decode_ms / 1000.0), 2)
    e2e_tps = round(completion_tokens / (total_ms / 1000.0), 2)

    return {
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "total_llm_ms": total_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "decode_tps": decode_tps,
        "e2e_tps": e2e_tps,
        "output_chars": len(full_text),
    }


async def main() -> None:
    orch = CockpitAgentOrchestrator()
    q_map = {
        q.case_id: q
        for q in (
            EvalQueryRecord.model_validate(json.loads(line))
            for line in (settings.eval_path / "105_cockpit_queries.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }

    records: list[dict[str, Any]] = []
    print(f"=== 实验 E4-C：真实流式推理 TTFT 与生成速率实测（模型={settings.llm_model}，共 {len(STRATIFIED_10)} 题） ===")

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=10, max_keepalive_connections=5)) as client:
        for idx, cid in enumerate(STRATIFIED_10, start=1):
            q = q_map[cid]

            # 1. 跑真实 B-① ~ B-④ 构造生产级 Prompt
            t_non_llm = time.perf_counter()
            fast = try_fast_classify_intent(q)
            intent = fast[0] if fast else q.intent
            evidence = await orch.fulfillment.gather_evidence(q, initial_intent=intent, case_id=cid)
            retrieval, _ = await orch.retrieval_pipeline.retrieve(
                evidence=evidence,
                use_remote_models=True,
                rerank_timeout_ms=2500,
                retrieval_timeout_sec=5.0,
            )
            user_prompt = build_adjudication_user_prompt(
                request=q,
                evidence=evidence,
                retrieval=retrieval,
                action_whitelist=orch.action_whitelist,
            )
            non_llm_ms = round((time.perf_counter() - t_non_llm) * 1000.0, 1)

            # 2. 流式实测主模型 TTFT 与 Decode tokens/s
            m = await stream_measure_llm(
                client=client,
                system_prompt=ADJUDICATION_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                model=settings.llm_model,
            )
            rec = {
                "case_id": cid,
                "intent": q.intent,
                "non_llm_ms": non_llm_ms,
                **m,
            }
            records.append(rec)
            print(
                f"  [{idx:02d}/{len(STRATIFIED_10)}] {cid} ({q.intent}) | "
                f"非LLM={non_llm_ms:5.1f}ms | TTFT={m['ttft_ms']:6.1f}ms | "
                f"Decode={m['decode_ms']:6.1f}ms | In={m['prompt_tokens']} Out={m['completion_tokens']} tok | "
                f"Decode速率={m['decode_tps']:5.1f} tok/s"
            )

    ttfts = [r["ttft_ms"] for r in records]
    decodes = [r["decode_ms"] for r in records]
    totals = [r["total_llm_ms"] for r in records]
    tps_list = [r["decode_tps"] for r in records]
    out_toks = [r["completion_tokens"] for r in records]
    in_toks = [r["prompt_tokens"] for r in records]
    non_llms = [r["non_llm_ms"] for r in records]

    mean_out = round(sum(out_toks) / len(out_toks), 1)
    mean_in = round(sum(in_toks) / len(in_toks), 1)
    mean_ttft = round(sum(ttfts) / len(ttfts), 1)
    mean_decode = round(sum(decodes) / len(decodes), 1)
    mean_tps = round(sum(tps_list) / len(tps_list), 2)
    mean_non_llm = round(sum(non_llms) / len(non_llms), 1)

    # 基于实测平均输出 token 数，给出不同推理引擎速率下的精确算术推算
    extrapolation = {}
    for label, assumed_ttft_ms, assumed_tps in [
        ("intranet_vllm_45tps", 600, 45.0),
        ("intranet_vllm_60tps", 500, 60.0),
        ("intranet_trtllm_80tps", 400, 80.0),
    ]:
        est_decode_ms = round((mean_out / assumed_tps) * 1000.0, 1)
        est_e2e_ms = round(mean_non_llm + assumed_ttft_ms + est_decode_ms, 1)
        extrapolation[label] = {
            "assumed_ttft_ms": assumed_ttft_ms,
            "assumed_decode_tps": assumed_tps,
            "measured_mean_out_tokens": mean_out,
            "measured_mean_non_llm_ms": mean_non_llm,
            "est_decode_ms": est_decode_ms,
            "est_e2e_ms": est_e2e_ms,
        }

    summary = {
        "model": settings.llm_model,
        "sample_count": len(records),
        "non_llm_ms": {"mean": mean_non_llm, "p50": pct(non_llms, 0.50), "p95": pct(non_llms, 0.95)},
        "ttft_ms": {"mean": mean_ttft, "p50": pct(ttfts, 0.50), "p95": pct(ttfts, 0.95)},
        "decode_ms": {"mean": mean_decode, "p50": pct(decodes, 0.50), "p95": pct(decodes, 0.95)},
        "total_llm_ms": {"mean": round(sum(totals) / len(totals), 1), "p50": pct(totals, 0.50), "p95": pct(totals, 0.95)},
        "prompt_tokens_mean": mean_in,
        "completion_tokens_mean": mean_out,
        "decode_tps": {"mean": mean_tps, "p50": pct(tps_list, 0.50), "min": min(tps_list), "max": max(tps_list)},
        "intranet_extrapolation": extrapolation,
        "records": records,
    }

    out_path = OUT_DIR / "e4_ttft_throughput.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== E4-C 汇总 ===")
    print(f"单均非LLM耗时: {mean_non_llm}ms (P50={pct(non_llms, 0.5)}ms)")
    print(f"单均输入/输出 Token: {mean_in} / {mean_out} tok")
    print(f"主模型 TTFT: mean={mean_ttft}ms | P50={pct(ttfts, 0.5)}ms | P95={pct(ttfts, 0.95)}ms")
    print(f"主模型 Decode: mean={mean_decode}ms | P50={pct(decodes, 0.5)}ms | 实测速率 mean={mean_tps} tok/s (P50={pct(tps_list, 0.5)} tok/s)")
    for k, v in extrapolation.items():
        print(f"  推算[{k}]: 非LLM {v['measured_mean_non_llm_ms']}ms + TTFT {v['assumed_ttft_ms']}ms + Decode {v['est_decode_ms']}ms = 端到端 {v['est_e2e_ms']}ms")
    print(f"结果已写入: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
