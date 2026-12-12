"""
实验 E7：Prompt Prefix Cache（静态前缀缓存）结构优化 + 冷热 TTFT / TPOT 实测脚本。

验证核心工程改造：
1. 静态前缀占比对比（Before vs After）：
   将「动作白名单」从动态用户区后段（第 4 区）前置合并进全静态 System Prompt（Token 0 起），
   对比重构前后的连续公共静态前缀字符数、占比及预期缓存可覆盖率。
2. 真实云端网关流式冷热实测（Cold vs Warm TTFT & TPOT）：
   - 主模型（Qwen/Qwen2.5-32B-Instruct）：按相同静态前缀连续顺序流式调用 8 条跨意图真实工单（第 1 笔为 Cold，第 2–8 笔为 Warm），
     精确采集 TTFT（首字延迟）、Decode 耗时、TPOT（每 Token 生成毫秒数 = decode_ms / (out_tokens - 1)）
     及网关返回的 cached_tokens / prompt_cache_hit_tokens 字段。
   - 容灾备模（deepseek-ai/DeepSeek-V3）：连续 4 笔共享同一静态前缀调用，验证支持 Prefix Cache 路由时的真实缓存命中 Token 数。
3. 内网 vLLM Automatic Prefix Caching (APC) 收益推算：
   基于实测静态前缀占比，测算内网启用 APC 后的 Prefill 降幅与等效输入成本降幅。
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
from app.agent.prompts import (
    ADJUDICATION_SYSTEM_PROMPT,
    PROMPT_VERSION,
    build_adjudication_system_prompt,
    build_adjudication_user_prompt,
)
from app.config import settings
from app.schemas import EvalQueryRecord

OUT_DIR = CODING_ROOT / "benchmarks" / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

E7_PRIMARY_CASES = ["Q001", "Q004", "Q031", "Q036", "Q056", "Q069", "Q081", "Q088"]
E7_BACKUP_CASES = ["Q001", "Q002", "Q003", "Q004"]


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p) - 1))
    return round(s[idx], 1)


def _extract_cached_tokens(usage: dict[str, Any]) -> int:
    if not usage:
        return 0
    if "prompt_cache_hit_tokens" in usage and usage["prompt_cache_hit_tokens"] is not None:
        return int(usage["prompt_cache_hit_tokens"])
    details = usage.get("prompt_tokens_details") or {}
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        return int(details["cached_tokens"])
    return 0


async def stream_measure(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout_sec: float = 35.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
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
    t_first: float | None = None
    chunks_text: list[str] = []
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    raw_usage: dict[str, Any] = {}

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
                raw_usage = usage
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                cached_tokens = _extract_cached_tokens(usage)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks_text.append(piece)

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end

    ttft_ms = round((t_first - t_start) * 1000.0, 1)
    decode_ms = round(max(1.0, (t_end - t_first) * 1000.0), 1)
    total_ms = round((t_end - t_start) * 1000.0, 1)
    if completion_tokens == 0:
        completion_tokens = max(1, len("".join(chunks_text)) // 2)

    tpot_ms = round(decode_ms / max(completion_tokens - 1, 1), 2)
    decode_tps = round(completion_tokens / (decode_ms / 1000.0), 2)
    cache_hit_ratio = round(cached_tokens / prompt_tokens, 4) if prompt_tokens > 0 else 0.0

    return {
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "total_llm_ms": total_ms,
        "tpot_ms": tpot_ms,
        "decode_tps": decode_tps,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_ratio": cache_hit_ratio,
        "raw_usage_keys": sorted(raw_usage.keys()),
    }


async def prepare_prompts(orch: CockpitAgentOrchestrator, q_map: dict[str, EvalQueryRecord], case_ids: list[str]) -> list[dict[str, Any]]:
    static_sys = build_adjudication_system_prompt(orch.action_whitelist)
    prepared: list[dict[str, Any]] = []
    for cid in case_ids:
        q = q_map[cid]
        fast = try_fast_classify_intent(q)
        intent = fast[0] if fast else q.intent
        evidence = await orch.fulfillment.gather_evidence(q, initial_intent=intent, case_id=cid)
        retrieval, _ = await orch.retrieval_pipeline.retrieve(
            evidence=evidence,
            use_remote_models=True,
            rerank_timeout_ms=2500,
            retrieval_timeout_sec=5.0,
        )
        user_after = build_adjudication_user_prompt(
            request=q,
            evidence=evidence,
            retrieval=retrieval,
            action_whitelist=orch.action_whitelist,
            include_action_whitelist=False,
        )
        user_before = build_adjudication_user_prompt(
            request=q,
            evidence=evidence,
            retrieval=retrieval,
            action_whitelist=orch.action_whitelist,
            include_action_whitelist=True,
        )
        prepared.append({
            "case_id": cid,
            "intent": q.intent,
            "sys_before": ADJUDICATION_SYSTEM_PROMPT,
            "user_before": user_before,
            "sys_after": static_sys,
            "user_after": user_after,
        })
    return prepared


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

    print(f"=== 实验 E7：Prompt Prefix Cache 结构对比 + 冷热 TTFT / TPOT 实测 ({PROMPT_VERSION}) ===")
    all_needed = list(dict.fromkeys(E7_PRIMARY_CASES + E7_BACKUP_CASES))
    prep_map = {p["case_id"]: p for p in await prepare_prompts(orch, q_map, all_needed)}

    # 1. 统计重构前后静态前缀字符比（Before vs After）
    before_ratios = []
    after_ratios = []
    for cid in E7_PRIMARY_CASES:
        p = prep_map[cid]
        total_b = len(p["sys_before"]) + len(p["user_before"])
        total_a = len(p["sys_after"]) + len(p["user_after"])
        before_ratios.append(len(p["sys_before"]) / total_b)
        after_ratios.append(len(p["sys_after"]) / total_a)

    sample0 = prep_map[E7_PRIMARY_CASES[0]]
    prefix_struct = {
        "before_static_chars": len(sample0["sys_before"]),
        "after_static_chars": len(sample0["sys_after"]),
        "moved_whitelist_chars": len(sample0["sys_after"]) - len(sample0["sys_before"]),
        "before_static_char_share_mean": round(sum(before_ratios) / len(before_ratios), 4),
        "after_static_char_share_mean": round(sum(after_ratios) / len(after_ratios), 4),
        "static_share_gain_pct_pts": round((sum(after_ratios) - sum(before_ratios)) / len(before_ratios) * 100.0, 2),
    }
    print(
        f"[前缀结构] Before 静态前缀={prefix_struct['before_static_chars']}字 ({prefix_struct['before_static_char_share_mean']*100:.1f}%) "
        f"-> After 静态前缀={prefix_struct['after_static_chars']}字 ({prefix_struct['after_static_char_share_mean']*100:.1f}%), "
        f"连续可缓存前缀提升 +{prefix_struct['static_share_gain_pct_pts']} 个百分点"
    )

    primary_records: list[dict[str, Any]] = []
    backup_records: list[dict[str, Any]] = []

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=10, max_keepalive_connections=5), http2=False) as client:
        # 2. 主模型 Qwen2.5-32B-Instruct 连续 8 笔冷热实测
        print(f"\n[主模型 {settings.llm_model}] 连续 8 笔相同静态前缀流式实测：")
        for idx, cid in enumerate(E7_PRIMARY_CASES, start=1):
            p = prep_map[cid]
            phase = "cold" if idx == 1 else "warm"
            m = await stream_measure(
                client=client,
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                model=settings.llm_model,
                system_prompt=p["sys_after"],
                user_prompt=p["user_after"],
            )
            rec = {"seq": idx, "phase": phase, "case_id": cid, "intent": p["intent"], **m}
            primary_records.append(rec)
            print(
                f"  [{idx:02d}] ({phase:4s}) {cid} | TTFT={m['ttft_ms']:6.1f}ms | TPOT={m['tpot_ms']:5.2f}ms/tok "
                f"| Decode={m['decode_tps']:5.1f} tok/s | In={m['prompt_tokens']} Cached={m['cached_tokens']} Out={m['completion_tokens']}"
            )

        # 3. 备模 DeepSeek-V3 连续 4 笔实测（验证 explicit cached_tokens / prompt_cache_hit_tokens）
        if settings.backup_llm_api_key.strip():
            print(f"\n[备模 {settings.backup_llm_model}] 连续 4 笔相同静态前缀流式实测（验证显式缓存命中字段）：")
            for idx, cid in enumerate(E7_BACKUP_CASES, start=1):
                p = prep_map[cid]
                phase = "cold" if idx == 1 else "warm"
                m = await stream_measure(
                    client=client,
                    base_url=settings.backup_llm_base_url,
                    api_key=settings.backup_llm_api_key,
                    model=settings.backup_llm_model,
                    system_prompt=p["sys_after"],
                    user_prompt=p["user_after"],
                )
                rec = {"seq": idx, "phase": phase, "case_id": cid, "intent": p["intent"], **m}
                backup_records.append(rec)
                print(
                    f"  [{idx:02d}] ({phase:4s}) {cid} | TTFT={m['ttft_ms']:6.1f}ms | TPOT={m['tpot_ms']:5.2f}ms/tok "
                    f"| In={m['prompt_tokens']} Cached={m['cached_tokens']} ({m['cache_hit_ratio']*100:.1f}%) Out={m['completion_tokens']}"
                )

    cold_p = primary_records[0]
    warm_ps = primary_records[1:]
    warm_ttfts = [r["ttft_ms"] for r in warm_ps]
    all_tpots = [r["tpot_ms"] for r in primary_records]
    all_ttfts = [r["ttft_ms"] for r in primary_records]
    mean_prompt_tok = sum(r["prompt_tokens"] for r in primary_records) / len(primary_records)

    # 基于实测静态字符占比推算 Token 占比及内网 vLLM APC 收益
    est_cached_tokens_apc = round(mean_prompt_tok * prefix_struct["after_static_char_share_mean"])
    prefill_reduction_pct = round(prefix_struct["after_static_char_share_mean"] * 100.0, 1)

    summary = {
        "prompt_version": PROMPT_VERSION,
        "prefix_structure": prefix_struct,
        "primary_model": {
            "model_id": settings.llm_model,
            "cold_ttft_ms": cold_p["ttft_ms"],
            "warm_ttft_mean_ms": round(sum(warm_ttfts) / len(warm_ttfts), 1),
            "warm_ttft_p50_ms": pct(warm_ttfts, 0.50),
            "overall_ttft_p50_ms": pct(all_ttfts, 0.50),
            "overall_ttft_p95_ms": pct(all_ttfts, 0.95),
            "tpot_mean_ms_per_tok": round(sum(all_tpots) / len(all_tpots), 2),
            "tpot_p50_ms_per_tok": pct(all_tpots, 0.50),
            "tpot_p95_ms_per_tok": pct(all_tpots, 0.95),
            "prompt_tokens_mean": round(mean_prompt_tok, 1),
            "gateway_reported_cached_tokens_max": max(r["cached_tokens"] for r in primary_records),
            "records": primary_records,
        },
        "backup_model": {
            "model_id": settings.backup_llm_model,
            "cold_ttft_ms": backup_records[0]["ttft_ms"] if backup_records else None,
            "warm_ttft_mean_ms": round(sum(r["ttft_ms"] for r in backup_records[1:]) / max(1, len(backup_records) - 1), 1) if len(backup_records) > 1 else None,
            "warm_tpot_p50_ms_per_tok": pct([r["tpot_ms"] for r in backup_records], 0.50) if backup_records else None,
            "gateway_reported_cached_tokens_max": max((r["cached_tokens"] for r in backup_records), default=0),
            "warm_cache_hit_ratio_max": max((r["cache_hit_ratio"] for r in backup_records[1:]), default=0.0),
            "records": backup_records,
        },
        "intranet_vllm_apc_projection": {
            "estimated_reusable_prefix_tokens": est_cached_tokens_apc,
            "measured_mean_prompt_tokens": round(mean_prompt_tok, 1),
            "projected_prefill_kv_compute_saved_pct": prefill_reduction_pct,
        },
    }

    out_path = OUT_DIR / "e7_prefix_cache.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== E7 结果已写入: {out_path} ===")
    print(
        f"主模型 TTFT: Cold={cold_p['ttft_ms']}ms -> Warm均={summary['primary_model']['warm_ttft_mean_ms']}ms (P50={summary['primary_model']['warm_ttft_p50_ms']}ms) | "
        f"TPOT: P50={summary['primary_model']['tpot_p50_ms_per_tok']}ms/tok | P95={summary['primary_model']['tpot_p95_ms_per_tok']}ms/tok"
    )
    if backup_records:
        print(
            f"备模 DeepSeek-V3: Cold TTFT={summary['backup_model']['cold_ttft_ms']}ms -> Warm均={summary['backup_model']['warm_ttft_mean_ms']}ms | "
            f"网关显式返回最大 cached_tokens={summary['backup_model']['gateway_reported_cached_tokens_max']} ({summary['backup_model']['warm_cache_hit_ratio_max']*100:.1f}%)"
        )


if __name__ == "__main__":
    asyncio.run(main())
