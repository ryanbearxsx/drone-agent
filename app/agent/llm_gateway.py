"""
统一模型网关层（对齐 PM 第六章《模型选型与调用约束》与飞书 9.4）。

核心设计：
1. 业务代码绝不直连具体厂商 SDK，全部走标准 OpenAI 兼容 /chat/completions 接口；
2. 容灾铁律（PM 6.2）：
   - 仅当主模型（Qwen2.5-32B）发生【连接失败】或【HTTP 5xx 服务端错误】时，才自动切到容灾备选（DeepSeek-V3）；
   - 如果是【生成超时】，绝不切容灾，直接抛 LLMTimeoutError 由编排层降级转人工！
3. 每次调用完整记录 model_id / 耗时 / token 消耗 / 是否切容灾，满足审计复现要求。
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from app.config import settings


class LLMTimeoutError(TimeoutError):
    """主模型生成超时异常（按 PM 规则：超时不切容灾，直接转人工）。"""


class LLMGatewayError(RuntimeError):
    """网关不可用或主备均失败异常。"""


@dataclass
class LLMCallResult:
    content: str
    parsed_json: Optional[dict[str, Any]]
    model_id: str
    used_backup: bool
    elapsed_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


def extract_json_object(text: str) -> Optional[dict[str, Any]]:
    """从大模型返回文本中稳健提取 JSON 对象（自动剥离 ```json 代码块包裹）。"""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.S)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


class LLMGateway:
    """OpenAI 兼容统一模型网关（支持主备容灾切换与超时严格区分）。"""

    async def _post_chat(
        self,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        timeout_sec: float,
        json_mode: bool = True,
    ) -> tuple[str, int, int]:
        url = base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if 500 <= resp.status_code < 600:
                raise httpx.HTTPStatusError(
                    f"服务端 5xx 错误: {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        return (
            content,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
        )

    async def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: int = 900,
        timeout_sec: Optional[float] = None,
    ) -> LLMCallResult:
        """
        调用主模型输出 JSON；严格遵守容灾规则：
        - 连接失败 / HTTP 5xx -> 切容灾备选模型（DeepSeek-V3）；
        - 生成超时 -> 不切容灾，直接抛 LLMTimeoutError。
        """
        t0 = time.perf_counter()
        temp = settings.llm_temperature if temperature is None else temperature
        t_sec = settings.llm_timeout_seconds if timeout_sec is None else timeout_sec
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        primary_key = settings.llm_api_key.strip()
        if not primary_key:
            raise LLMGatewayError("未配置 LLM_API_KEY，请先在 coding/.env 中填入密钥或启用模拟模式")

        try:
            content, pt, ct = await self._post_chat(
                base_url=settings.llm_base_url,
                api_key=primary_key,
                model=settings.llm_model,
                messages=messages,
                temperature=temp,
                max_tokens=max_tokens,
                timeout_sec=t_sec,
                json_mode=True,
            )
            return LLMCallResult(
                content=content,
                parsed_json=extract_json_object(content),
                model_id=settings.llm_model,
                used_backup=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                prompt_tokens=pt,
                completion_tokens=ct,
            )
        except (httpx.TimeoutException, asyncio.TimeoutError) as exc:
            # PM 6.2 铁律：生成超时不切容灾，直接转人工
            raise LLMTimeoutError(f"主模型 {settings.llm_model} 超过 {t_sec}s 超时，按规不切容灾直接转人工") from exc
        except (httpx.ConnectError, httpx.HTTPStatusError) as exc:
            # 仅连接失败或 5xx 服务端故障才切容灾备选
            is_5xx = isinstance(exc, httpx.HTTPStatusError) and 500 <= exc.response.status_code < 600
            if not (isinstance(exc, httpx.ConnectError) or is_5xx):
                raise LLMGatewayError(f"主模型调用失败（非 5xx/连接故障）: {exc}") from exc

            backup_key = settings.backup_llm_api_key.strip()
            if not backup_key:
                raise LLMGatewayError(f"主模型连接/5xx 故障且未配置容灾密钥: {exc}") from exc

            content, pt, ct = await self._post_chat(
                base_url=settings.backup_llm_base_url,
                api_key=backup_key,
                model=settings.backup_llm_model,
                messages=messages,
                temperature=temp,
                max_tokens=max_tokens,
                timeout_sec=t_sec,
                json_mode=True,
            )
            return LLMCallResult(
                content=content,
                parsed_json=extract_json_object(content),
                model_id=settings.backup_llm_model,
                used_backup=True,
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                prompt_tokens=pt,
                completion_tokens=ct,
            )
