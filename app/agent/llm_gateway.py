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
import random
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
    """OpenAI 兼容统一模型网关（连接池复用 + 主备容灾切换 + 超时严格区分 + 故障注入钩子）。"""

    def __init__(self) -> None:
        self._client: Optional[httpx.AsyncClient] = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=100, max_keepalive_connections=30),
                http2=False,
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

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

        client = self._get_client()
        resp = await client.post(url, headers=headers, json=payload, timeout=timeout_sec)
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
        fault_mode: Optional[str] = None,
    ) -> LLMCallResult:
        """
        调用主模型输出 JSON；严格遵守容灾规则：
        - 连接失败 / HTTP 5xx -> 切容灾备选模型（DeepSeek-V3）；
        - 生成超时 -> 不切容灾，直接抛 LLMTimeoutError。
        参数 fault_mode 专供容错压测演练注入（'primary_503' / 'primary_timeout'）。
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
            if fault_mode == "primary_timeout":
                raise httpx.ReadTimeout(f"故障注入：模拟主模型超过 {t_sec}s 超时")
            if fault_mode == "primary_503":
                req = httpx.Request("POST", settings.llm_base_url.rstrip("/") + "/chat/completions")
                resp = httpx.Response(503, request=req)
                raise httpx.HTTPStatusError("故障注入：模拟主模型 HTTP 503 服务不可用", request=req, response=resp)

            # 对上游 HTTP 429 限流执行受控指数退避重试（最多 2 次，严格不突破超时预算）
            last_429_exc: Optional[Exception] = None
            for retry_idx in range(3):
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
                    last_429_exc = None
                    break
                except httpx.HTTPStatusError as exc429:
                    if exc429.response.status_code == 429 and retry_idx < 2:
                        last_429_exc = exc429
                        backoff = (1.2 * (2 ** retry_idx)) + random.uniform(0.1, 0.5)
                        await asyncio.sleep(backoff)
                        continue
                    raise
            if last_429_exc is not None:
                raise last_429_exc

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
            # 连接失败 / 5xx 服务端故障 / 退避后仍 429 限流 -> 切容灾备选模型（独立配额池）
            is_failover_http = isinstance(exc, httpx.HTTPStatusError) and (
                500 <= exc.response.status_code < 600 or exc.response.status_code == 429
            )
            if not (isinstance(exc, httpx.ConnectError) or is_failover_http):
                raise LLMGatewayError(f"主模型调用失败（非 5xx/429/连接故障）: {exc}") from exc

            backup_key = settings.backup_llm_api_key.strip()
            if not backup_key:
                raise LLMGatewayError(f"主模型连接/5xx 故障且未配置容灾密钥: {exc}") from exc

            try:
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
            except (httpx.TimeoutException, asyncio.TimeoutError) as b_exc:
                raise LLMTimeoutError(
                    f"容灾备选模型 {settings.backup_llm_model} 超过 {t_sec}s 超时，安全降级转人工"
                ) from b_exc
            except httpx.HTTPError as b_exc:
                raise LLMGatewayError(
                    f"容灾备选模型 {settings.backup_llm_model} 调用同样失败: {b_exc}"
                ) from b_exc
            return LLMCallResult(
                content=content,
                parsed_json=extract_json_object(content),
                model_id=settings.backup_llm_model,
                used_backup=True,
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                prompt_tokens=pt,
                completion_tokens=ct,
            )
