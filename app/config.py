"""
全局配置模块：统一从 coding/.env 读取所有开关、模型网关参数、数据目录与时延预算。

核心设计：
1. 任何模型地址、模型名、API Key 都不写死在代码里，换供应商或迁公司内网网关只改 .env。
2. 未配置 LLM_API_KEY 时自动判定为 mock_llm_mode=True，支持本地无 Key 联调全链路。
"""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# coding/ 项目根目录的绝对路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 1. 知识库存储引擎开关（默认 sqlite 零安装；后续切 pgvector 无需改业务代码）
    kb_storage_backend: Literal["sqlite", "pgvector"] = "sqlite"
    sqlite_db_path: str = "data/drone_kb.db"
    pg_dsn: str = "postgresql://postgres:postgres@127.0.0.1:5432/drone_agent"

    # 2. 知识库与评测集目录（相对路径会自动基于 coding/ 目录解析）
    kb_dir: str = "../知识库"
    eval_dir: str = "../测评集"

    # 3. 主裁定 LLM 配置（对齐 PM 第六章：主模型 Qwen2.5-32B，温度 0.1，总时延 <= 4.5s）
    llm_base_url: str = "https://api.siliconflow.cn/v1"
    llm_api_key: str = ""
    llm_model: str = "Qwen/Qwen2.5-32B-Instruct"
    llm_temperature: float = 0.1
    llm_timeout_seconds: float = 4.5

    # 4. 容灾备选 LLM（仅主模型连接失败 / 5xx 切换，生成超时不切）
    backup_llm_base_url: str = "https://api.siliconflow.cn/v1"
    backup_llm_api_key: str = ""
    backup_llm_model: str = "deepseek-ai/DeepSeek-V3"

    # 5. Embedding 向量模型（BGE-M3，1024 维）
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-m3"

    # 6. Rerank 重排模型（bge-reranker-v2-m3，20 进 5，<= 300ms）
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_api_key: str = ""
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_timeout_ms: int = 300
    rerank_min_score: float = 0.35
    rerank_high_conf_score: float = 0.55

    # 7. 全链路时延硬预算（端到端 <= 10 秒）与生产护栏
    fact_single_tool_timeout_seconds: float = 1.5
    fact_total_timeout_seconds: float = 3.0
    retrieval_timeout_seconds: float = 1.2
    end_to_end_timeout_seconds: float = 10.0
    max_inflight_requests: int = 64
    enable_fast_intent: bool = True
    # 生产接口鉴权令牌（留空则本地免鉴权演示；非空时 /api/adjudicate、/api/confirm、/api/metrics 强制校验 X-API-Token）
    api_auth_token: str = ""

    def resolve_path(self, raw_path: str) -> Path:
        """把配置里的相对路径转成基于 coding/ 目录的绝对路径。"""
        p = Path(raw_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def kb_path(self) -> Path:
        return self.resolve_path(self.kb_dir)

    @property
    def eval_path(self) -> Path:
        return self.resolve_path(self.eval_dir)

    @property
    def sqlite_path(self) -> Path:
        return self.resolve_path(self.sqlite_db_path)

    @property
    def is_mock_llm_mode(self) -> bool:
        """未填 API Key 时自动启用本地模拟模式，方便先验证主链路与界面。"""
        return not bool(self.llm_api_key.strip())


settings = Settings()
