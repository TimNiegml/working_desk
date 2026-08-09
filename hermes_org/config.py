from __future__ import annotations

import os
from dataclasses import dataclass, field


def _f(key: str, default: float) -> float:
    try:
        return float(os.environ[key])
    except (KeyError, ValueError):
        return default


def _i(key: str, default: int) -> int:
    try:
        return int(os.environ[key])
    except (KeyError, ValueError):
        return default


@dataclass
class Settings:
    # --- 存储 ---
    db_url: str = field(default_factory=lambda: os.getenv("HERMES_DB_URL", "sqlite:///hermes_org.db"))

    # --- 模型 ---
    # 走 LiteLLM，所以 model 可以是 hermes 网关、vLLM、Claude、OpenAI 任意一种：
    #   HERMES_MODEL=openai/gpt-4o-mini
    #   HERMES_MODEL=anthropic/claude-sonnet-4-5
    #   HERMES_MODEL=openai/qwen2.5-72b  +  HERMES_API_BASE=http://your-hermes-gateway/v1
    model: str = field(default_factory=lambda: os.getenv("HERMES_MODEL", "openai/gpt-4o-mini"))
    api_base: str | None = field(default_factory=lambda: os.getenv("HERMES_API_BASE") or None)
    api_key: str | None = field(default_factory=lambda: os.getenv("HERMES_API_KEY") or None)
    temperature: float = field(default_factory=lambda: _f("HERMES_TEMPERATURE", 0.2))
    # 未配置任何真实模型时自动退化为确定性 stub，方便离线跑通链路和测试
    offline: bool = field(default_factory=lambda: os.getenv("HERMES_OFFLINE", "") == "1")

    embed_model: str = field(default_factory=lambda: os.getenv("HERMES_EMBED_MODEL", ""))
    embed_dim: int = field(default_factory=lambda: _i("HERMES_EMBED_DIM", 512))

    # --- 升级策略：什么时候必须去打扰真人 ---
    # 分身答案置信度低于此值 -> 转真人
    escalate_below: float = field(default_factory=lambda: _f("HERMES_ESCALATE_BELOW", 0.55))
    # 高于此值才敢直接作为最终答案返回、不加 "待确认" 水印
    autoanswer_above: float = field(default_factory=lambda: _f("HERMES_AUTOANSWER_ABOVE", 0.75))
    retrieve_top_k: int = field(default_factory=lambda: _i("HERMES_TOP_K", 6))

    # --- 沉淀策略 ---
    # 候选卡与既有卡相似度 >= dedup_threshold 判为重复（合并而非新建）
    dedup_threshold: float = field(default_factory=lambda: _f("HERMES_DEDUP", 0.92))
    # 相似但答案不同 -> 冲突，推给双方 owner 裁决
    conflict_threshold: float = field(default_factory=lambda: _f("HERMES_CONFLICT", 0.80))
    # 真人亲口回答的卡起始置信度更高
    human_card_confidence: float = field(default_factory=lambda: _f("HERMES_HUMAN_CONF", 0.7))
    persona_card_confidence: float = field(default_factory=lambda: _f("HERMES_PERSONA_CONF", 0.4))


settings = Settings()
