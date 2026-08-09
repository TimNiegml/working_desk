"""LLM 接入层。

统一走 LiteLLM，这样 "Hermes 网关 / vLLM 自建 / Claude / OpenAI" 都是换个环境变量的事，
上层代码一行不用改。没配任何模型时退化成确定性 stub，链路和测试仍然跑得通。
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .config import Settings, settings


class LLM:
    def __init__(self, cfg: Settings | None = None):
        self.cfg = cfg or settings
        self._live = not self.cfg.offline and bool(self.cfg.api_key or self.cfg.api_base)

    # ------------------------------------------------------------------ #
    def chat(self, messages: list[dict[str, str]], **kw: Any) -> str:
        if not self._live:
            return _stub_chat(messages)
        import litellm

        resp = litellm.completion(
            model=self.cfg.model,
            messages=messages,
            temperature=kw.pop("temperature", self.cfg.temperature),
            api_base=self.cfg.api_base,
            api_key=self.cfg.api_key,
            **kw,
        )
        return resp.choices[0].message.content or ""

    def json(self, messages: list[dict[str, str]], fallback: Any) -> Any:
        """要求模型吐 JSON。模型不听话是常态，所以解析失败就回退，绝不让流程炸掉。"""
        try:
            raw = self.chat(messages)
        except Exception:
            return fallback
        parsed = _loads_loose(raw)
        return fallback if parsed is None else parsed

    # ------------------------------------------------------------------ #
    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.cfg.embed_model and self._live:
            import litellm

            resp = litellm.embedding(
                model=self.cfg.embed_model,
                input=texts,
                api_base=self.cfg.api_base,
                api_key=self.cfg.api_key,
            )
            return [d["embedding"] for d in resp.data]
        return [_hash_embed(t, self.cfg.embed_dim) for t in texts]


# ---------------------------------------------------------------------- #
def _loads_loose(raw: str) -> Any:
    """从可能带 ```json 围栏或前后废话的输出里抠出 JSON。"""
    raw = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", raw, re.S)
    if fence:
        raw = fence.group(1).strip()
    for candidate in (raw, _first_balanced(raw, "["), _first_balanced(raw, "{")):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _first_balanced(s: str, opener: str) -> str | None:
    closer = {"[": "]", "{": "}"}[opener]
    start = s.find(opener)
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        if s[i] == opener:
            depth += 1
        elif s[i] == closer:
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def _hash_embed(text: str, dim: int) -> list[float]:
    """无网络时的确定性词袋 embedding。

    不是语义向量，但对中英混排的字符 n-gram 有相当好的字面区分度，
    足以让去重/冲突/检索这套逻辑在离线环境里被真实验证。
    生产环境把 HERMES_EMBED_MODEL 指向 bge-m3 之类即可无缝替换。
    """
    import math

    vec = [0.0] * dim
    norm = re.sub(r"\s+", " ", text.lower())
    grams = [norm[i : i + 3] for i in range(max(len(norm) - 2, 1))]
    grams += re.findall(r"[a-z0-9]+", norm)
    for g in grams:
        h = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "big") % dim
        sign = 1.0 if h[4] & 1 else -1.0
        vec[idx] += sign
    mag = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / mag for v in vec]


def _stub_chat(messages: list[dict[str, str]]) -> str:
    """离线 stub：识别抽卡/改写等内部提示词，返回结构合法的最小结果。"""
    sys_prompt = next((m["content"] for m in messages if m["role"] == "system"), "")
    if "HARVEST_JSON" in sys_prompt:
        return "[]"
    if "ROUTE_JSON" in sys_prompt:
        return '{"domain": "", "reason": "offline-stub"}'
    user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    return f"[offline] 未配置模型，原样回显问题要点：{user[:200]}"
