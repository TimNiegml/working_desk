"""检索层：BM25 + 向量，RRF 融合。

为什么不是纯向量：组织内部知识里大量是型号、参数名、缩写、人名
（"AA 机 Z 轴 repeatability"、"WLG-3 治具"），这类 token 字面命中远比语义相似可靠。
为什么不是纯 BM25：同一件事十个人有十种问法。两个都要。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

from .llm import LLM
from .models import KnowledgeCard
from .store import Store

_RRF_K = 60


def tokenize(text: str) -> list[str]:
    """中英混排分词。有 jieba 用 jieba，没有就退化成 字 + 英文词。"""
    text = text.lower()
    try:
        import logging

        import jieba

        jieba.setLogLevel(logging.WARNING)
        toks = [t.strip() for t in jieba.cut(text) if t.strip()]
    except Exception:
        toks = re.findall(r"[a-z0-9_.\-]+|[一-鿿]", text)
    return [t for t in toks if not re.fullmatch(r"[\s\W]+", t)]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


@dataclass
class Hit:
    card: KnowledgeCard
    score: float
    vec_score: float = 0.0
    lex_score: float = 0.0     # 查询词有多大比例落在卡片问句里（0~1）
    bm25_rank: int | None = None
    vec_rank: int | None = None

    @property
    def evidence(self) -> float:
        """给上层做置信度用的"检索强度"。

        取 max 而不是加权平均，是为了不被 embedding 后端的分数分布绑架：
        不同模型的 cosine 尺度差很多（bge 相关对常在 0.8+，hash 兜底只有 0.2），
        而字面覆盖率是与后端无关的绝对量。两者任一强就算证据强。
        """
        return max(self.vec_score, self.lex_score)


class Retriever:
    def __init__(self, store: Store, llm: LLM | None = None):
        self.store = store
        self.llm = llm or LLM()

    # ------------------------------------------------------------------ #
    def index_card(self, card: KnowledgeCard) -> None:
        vec = self.llm.embed([card.searchable_text])[0]
        self.store.put_vector(card.id, vec, self.llm.cfg.embed_model or "hash")

    def embed(self, text: str) -> list[float]:
        return self.llm.embed([text])[0]

    # ------------------------------------------------------------------ #
    def search(self, query: str, cards: Sequence[KnowledgeCard], top_k: int = 6) -> list[Hit]:
        if not cards:
            return []

        vec_ranked = self._vector_rank(query, cards)
        bm25_ranked = self._bm25_rank(query, cards)

        fused: dict[str, Hit] = {}
        for rank, (cid, vscore) in enumerate(vec_ranked):
            fused[cid] = Hit(card=_by_id(cards, cid), score=0.0, vec_score=vscore, vec_rank=rank)
        for rank, cid in enumerate(bm25_ranked):
            hit = fused.get(cid) or Hit(card=_by_id(cards, cid), score=0.0)
            hit.bm25_rank = rank
            fused[cid] = hit

        q_tokens = set(tokenize(query))
        for hit in fused.values():
            hit.lex_score = _containment(q_tokens, hit.card.question)
            s = 0.0
            if hit.vec_rank is not None:
                s += 1.0 / (_RRF_K + hit.vec_rank + 1)
            if hit.bm25_rank is not None:
                s += 1.0 / (_RRF_K + hit.bm25_rank + 1)
            # 卡片自身置信度参与排序：被确认过、被引用过的卡应该更容易浮上来
            hit.score = s * (0.5 + hit.card.confidence)

        out = sorted(fused.values(), key=lambda h: h.score, reverse=True)[:top_k]
        return out

    def most_similar(
        self, text: str, cards: Sequence[KnowledgeCard], question: str | None = None
    ) -> tuple[KnowledgeCard | None, float]:
        """最近邻，去重/冲突判定用。

        同样取 语义 / 字面 的较大值：两张卡问法几乎一字不差却因为 embedding
        后端尺度问题判不出重复，是知识库里最常见的脏数据来源。
        """
        if not cards:
            return None, 0.0
        vec_scores = dict(self._vector_rank(text, cards))
        q_tokens = set(tokenize(question or text))
        best: tuple[KnowledgeCard | None, float] = (None, 0.0)
        for c in cards:
            score = max(vec_scores.get(c.id, 0.0), _jaccard(q_tokens, set(tokenize(c.question))))
            if score > best[1]:
                best = (c, score)
        return best

    # ------------------------------------------------------------------ #
    def _vector_rank(self, query: str, cards: Sequence[KnowledgeCard]) -> list[tuple[str, float]]:
        qv = self.embed(query)
        known = self.store.vectors([c.id for c in cards])
        missing = [c for c in cards if c.id not in known]
        if missing:
            vecs = self.llm.embed([c.searchable_text for c in missing])
            for c, v in zip(missing, vecs):
                self.store.put_vector(c.id, v, self.llm.cfg.embed_model or "hash")
                known[c.id] = v
        scored = [(c.id, cosine(qv, known.get(c.id, []))) for c in cards]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [s for s in scored if s[1] > 0.0]

    def _bm25_rank(self, query: str, cards: Sequence[KnowledgeCard]) -> list[str]:
        corpus = [tokenize(c.searchable_text) for c in cards]
        q = tokenize(query)
        if not q:
            return []
        try:
            from rank_bm25 import BM25Okapi

            scores = BM25Okapi(corpus).get_scores(q)
        except Exception:
            scores = _naive_overlap(corpus, q)
        ranked = sorted(zip(cards, scores), key=lambda x: x[1], reverse=True)
        return [c.id for c, s in ranked if s > 0]


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _containment(q_tokens: set[str], text: str) -> float:
    """查询词落在目标文本里的比例。停用词太少不值得单列表，用长度过滤近似。"""
    if not q_tokens:
        return 0.0
    meaningful = {t for t in q_tokens if len(t) > 1 or t.isalnum()}
    if not meaningful:
        meaningful = q_tokens
    doc = set(tokenize(text))
    return len(meaningful & doc) / len(meaningful)


def _naive_overlap(corpus: list[list[str]], q: list[str]) -> list[float]:
    qs = set(q)
    return [len(qs & set(doc)) / (len(qs) or 1) for doc in corpus]


def _by_id(cards: Sequence[KnowledgeCard], cid: str) -> KnowledgeCard:
    for c in cards:
        if c.id == cid:
            return c
    raise KeyError(cid)
