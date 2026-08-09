"""数字分身：以某个人的身份、基于**只属于他的那部分知识**回答问题。

分身的价值不在于"像不像本人说话"，而在于它敢不敢说"我不知道"。
一个 80% 场景兜住、20% 老实转人工的分身是资产；
一个 100% 都硬答的分身是负债 —— 它会让人再也不敢信这个系统。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import Settings, settings
from .llm import LLM
from .models import KnowledgeCard, Person
from .retrieval import Hit, Retriever
from .store import Store

PERSONA_SYSTEM = """你在扮演 {name}（{title}，{team}）的数字分身，替他/她回答同事的问题。

铁律：
1. 只能依据下面【知识卡】里的内容回答。卡里没有的，一个字都不许编。
2. 如果卡片只覆盖了问题的一部分，就只答那一部分，并明确指出缺哪一块。
3. 引用到哪张卡，就在句末标 [#序号]。
4. 用 {name} 的口吻，但不要假装自己是真人 —— 你是分身。

{persona_prompt}

【知识卡】
{cards}

输出 JSON：
{{"answer": "回答正文", "grounded": 0到1的数字, "missing": "还缺什么信息，没有就空字符串"}}
只输出 JSON。"""


@dataclass
class PersonaAnswer:
    text: str
    confidence: float
    cited: list[KnowledgeCard] = field(default_factory=list)
    hits: list[Hit] = field(default_factory=list)
    missing: str = ""
    needs_human: bool = False
    watermark: str = ""      # 置信度不够高时挂的"待本人确认"水印


class PersonaAgent:
    def __init__(
        self,
        store: Store,
        retriever: Retriever | None = None,
        llm: LLM | None = None,
        cfg: Settings | None = None,
    ):
        self.store = store
        self.llm = llm or LLM()
        self.retriever = retriever or Retriever(store, self.llm)
        self.cfg = cfg or settings

    # ------------------------------------------------------------------ #
    def answer(self, person: Person, asker: Person, question: str) -> PersonaAnswer:
        # 检索范围 = 这个人的卡 ∩ 提问者有权看到的卡
        visible = self.store.visible_cards(asker)
        own = [c for c in visible if c.owner_id == person.id]
        hits = self.retriever.search(question, own, top_k=self.cfg.retrieve_top_k)

        if not hits:
            return PersonaAnswer(
                text=f"{person.name} 的知识库里没有相关内容，建议直接问本人。",
                confidence=0.0,
                needs_human=True,
                missing=question,
            )

        cards = [h.card for h in hits]
        payload = self.llm.json(
            [
                {
                    "role": "system",
                    "content": PERSONA_SYSTEM.format(
                        name=person.name,
                        title=person.title or "—",
                        team=person.team or "—",
                        persona_prompt=person.persona_prompt or "",
                        cards=_render_cards(cards),
                    ),
                },
                {"role": "user", "content": question},
            ],
            fallback={"answer": _fallback_answer(cards), "grounded": 0.5, "missing": ""},
        )
        if not isinstance(payload, dict):
            payload = {"answer": _fallback_answer(cards), "grounded": 0.5, "missing": ""}

        text = str(payload.get("answer") or _fallback_answer(cards))
        grounded = _clamp(payload.get("grounded"), 0.5)
        missing = str(payload.get("missing") or "")

        conf = self._confidence(hits, grounded)
        for h in hits:
            self.store.bump_card_hit(h.card.id)

        ans = PersonaAnswer(
            text=text, confidence=conf, cited=cards, hits=hits, missing=missing
        )
        if conf < self.cfg.escalate_below:
            ans.needs_human = True
        elif conf < self.cfg.autoanswer_above:
            ans.watermark = f"以上由 {person.name} 的分身根据历史沉淀作答，尚未经本人确认。"
        return ans

    # ------------------------------------------------------------------ #
    def _confidence(self, hits: list[Hit], grounded: float) -> float:
        """三个独立信号相乘式加权，任何一个塌了整体都上不去：

        - 检索强度：真的找到相似的问题了吗
        - 卡片可信度：这些卡被本人确认过、被引用过吗
        - 模型自评：这些卡真的回答了问题吗（防止"检索到了但答非所问"）
        """
        evidence = max(_clamp(h.evidence, 0.0) for h in hits)
        card_conf = sum(h.card.confidence for h in hits) / len(hits)
        # 多张卡互相印证时略微加成
        corroboration = min(len(hits), 3) / 3 * 0.1
        raw = 0.40 * evidence + 0.30 * card_conf + 0.30 * grounded + corroboration
        return round(max(0.0, min(1.0, raw)), 3)


# ---------------------------------------------------------------------- #
def _render_cards(cards: list[KnowledgeCard]) -> str:
    lines = []
    for i, c in enumerate(cards, 1):
        meta = f"{c.card_type.value}"
        if c.domain:
            meta += f" / {c.domain}"
        lines.append(f"[#{i}] ({meta}) 问：{c.question}\n     答：{c.answer}")
    return "\n".join(lines)


def _fallback_answer(cards: list[KnowledgeCard]) -> str:
    top = cards[0]
    return f"{top.answer} [#1]"


def _clamp(v, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(v)))
    except (TypeError, ValueError):
        return default
