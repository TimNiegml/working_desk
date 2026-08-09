"""沉淀引擎：会话 -> 候选知识卡 -> 去重/冲突 -> 审核队列。

三条硬规则，是这套东西能不能长期用下去的分界线：

1. **只从真人的话里抽卡。** 分身的回答本来就是既有卡片拼出来的，
   再抽回去就成了自我强化的回音室 —— 知识库会把自己的臆想越确认越"可信"。
2. **抽出来的一律是 candidate，必须责任人点头才进检索池。**
   自动落盘 + 无人审核 = 三个月后没人敢信这个库。
3. **每张卡都可回溯到原始那句话。** 不能溯源的知识在组织里没有信用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .config import Settings, settings
from .llm import LLM
from .models import (
    CardScope,
    CardStatus,
    CardType,
    KnowledgeCard,
    Person,
    ReviewTask,
    Session,
    Turn,
    TurnRole,
    utcnow,
)
from .retrieval import Retriever
from .store import Store

EXTRACT_SYSTEM = """你是组织知识沉淀助手。HARVEST_JSON

输入是一段同事之间的问答记录。请抽出其中**值得被下一个人复用**的知识，输出 JSON 数组。

只抽这些：
- 事实/结论/参数（fact）
- 可复现的操作步骤（howto）
- 某个决策以及**为什么**这么定、放弃了什么（decision）
- 踩过的坑、反直觉的注意事项（gotcha）
- 某类问题该找谁、归谁管（contact）
- 某人/某团队的工作习惯与偏好（preference）

绝对不要抽：
- 寒暄、情绪、闲聊
- 临时状态（"我这周出差"、"等下给你"）
- 没有结论的猜测和讨论过程
- 脱离上下文就读不懂的片段

每条输出对象字段：
  question: 规范化的问法，写成**下一个人最可能怎么问**的样子
  answer:   自包含的回答，保留具体数字/型号/前提条件，脱离原对话也能读懂
  card_type: fact|howto|decision|gotcha|contact|preference
  domain:   两到四个字的领域词，如 "光学标定"、"供应链"
  tags:     字符串数组，可为空
  confidence: 0~1，你对这条知识可复用程度的判断

没有任何值得沉淀的内容就返回 []。只输出 JSON，不要解释。"""

CONTRADICT_SYSTEM = """判断两条知识是否**实质冲突**。CONTRADICT_JSON

实质冲突 = 针对同一个问题给出了不能同时成立的结论（数值不同、结论相反、步骤互斥）。
不算冲突：措辞不同、详略不同、一条是另一条的补充、适用条件不同且已写明。

输出 {"contradicts": true 或 false, "why": "一句话"}。只输出 JSON。"""


@dataclass
class HarvestResult:
    created: list[KnowledgeCard]
    merged: list[KnowledgeCard]
    conflicts: list[tuple[KnowledgeCard, KnowledgeCard]]
    reviews: list[ReviewTask]

    @property
    def summary(self) -> str:
        return (
            f"新增候选 {len(self.created)} / 合并强化 {len(self.merged)} / "
            f"冲突待裁决 {len(self.conflicts)}"
        )


class Harvester:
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
    def harvest_session(self, session_id: str, include_persona: bool = False) -> HarvestResult:
        sess = self.store.get_session(session_id)
        if sess is None:
            raise KeyError(session_id)
        turns = self.store.turns(session_id)
        result = self._harvest(sess, turns, include_persona=include_persona)
        self.store.mark_harvested(session_id)
        return result

    def harvest_pending(self, limit: int = 50) -> list[HarvestResult]:
        return [self.harvest_session(s.id) for s in self.store.unharvested_sessions(limit)]

    # ------------------------------------------------------------------ #
    def _harvest(
        self, sess: Session, turns: list[Turn], include_persona: bool
    ) -> HarvestResult:
        # 规则 1：默认只把真人说的话当原料
        allowed = {TurnRole.USER, TurnRole.HUMAN}
        if include_persona:
            allowed.add(TurnRole.PERSONA)
        has_answer = any(t.role in (allowed - {TurnRole.USER}) for t in turns)

        empty = HarvestResult([], [], [], [])
        if not has_answer:
            return empty

        owner_id = self._infer_owner(sess, turns)
        if not owner_id:
            return empty

        drafts = self._extract(turns, allowed)
        if not drafts:
            return empty

        return self._curate(drafts, sess, turns, owner_id)

    def _infer_owner(self, sess: Session, turns: list[Turn]) -> str | None:
        """卡的责任人 = 说出这段知识的人，不是提问的人。"""
        for t in reversed(turns):
            if t.role == TurnRole.HUMAN and t.speaker_id:
                return t.speaker_id
        return sess.target_person_id

    # ------------------------------------------------------------------ #
    def _extract(self, turns: list[Turn], allowed: set[TurnRole]) -> list[dict]:
        transcript = _render(turns, allowed)
        if not transcript.strip():
            return []
        drafts = self.llm.json(
            [
                {"role": "system", "content": EXTRACT_SYSTEM},
                {"role": "user", "content": transcript},
            ],
            fallback=[],
        )
        if not isinstance(drafts, list):
            drafts = []
        drafts = [d for d in drafts if isinstance(d, dict) and d.get("question") and d.get("answer")]
        if not drafts and not self.llm._live:
            drafts = _heuristic_extract(turns, allowed)
        return drafts

    # ------------------------------------------------------------------ #
    def _curate(
        self, drafts: list[dict], sess: Session, turns: list[Turn], owner_id: str
    ) -> HarvestResult:
        created: list[KnowledgeCard] = []
        merged: list[KnowledgeCard] = []
        conflicts: list[tuple[KnowledgeCard, KnowledgeCard]] = []
        reviews: list[ReviewTask] = []

        # 对照全库（含候选），否则同一件事会被十次会话抽出十张一样的卡
        pool = self.store.list_cards(
            status=[CardStatus.APPROVED, CardStatus.CANDIDATE]
        )
        turn_ids = [t.id for t in turns]
        authored_human = any(t.role == TurnRole.HUMAN for t in turns)

        for d in drafts:
            card = self._to_card(d, sess, owner_id, turn_ids, authored_human)
            peer, sim = self.retriever.most_similar(
                card.searchable_text, pool, question=card.question
            )

            verdict = self._compare(card, peer, sim)

            if verdict == "merge":
                merged.append(self._reinforce(peer, card, sess))  # type: ignore[arg-type]
                continue

            if verdict == "conflict":
                assert peer is not None
                card = self.store.add_card(card)
                self.retriever.index_card(card)
                pool.append(card)
                created.append(card)
                conflicts.append((peer, card))
                # 冲突同时推给两位责任人，谁的知识过期了谁最清楚
                for reviewer in {peer.owner_id, card.owner_id}:
                    reviews.append(
                        self.store.add_review(
                            ReviewTask(
                                card_id=card.id,
                                reviewer_id=reviewer,
                                kind="conflict",
                                peer_card_id=peer.id,
                                note=f"与既有卡片语义相似度 {sim:.2f} 但结论不同，请裁决",
                            )
                        )
                    )
                continue

            card = self.store.add_card(card)
            self.retriever.index_card(card)
            pool.append(card)
            created.append(card)
            reviews.append(
                self.store.add_review(
                    ReviewTask(card_id=card.id, reviewer_id=card.owner_id, kind="approve")
                )
            )

        return HarvestResult(created, merged, conflicts, reviews)

    def _compare(
        self, card: KnowledgeCard, peer: KnowledgeCard | None, sim: float
    ) -> str:
        """新卡 vs 最近邻，判 merge / conflict / new。

        顺序至关重要：**先判是否矛盾，再判是否重复**。
        问法一模一样但结论不同，是最强的冲突信号；如果先按相似度合并，
        新结论会被旧结论悄悄吃掉 —— 那是这套系统里最危险的一种数据丢失。
        """
        if peer is None or sim < self.cfg.conflict_threshold:
            return "new"
        if self._contradicts(peer, card):
            return "conflict"
        # 说的是同一件事：够像就合并，不够像就当相关但独立的知识另立一张
        return "merge" if sim >= self.cfg.dedup_threshold else "new"

    def _contradicts(self, peer: KnowledgeCard, card: KnowledgeCard) -> bool:
        if not _differs(peer, card):
            return False
        if not self.llm._live:
            # 离线只能做字面比较。宁可多报一次冲突让人看一眼，
            # 也不能把两个不同的结论静默合并。
            return True
        verdict = self.llm.json(
            [
                {"role": "system", "content": CONTRADICT_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"问题A：{peer.question}\n回答A：{peer.answer}\n\n"
                        f"问题B：{card.question}\n回答B：{card.answer}"
                    ),
                },
            ],
            fallback=None,
        )
        if isinstance(verdict, dict) and isinstance(verdict.get("contradicts"), bool):
            return verdict["contradicts"]
        return True

    def _to_card(
        self, d: dict, sess: Session, owner_id: str, turn_ids: list[str], authored_human: bool
    ) -> KnowledgeCard:
        base = (
            self.cfg.human_card_confidence if authored_human else self.cfg.persona_card_confidence
        )
        hint = d.get("confidence")
        conf = base if not isinstance(hint, (int, float)) else (base + float(hint)) / 2
        return KnowledgeCard(
            owner_id=owner_id,
            domain=str(d.get("domain") or "").strip(),
            question=str(d["question"]).strip(),
            answer=str(d["answer"]).strip(),
            card_type=_enum(CardType, d.get("card_type"), CardType.FACT),
            scope=_enum(CardScope, d.get("scope"), CardScope.TEAM),
            status=CardStatus.CANDIDATE,
            source_session_id=sess.id,
            source_turn_ids=turn_ids,
            authored_by=owner_id,
            contributors=[sess.requester_id, owner_id],
            confidence=max(0.0, min(1.0, conf)),
            tags=[str(t) for t in (d.get("tags") or []) if t],
        )

    def _reinforce(
        self, peer: KnowledgeCard, dup: KnowledgeCard, sess: Session
    ) -> KnowledgeCard:
        """重复不是浪费 —— 同一件事被反复问，本身就是这张卡重要且可信的证据。"""
        peer.confidence = min(1.0, peer.confidence + 0.05)
        peer.hit_count += 1
        for c in dup.contributors:
            if c and c not in peer.contributors:
                peer.contributors = peer.contributors + [c]
        peer.extra = {**peer.extra, "reinforced_by": peer.extra.get("reinforced_by", []) + [sess.id]}
        return self.store.save_card(peer)


# ---------------------------------------------------------------------- #
def _render(turns: Iterable[Turn], allowed: set[TurnRole]) -> str:
    label = {
        TurnRole.USER: "提问者",
        TurnRole.HUMAN: "专家本人",
        TurnRole.PERSONA: "专家分身",
        TurnRole.SYSTEM: "系统",
    }
    return "\n".join(f"[{label[t.role]}] {t.content}" for t in turns if t.role in allowed)


def _differs(a: KnowledgeCard, b: KnowledgeCard) -> bool:
    """答案是否实质不同。字面归一化后不等就算不同 —— 宁可多报冲突让人看一眼。"""
    norm = lambda s: "".join(s.split()).lower()  # noqa: E731
    return norm(a.answer) != norm(b.answer)


def _enum(cls, value, default):
    try:
        return cls(str(value))
    except (ValueError, TypeError):
        return default


def _heuristic_extract(turns: list[Turn], allowed: set[TurnRole]) -> list[dict]:
    """离线兜底：把 "提问 -> 真人回答" 直接配对成卡。

    质量当然不如 LLM 抽取（不会归一化问法、不会拆分多知识点），
    但足以让整条沉淀链路在没有模型的环境里被真实跑通和测试。
    """
    out: list[dict] = []
    pending: str | None = None
    for t in turns:
        if t.role not in allowed:
            continue
        if t.role == TurnRole.USER:
            pending = t.content.strip()
        elif t.role in (TurnRole.HUMAN, TurnRole.PERSONA) and pending:
            answer = t.content.strip()
            if len(answer) >= 8:
                out.append(
                    {
                        "question": pending,
                        "answer": answer,
                        "card_type": "fact",
                        "domain": "",
                        "tags": [],
                    }
                )
            pending = None
    return out
