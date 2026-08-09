"""审核闭环与专家画像。

审核是这套系统里唯一必须占用真人时间的环节，所以它的设计目标是
**一次点击**：确认 / 否决 / 二选一裁决。超过这个成本，没人会做。
"""

from __future__ import annotations

from collections import defaultdict

from .llm import LLM
from .models import SCOPE_RANK, CardStatus, ExpertiseStat, KnowledgeCard, ReviewTask, utcnow
from .retrieval import Retriever
from .store import Store


class ReviewService:
    def __init__(self, store: Store, retriever: Retriever | None = None):
        self.store = store
        self.retriever = retriever or Retriever(store, LLM())

    # ------------------------------------------------------------------ #
    def inbox(self, reviewer_id: str) -> list[dict]:
        """责任人的待办。附带卡片正文，前端一屏就能决策。"""
        out = []
        for t in self.store.open_reviews(reviewer_id):
            card = self.store.get_card(t.card_id)
            peer = self.store.get_card(t.peer_card_id) if t.peer_card_id else None
            out.append({"task": t, "card": card, "peer": peer})
        return out

    # ------------------------------------------------------------------ #
    def approve(
        self,
        task_id: str,
        reviewer_id: str,
        question: str | None = None,
        answer: str | None = None,
        domain: str | None = None,
        scope=None,
    ) -> KnowledgeCard | None:
        task = self._task(task_id, reviewer_id)
        if task is None:
            return None
        card = self.store.get_card(task.card_id)
        if card is None:
            return None

        # 允许责任人顺手改写 —— 修比从头写便宜得多，这是审核成本能压下来的关键
        if question:
            card.question = question
        if answer:
            card.answer = answer
        if domain:
            card.domain = domain
        if scope is not None:
            card.scope = scope

        card.status = CardStatus.APPROVED
        card.reviewed_by = reviewer_id
        card.reviewed_at = utcnow()
        card.confidence = max(card.confidence, 0.8)  # 真人背书
        card = self.store.save_card(card)
        self.retriever.index_card(card)

        self.store.close_review(task.id, "done", note="approved")
        self.recompute_expertise(card.owner_id)
        return card

    def reject(self, task_id: str, reviewer_id: str, note: str = "") -> bool:
        task = self._task(task_id, reviewer_id)
        if task is None:
            return False
        card = self.store.get_card(task.card_id)
        if card:
            card.status = CardStatus.REJECTED
            card.reviewed_by = reviewer_id
            card.reviewed_at = utcnow()
            self.store.save_card(card)
        self.store.close_review(task.id, "done", note=note or "rejected")
        return True

    def resolve_conflict(
        self, task_id: str, reviewer_id: str, winner_card_id: str, note: str = ""
    ) -> KnowledgeCard | None:
        """两张卡说法打架，选一张。输的那张标 superseded 而不是删除 ——
        "我们以前是这么认为的，后来改了" 本身就是有价值的组织记忆。"""
        task = self._task(task_id, reviewer_id)
        if task is None or not task.peer_card_id:
            return None

        ids = {task.card_id, task.peer_card_id}
        if winner_card_id not in ids:
            return None
        loser_id = (ids - {winner_card_id}).pop()

        winner = self.store.get_card(winner_card_id)
        loser = self.store.get_card(loser_id)
        if winner is None or loser is None:
            return None

        loser.status = CardStatus.SUPERSEDED
        loser.reviewed_by = reviewer_id
        loser.reviewed_at = utcnow()
        self.store.save_card(loser)

        # 取代者必须至少覆盖被取代者的受众和领域。否则一次裁决就会制造黑洞：
        # 旧答案下架了，新答案却因为 scope 更窄而看不见，原本能查到的人什么都查不到。
        if SCOPE_RANK[winner.scope] < SCOPE_RANK[loser.scope]:
            winner.scope = loser.scope
        if not winner.domain:
            winner.domain = loser.domain
        winner.contributors = list(dict.fromkeys(winner.contributors + loser.contributors))

        winner.status = CardStatus.APPROVED
        winner.supersedes = loser.id
        winner.reviewed_by = reviewer_id
        winner.reviewed_at = utcnow()
        winner.confidence = max(winner.confidence, 0.85)
        winner = self.store.save_card(winner)
        self.retriever.index_card(winner)

        # 同一冲突可能给两个人各开了一张单，一并关掉
        for t in self.store.open_reviews():
            if t.kind == "conflict" and {t.card_id, t.peer_card_id} == ids:
                self.store.close_review(t.id, "done", note=note or f"winner={winner_card_id}")

        self.recompute_expertise(winner.owner_id)
        return winner

    # ------------------------------------------------------------------ #
    def sweep_stale(self) -> list[ReviewTask]:
        """知识库腐烂是慢性病，靠 TTL 定期体检。过期卡降权而非直接下架。"""
        tasks: list[ReviewTask] = []
        existing = {t.card_id for t in self.store.open_reviews() if t.kind == "refresh"}
        for card in self.store.list_cards(status=CardStatus.APPROVED):
            if not card.is_expired() or card.id in existing:
                continue
            card.status = CardStatus.STALE
            card.confidence = max(0.2, card.confidence * 0.6)
            self.store.save_card(card)
            tasks.append(
                self.store.add_review(
                    ReviewTask(
                        card_id=card.id,
                        reviewer_id=card.owner_id,
                        kind="refresh",
                        note=f"已超过 {card.ttl_days} 天未复核，请确认是否仍然成立",
                    )
                )
            )
        return tasks

    # ------------------------------------------------------------------ #
    def recompute_expertise(self, person_id: str | None = None) -> list[ExpertiseStat]:
        """画像从行为反推：他真正回答过什么、他的卡被引用了多少次。

        自己填的标签只在冷启动时兜底，一旦有行为数据就不再依赖它。
        """
        cards = self.store.list_cards(status=CardStatus.APPROVED)
        agg: dict[tuple[str, str], dict[str, float]] = defaultdict(
            lambda: {"cards": 0.0, "citations": 0.0, "conf": 0.0}
        )
        for c in cards:
            if person_id and c.owner_id != person_id:
                continue
            domain = c.domain or "未分类"
            a = agg[(c.owner_id, domain)]
            a["cards"] += 1
            a["citations"] += c.hit_count
            a["conf"] += c.confidence

        out = []
        for (pid, domain), a in agg.items():
            n = a["cards"] or 1
            # 卡数取对数：写 100 张卡的人不该比写 10 张的人权重高 10 倍
            import math

            score = math.log1p(a["cards"]) * (a["conf"] / n) + 0.1 * math.log1p(a["citations"])
            out.append(
                self.store.upsert_expertise(
                    pid,
                    domain,
                    score=round(score, 4),
                    approved_cards=int(a["cards"]),
                    citations=int(a["citations"]),
                )
            )
        return out

    # ------------------------------------------------------------------ #
    def _task(self, task_id: str, reviewer_id: str) -> ReviewTask | None:
        for t in self.store.open_reviews(reviewer_id):
            if t.id == task_id:
                return t
        return None
