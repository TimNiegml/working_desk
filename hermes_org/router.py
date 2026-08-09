"""路由：这个问题该找谁。

不维护"谁负责什么"的组织表 —— 那张表永远是过期的，而且没人愿意更新。
改成让知识库自己投票：**谁的卡被这个问题检索到得最多、分最高，就找谁。**
知识库随每次问答自动生长，路由也就自动跟着组织的真实分工漂移。

冷启动（库里还没卡）时才退回到自己填的 declared_domains。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .config import Settings, settings
from .llm import LLM
from .models import Person
from .retrieval import Retriever, tokenize
from .store import Store


@dataclass
class RouteDecision:
    person: Person | None
    score: float
    reason: str
    runners_up: list[tuple[Person, float]]


class Router:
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

    def route(self, question: str, asker: Person, exclude_self: bool = True) -> RouteDecision:
        people = {p.id: p for p in self.store.list_people()}
        if exclude_self:
            people.pop(asker.id, None)
        if not people:
            return RouteDecision(None, 0.0, "组织内没有可路由的人", [])

        votes: dict[str, float] = defaultdict(float)

        # 主信号：知识库投票
        visible = [c for c in self.store.visible_cards(asker) if c.owner_id in people]
        for hit in self.retriever.search(question, visible, top_k=12):
            votes[hit.card.owner_id] += hit.score

        reason = "按知识库命中投票"

        # 次信号：既往画像。同领域有沉淀的人，即便这次没命中也该被考虑
        if votes:
            for stat in self.store.expertise():
                if stat.person_id in people and stat.domain and stat.domain in question:
                    votes[stat.person_id] += 0.01 * stat.score

        # 冷启动：库是空的，只能信自己填的标签
        if not votes:
            reason = "知识库尚无沉淀，回退到自填领域标签"
            q = set(tokenize(question))
            for pid, p in people.items():
                overlap = sum(1 for d in p.declared_domains if set(tokenize(d)) & q)
                if overlap:
                    votes[pid] += overlap

        if not votes:
            return RouteDecision(None, 0.0, "没有匹配到任何人，建议广播或指定接口人", [])

        ranked = sorted(votes.items(), key=lambda kv: kv[1], reverse=True)
        best_id, best = ranked[0]
        runners = [(people[pid], round(s, 4)) for pid, s in ranked[1:4]]
        return RouteDecision(people[best_id], round(best, 4), reason, runners)
