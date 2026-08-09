"""装配容器。所有入口（CLI / HTTP / MCP）都从这里拿同一套组件。"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings, settings
from .harvest import Harvester
from .llm import LLM
from .persona import PersonaAgent
from .retrieval import Retriever
from .review import ReviewService
from .router import Router
from .store import Store, make_engine
from .workflow import OrgWorkflow


@dataclass
class App:
    cfg: Settings
    store: Store
    llm: LLM
    retriever: Retriever
    router: Router
    persona: PersonaAgent
    harvester: Harvester
    review: ReviewService
    workflow: OrgWorkflow


def build_app(cfg: Settings | None = None, checkpointer=None) -> App:
    cfg = cfg or settings
    store = Store(make_engine(cfg))
    llm = LLM(cfg)
    retriever = Retriever(store, llm)
    return App(
        cfg=cfg,
        store=store,
        llm=llm,
        retriever=retriever,
        router=Router(store, retriever, llm, cfg),
        persona=PersonaAgent(store, retriever, llm, cfg),
        harvester=Harvester(store, retriever, llm, cfg),
        review=ReviewService(store, retriever),
        workflow=OrgWorkflow(store, llm, retriever, cfg, checkpointer),
    )
