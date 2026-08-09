"""LangGraph 编排：一次提问从路由到沉淀的完整状态机。

    intake ─> route ─> persona ─┬─(够自信)─────────────> harvest ─> END
                                └─(不够/没命中)─> ask_human ─┘
                                                    ↑
                                          interrupt() 挂起，等真人回来

用 LangGraph 而不是自己写循环，图的是 **interrupt + checkpointer**：
真人可能十分钟后才在飞书里回一句，进程期间可以重启、可以扩容，
状态存在 checkpointer 里，恢复时从挂起点原地续跑。这是"人在环里"的正确形态。

核心不变量：**每打扰真人一次，系统必须换回至少一次沉淀尝试。**
harvest 节点在两条路径上都会执行，就是为了守住这条。
"""

from __future__ import annotations

from typing import Any, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .config import Settings, settings
from .harvest import Harvester
from .llm import LLM
from .models import Session, SessionMode, Turn, TurnRole
from .persona import PersonaAgent
from .retrieval import Retriever
from .router import Router
from .store import Store


class PendingHandoffNotFound(RuntimeError):
    """resume 了一个并不存在挂起点的 thread。"""


def default_checkpointer(cfg: Settings):
    """默认落盘，不落内存。

    挂起点必须能跨进程活下来 —— 真人十分钟后才回话，这期间进程可能重启，
    请求也可能落到另一个实例。用 InMemorySaver 的话，CLI 的 resume 会
    因为拿不到状态而**静默重开一轮新会话**，看起来还"成功"了，
    这是最难查的一类 bug。
    """
    if cfg.db_url.startswith("sqlite"):
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        path = cfg.db_url.split("///", 1)[-1]
        target = ":memory:" if path in ("", ":memory:") else f"{path}.checkpoints"
        conn = sqlite3.connect(target, check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver

    try:  # Postgres 部署
        from langgraph.checkpoint.postgres import PostgresSaver

        saver = PostgresSaver.from_conn_string(cfg.db_url).__enter__()
        saver.setup()
        return saver
    except Exception:
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()


class AskState(TypedDict, total=False):
    question: str
    asker_id: str
    target_id: Optional[str]      # 指定找谁；不指定就自动路由
    force_human: bool             # 直接找真人，跳过分身
    session_id: str

    route_reason: str
    answer: str
    confidence: float
    cited_card_ids: list[str]
    answered_by: Literal["persona", "human", "none"]
    escalated: bool
    human_answer: Optional[str]
    harvest_summary: str
    trace: list[str]


class OrgWorkflow:
    def __init__(
        self,
        store: Store,
        llm: LLM | None = None,
        retriever: Retriever | None = None,
        cfg: Settings | None = None,
        checkpointer: Any | None = None,
    ):
        self.store = store
        self.cfg = cfg or settings
        self.llm = llm or LLM()
        self.retriever = retriever or Retriever(store, self.llm)
        self.router = Router(store, self.retriever, self.llm, self.cfg)
        self.persona = PersonaAgent(store, self.retriever, self.llm, self.cfg)
        self.harvester = Harvester(store, self.retriever, self.llm, self.cfg)
        self.graph = self._build(checkpointer or default_checkpointer(self.cfg))

    # ------------------------------------------------------------------ #
    def _build(self, checkpointer):
        g = StateGraph(AskState)
        g.add_node("intake", self._intake)
        g.add_node("route", self._route)
        g.add_node("persona", self._persona)
        g.add_node("ask_human", self._ask_human)
        g.add_node("harvest", self._harvest)

        g.add_edge(START, "intake")
        g.add_edge("intake", "route")
        g.add_conditional_edges(
            "route", self._after_route, {"persona": "persona", "ask_human": "ask_human"}
        )
        g.add_conditional_edges(
            "persona", self._after_persona, {"ask_human": "ask_human", "harvest": "harvest"}
        )
        g.add_edge("ask_human", "harvest")
        g.add_edge("harvest", END)
        return g.compile(checkpointer=checkpointer)

    # ---------------------------- nodes ------------------------------- #
    def _intake(self, state: AskState) -> AskState:
        sess = self.store.add_session(
            Session(
                requester_id=state["asker_id"],
                target_person_id=state.get("target_id"),
                topic=state["question"][:80],
                mode=SessionMode.HUMAN if state.get("force_human") else SessionMode.VIRTUAL,
            )
        )
        self.store.add_turn(
            Turn(
                session_id=sess.id,
                role=TurnRole.USER,
                speaker_id=state["asker_id"],
                content=state["question"],
            )
        )
        return {"session_id": sess.id, "trace": ["intake"], "escalated": False}

    def _route(self, state: AskState) -> AskState:
        if state.get("target_id"):
            return {"route_reason": "调用方指定", "trace": state["trace"] + ["route:explicit"]}

        asker = self.store.get_person(state["asker_id"])
        if asker is None:
            return {"route_reason": "未知提问者", "trace": state["trace"] + ["route:fail"]}

        decision = self.router.route(state["question"], asker)
        if decision.person is None:
            return {"route_reason": decision.reason, "trace": state["trace"] + ["route:none"]}

        with self.store.session() as s:
            sess = s.get(Session, state["session_id"])
            if sess:
                sess.target_person_id = decision.person.id
                s.add(sess)
                s.commit()

        return {
            "target_id": decision.person.id,
            "route_reason": f"{decision.reason} -> {decision.person.name} ({decision.score})",
            "trace": state["trace"] + ["route:auto"],
        }

    def _after_route(self, state: AskState) -> str:
        if state.get("force_human") or not state.get("target_id"):
            return "ask_human"
        return "persona"

    def _persona(self, state: AskState) -> AskState:
        target = self.store.get_person(state["target_id"])  # type: ignore[arg-type]
        asker = self.store.get_person(state["asker_id"])
        if target is None or asker is None:
            return {"answered_by": "none", "confidence": 0.0, "trace": state["trace"] + ["persona:skip"]}

        ans = self.persona.answer(target, asker, state["question"])
        text = f"{ans.text}\n\n> {ans.watermark}" if ans.watermark else ans.text

        self.store.add_turn(
            Turn(
                session_id=state["session_id"],
                role=TurnRole.PERSONA,
                speaker_id=target.id,
                content=text,
                cited_card_ids=[c.id for c in ans.cited],
                confidence=ans.confidence,
            )
        )
        return {
            "answer": text,
            "confidence": ans.confidence,
            "cited_card_ids": [c.id for c in ans.cited],
            "answered_by": "persona",
            "trace": state["trace"] + [f"persona:{ans.confidence}"],
        }

    def _after_persona(self, state: AskState) -> str:
        return "ask_human" if state.get("confidence", 0.0) < self.cfg.escalate_below else "harvest"

    def _ask_human(self, state: AskState) -> AskState:
        """挂起，把问题连同分身的半成品答案一起推给真人。

        推过去的不是一句干问题，而是"分身答到这儿了、卡在这儿"——
        真人补最后一段的成本，远低于从零回答。这是让真人愿意配合的关键。
        """
        target = self.store.get_person(state["target_id"]) if state.get("target_id") else None
        payload = {
            "type": "human_handoff",
            "session_id": state["session_id"],
            "question": state["question"],
            "asker_id": state["asker_id"],
            "target_id": state.get("target_id"),
            "target_name": target.name if target else None,
            "im_handle": target.im_handle if target else None,
            "draft_answer": state.get("answer"),
            "draft_confidence": state.get("confidence", 0.0),
            "reason": state.get("route_reason", ""),
        }
        reply = interrupt(payload)  # ← 图在这里停住，等 Command(resume=...) 唤醒
        text = reply if isinstance(reply, str) else str((reply or {}).get("answer", ""))

        with self.store.session() as s:
            sess = s.get(Session, state["session_id"])
            if sess:
                sess.mode = SessionMode.HUMAN if not state.get("answer") else SessionMode.MIXED
                s.add(sess)
                s.commit()

        self.store.add_turn(
            Turn(
                session_id=state["session_id"],
                role=TurnRole.HUMAN,
                speaker_id=state.get("target_id"),
                content=text,
            )
        )
        return {
            "answer": text,
            "human_answer": text,
            "answered_by": "human",
            "confidence": 1.0,
            "escalated": True,
            "trace": state["trace"] + ["human"],
        }

    def _harvest(self, state: AskState) -> AskState:
        result = self.harvester.harvest_session(state["session_id"])
        return {"harvest_summary": result.summary, "trace": state["trace"] + ["harvest"]}

    # ---------------------------- driving ------------------------------ #
    def ask(self, *, question: str, asker_id: str, target_id: str | None = None,
            force_human: bool = False, thread_id: str | None = None) -> dict:
        """跑到出结果或挂起。挂起时返回 {'status': 'awaiting_human', 'handoff': {...}}。"""
        import uuid

        thread_id = thread_id or uuid.uuid4().hex[:12]
        cfg = {"configurable": {"thread_id": thread_id}}
        out = self.graph.invoke(
            {
                "question": question,
                "asker_id": asker_id,
                "target_id": target_id,
                "force_human": force_human,
            },
            config=cfg,
        )
        return self._shape(out, thread_id, cfg)

    def resume(self, thread_id: str, human_answer: str) -> dict:
        from langgraph.types import Command

        cfg = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(cfg)
        if not snapshot.created_at or not snapshot.next:
            # 没有挂起点却 resume，LangGraph 会把它当成一次全新的 invoke 从头跑，
            # 结果是静默开出一个空会话而不是报错。必须在这里拦掉。
            raise PendingHandoffNotFound(
                f"thread {thread_id} 没有待回答的挂起点（可能已经回答过，或 thread_id 写错了）"
            )
        out = self.graph.invoke(Command(resume=human_answer), config=cfg)
        return self._shape(out, thread_id, cfg)

    def _shape(self, out: dict, thread_id: str, cfg: dict) -> dict:
        pending = out.get("__interrupt__")
        if pending:
            payload = pending[0].value if hasattr(pending[0], "value") else pending[0]
            return {"status": "awaiting_human", "thread_id": thread_id, "handoff": payload}
        state = self.graph.get_state(cfg).values
        return {
            "status": "done",
            "thread_id": thread_id,
            "session_id": state.get("session_id"),
            "answer": state.get("answer", ""),
            "answered_by": state.get("answered_by"),
            "confidence": state.get("confidence"),
            "escalated": state.get("escalated", False),
            "route_reason": state.get("route_reason", ""),
            "cited_card_ids": state.get("cited_card_ids", []),
            "harvest": state.get("harvest_summary", ""),
            "trace": state.get("trace", []),
        }
