"""HTTP 接入层。

Hermes 现有的会话前端、飞书机器人、或任何 IM，都通过这几个端点接进来：
  POST /ask            提问（可能同步返回答案，也可能返回 awaiting_human）
  POST /resume         真人回答后唤醒挂起的会话
  GET  /inbox/{pid}    责任人的审核待办
  POST /review/...     一键确认 / 否决 / 冲突裁决

    uvicorn hermes_org.api:app --port 8000
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .app import build_app
from .models import CardScope, CardStatus, Feedback, Person
from .workflow import PendingHandoffNotFound

_app = build_app()
app = FastAPI(title="hermes-org", version="0.1.0")


# ------------------------------ schemas ------------------------------- #
class AskIn(BaseModel):
    question: str
    asker_id: str
    target_id: Optional[str] = None
    force_human: bool = False
    thread_id: Optional[str] = None


class ResumeIn(BaseModel):
    thread_id: str
    answer: str


class PersonIn(BaseModel):
    name: str
    team: str = ""
    title: str = ""
    im_handle: str = ""
    declared_domains: list[str] = Field(default_factory=list)
    persona_prompt: str = ""


class ApproveIn(BaseModel):
    reviewer_id: str
    question: Optional[str] = None
    answer: Optional[str] = None
    domain: Optional[str] = None
    scope: Optional[CardScope] = None


class RejectIn(BaseModel):
    reviewer_id: str
    note: str = ""


class ResolveIn(BaseModel):
    reviewer_id: str
    winner_card_id: str
    note: str = ""


class FeedbackIn(BaseModel):
    card_id: str
    actor_id: Optional[str] = None
    session_id: Optional[str] = None
    signal: str = "helpful"


# -------------------------------- ask --------------------------------- #
@app.post("/ask")
def ask(body: AskIn):
    return _app.workflow.ask(
        question=body.question,
        asker_id=body.asker_id,
        target_id=body.target_id,
        force_human=body.force_human,
        thread_id=body.thread_id,
    )


@app.post("/resume")
def resume(body: ResumeIn):
    try:
        return _app.workflow.resume(body.thread_id, body.answer)
    except PendingHandoffNotFound as e:
        raise HTTPException(409, str(e)) from e


# ------------------------------- people ------------------------------- #
@app.post("/people")
def add_person(body: PersonIn):
    return _app.store.add_person(Person(**body.model_dump()))


@app.get("/people")
def list_people():
    return _app.store.list_people()


@app.get("/people/{person_id}/expertise")
def expertise(person_id: str):
    return _app.store.expertise(person_id)


# ------------------------------- review ------------------------------- #
@app.get("/inbox/{person_id}")
def inbox(person_id: str):
    return _app.review.inbox(person_id)


@app.post("/review/{task_id}/approve")
def approve(task_id: str, body: ApproveIn):
    card = _app.review.approve(
        task_id, body.reviewer_id,
        question=body.question, answer=body.answer,
        domain=body.domain, scope=body.scope,
    )
    if card is None:
        raise HTTPException(404, "review task not found or not yours")
    return card


@app.post("/review/{task_id}/reject")
def reject(task_id: str, body: RejectIn):
    if not _app.review.reject(task_id, body.reviewer_id, body.note):
        raise HTTPException(404, "review task not found or not yours")
    return {"ok": True}


@app.post("/review/{task_id}/resolve")
def resolve(task_id: str, body: ResolveIn):
    card = _app.review.resolve_conflict(
        task_id, body.reviewer_id, body.winner_card_id, body.note
    )
    if card is None:
        raise HTTPException(400, "resolve failed: check task_id / winner_card_id")
    return card


# -------------------------------- cards ------------------------------- #
@app.get("/cards")
def cards(owner_id: Optional[str] = None, status: Optional[CardStatus] = None,
          domain: Optional[str] = None):
    return _app.store.list_cards(owner_id=owner_id, status=status, domain=domain)


@app.post("/feedback")
def feedback(body: FeedbackIn):
    fb = _app.store.add_feedback(Feedback(**body.model_dump()))
    card = _app.store.get_card(body.card_id)
    if card:
        # 反馈直接调节卡片置信度，检索排序随之变化 —— 这是最便宜的质量闭环
        if body.signal == "helpful":
            card.helpful_count += 1
            card.confidence = min(1.0, card.confidence + 0.03)
        elif body.signal == "unhelpful":
            card.unhelpful_count += 1
            card.confidence = max(0.0, card.confidence - 0.08)
        _app.store.save_card(card)
    return fb


# ----------------------------- maintenance ---------------------------- #
@app.post("/maintenance/harvest-pending")
def harvest_pending():
    return [r.summary for r in _app.harvester.harvest_pending()]


@app.post("/maintenance/sweep-stale")
def sweep_stale():
    return {"flagged": len(_app.review.sweep_stale())}


@app.post("/maintenance/recompute-expertise")
def recompute_expertise():
    return _app.review.recompute_expertise()


@app.get("/healthz")
def healthz():
    return {"ok": True, "model": _app.cfg.model, "live_llm": _app.llm._live}
