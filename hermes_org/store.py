"""持久层。SQLite 起步，换 Postgres 只改 HERMES_DB_URL。"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional, Sequence

from sqlalchemy import Engine
from sqlmodel import Session as DBSession
from sqlmodel import SQLModel, create_engine, select

from .config import Settings, settings
from .models import (
    CardScope,
    CardStatus,
    CardVector,
    ExpertiseStat,
    Feedback,
    KnowledgeCard,
    Person,
    ReviewTask,
    Session,
    Turn,
    utcnow,
)


def make_engine(cfg: Settings | None = None) -> Engine:
    cfg = cfg or settings
    connect_args = {"check_same_thread": False} if cfg.db_url.startswith("sqlite") else {}
    engine = create_engine(cfg.db_url, connect_args=connect_args)
    SQLModel.metadata.create_all(engine)
    return engine


class Store:
    def __init__(self, engine: Engine):
        self.engine = engine

    @contextmanager
    def session(self) -> Iterator[DBSession]:
        with DBSession(self.engine) as s:
            yield s

    # ---------------- people ---------------- #
    def add_person(self, person: Person) -> Person:
        with self.session() as s:
            s.add(person)
            s.commit()
            s.refresh(person)
            return person

    def get_person(self, person_id: str) -> Optional[Person]:
        with self.session() as s:
            return s.get(Person, person_id)

    def person_by_name(self, name: str) -> Optional[Person]:
        with self.session() as s:
            return s.exec(select(Person).where(Person.name == name)).first()

    def list_people(self, active_only: bool = True) -> list[Person]:
        with self.session() as s:
            q = select(Person)
            if active_only:
                q = q.where(Person.active == True)  # noqa: E712
            return list(s.exec(q))

    # ---------------- sessions ---------------- #
    def add_session(self, sess: Session) -> Session:
        with self.session() as s:
            s.add(sess)
            s.commit()
            s.refresh(sess)
            return sess

    def get_session(self, sid: str) -> Optional[Session]:
        with self.session() as s:
            return s.get(Session, sid)

    def mark_harvested(self, sid: str) -> None:
        with self.session() as s:
            obj = s.get(Session, sid)
            if obj:
                obj.harvested = True
                obj.closed_at = obj.closed_at or utcnow()
                s.add(obj)
                s.commit()

    def unharvested_sessions(self, limit: int = 50) -> list[Session]:
        with self.session() as s:
            q = select(Session).where(Session.harvested == False).limit(limit)  # noqa: E712
            return list(s.exec(q))

    # ---------------- turns ---------------- #
    def add_turn(self, turn: Turn) -> Turn:
        with self.session() as s:
            if not turn.seq:
                existing = s.exec(select(Turn).where(Turn.session_id == turn.session_id)).all()
                turn.seq = len(existing) + 1
            s.add(turn)
            s.commit()
            s.refresh(turn)
            return turn

    def turns(self, session_id: str) -> list[Turn]:
        with self.session() as s:
            q = select(Turn).where(Turn.session_id == session_id).order_by(Turn.seq)
            return list(s.exec(q))

    # ---------------- cards ---------------- #
    def add_card(self, card: KnowledgeCard) -> KnowledgeCard:
        with self.session() as s:
            s.add(card)
            s.commit()
            s.refresh(card)
            return card

    def get_card(self, card_id: str) -> Optional[KnowledgeCard]:
        with self.session() as s:
            return s.get(KnowledgeCard, card_id)

    def save_card(self, card: KnowledgeCard) -> KnowledgeCard:
        with self.session() as s:
            card.updated_at = utcnow()
            s.add(card)
            s.commit()
            s.refresh(card)
            return card

    def list_cards(
        self,
        *,
        owner_id: str | None = None,
        status: CardStatus | Sequence[CardStatus] | None = None,
        domain: str | None = None,
    ) -> list[KnowledgeCard]:
        with self.session() as s:
            q = select(KnowledgeCard)
            if owner_id:
                q = q.where(KnowledgeCard.owner_id == owner_id)
            if domain:
                q = q.where(KnowledgeCard.domain == domain)
            if status is not None:
                statuses = [status] if isinstance(status, CardStatus) else list(status)
                q = q.where(KnowledgeCard.status.in_(statuses))  # type: ignore[attr-defined]
            return list(s.exec(q))

    def visible_cards(self, viewer: Person) -> list[KnowledgeCard]:
        """按 scope 过滤 —— 组织级知识库里，"谁能看见什么" 必须是检索层的一等公民。"""
        cards = self.list_cards(status=CardStatus.APPROVED)
        people = {p.id: p for p in self.list_people(active_only=False)}
        out = []
        for c in cards:
            if c.scope == CardScope.ORG or c.owner_id == viewer.id:
                out.append(c)
            elif c.scope == CardScope.TEAM:
                owner = people.get(c.owner_id)
                if owner and owner.team and owner.team == viewer.team:
                    out.append(c)
        return out

    def bump_card_hit(self, card_id: str) -> None:
        with self.session() as s:
            c = s.get(KnowledgeCard, card_id)
            if c:
                c.hit_count += 1
                s.add(c)
                s.commit()

    # ---------------- vectors ---------------- #
    def put_vector(self, card_id: str, vec: list[float], model: str) -> None:
        import numpy as np

        blob = np.asarray(vec, dtype="float32").tobytes()
        with self.session() as s:
            row = s.get(CardVector, card_id) or CardVector(card_id=card_id)
            row.dim, row.vec, row.model = len(vec), blob, model
            s.add(row)
            s.commit()

    def vectors(self, card_ids: Sequence[str]) -> dict[str, list[float]]:
        import numpy as np

        out: dict[str, list[float]] = {}
        with self.session() as s:
            for cid in card_ids:
                row = s.get(CardVector, cid)
                if row and row.vec:
                    out[cid] = np.frombuffer(row.vec, dtype="float32").tolist()
        return out

    # ---------------- review ---------------- #
    def add_review(self, task: ReviewTask) -> ReviewTask:
        with self.session() as s:
            s.add(task)
            s.commit()
            s.refresh(task)
            return task

    def open_reviews(self, reviewer_id: str | None = None) -> list[ReviewTask]:
        with self.session() as s:
            q = select(ReviewTask).where(ReviewTask.status == "open")
            if reviewer_id:
                q = q.where(ReviewTask.reviewer_id == reviewer_id)
            return list(s.exec(q))

    def close_review(self, task_id: str, status: str, note: str = "") -> Optional[ReviewTask]:
        with self.session() as s:
            t = s.get(ReviewTask, task_id)
            if not t:
                return None
            t.status, t.note, t.decided_at = status, note or t.note, utcnow()
            s.add(t)
            s.commit()
            s.refresh(t)
            return t

    # ---------------- feedback / expertise ---------------- #
    def add_feedback(self, fb: Feedback) -> Feedback:
        with self.session() as s:
            s.add(fb)
            s.commit()
            s.refresh(fb)
            return fb

    def upsert_expertise(self, person_id: str, domain: str, **fields) -> ExpertiseStat:
        with self.session() as s:
            q = select(ExpertiseStat).where(
                ExpertiseStat.person_id == person_id, ExpertiseStat.domain == domain
            )
            row = s.exec(q).first() or ExpertiseStat(person_id=person_id, domain=domain)
            for k, v in fields.items():
                setattr(row, k, v)
            row.updated_at = utcnow()
            s.add(row)
            s.commit()
            s.refresh(row)
            return row

    def expertise(self, person_id: str | None = None) -> list[ExpertiseStat]:
        with self.session() as s:
            q = select(ExpertiseStat)
            if person_id:
                q = q.where(ExpertiseStat.person_id == person_id)
            return list(s.exec(q))
