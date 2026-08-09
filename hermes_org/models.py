"""领域模型。

整个系统只围绕一个核心资产：KnowledgeCard（知识卡）。
会话是易失的、知识卡是持久的 —— "沉淀" 就是把会话变成知识卡的过程。
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlmodel import JSON, Column, Field, SQLModel


def _uid() -> str:
    return uuid.uuid4().hex[:16]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TurnRole(str, enum.Enum):
    USER = "user"          # 提问者
    PERSONA = "persona"    # 数字分身代答
    HUMAN = "human"        # 真人本尊回答
    SYSTEM = "system"


class CardType(str, enum.Enum):
    FACT = "fact"          # 事实/参数/结论
    HOWTO = "howto"        # 操作步骤
    DECISION = "decision"  # 为什么这么定（含权衡）
    GOTCHA = "gotcha"      # 坑 / 反例
    CONTACT = "contact"    # 这类事该找谁
    PREFERENCE = "preference"  # 某人/某团队的习惯与口味


class CardStatus(str, enum.Enum):
    CANDIDATE = "candidate"    # 机器抽取，待责任人确认
    APPROVED = "approved"      # 已确认，可被检索引用
    REJECTED = "rejected"      # 责任人否决
    SUPERSEDED = "superseded"  # 被新卡取代
    STALE = "stale"            # 超过 TTL 未复核


class CardScope(str, enum.Enum):
    PRIVATE = "private"  # 仅 owner 自己可见
    TEAM = "team"        # 同 team 可见
    ORG = "org"          # 全组织可见


class SessionMode(str, enum.Enum):
    VIRTUAL = "virtual"  # 只跟分身聊
    HUMAN = "human"      # 直接找真人
    MIXED = "mixed"      # 分身先答，升级到真人


SCOPE_RANK = {CardScope.PRIVATE: 0, CardScope.TEAM: 1, CardScope.ORG: 2}


class Person(SQLModel, table=True):
    """组织里的一个人。每个人拥有一个数字分身和一片知识领地。"""

    id: str = Field(default_factory=_uid, primary_key=True)
    name: str
    team: str = ""
    title: str = ""
    im_handle: str = ""            # 飞书/Slack id，升级真人时用
    active: bool = True
    # 自己填的标签只作为冷启动先验，真正的画像由 ExpertiseStat 从行为反推
    declared_domains: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    persona_prompt: str = ""       # 说话风格 / 回答偏好
    created_at: datetime = Field(default_factory=utcnow)


class Session(SQLModel, table=True):
    """一次问答会话。会话本身不是资产，它是原料。"""

    id: str = Field(default_factory=_uid, primary_key=True)
    requester_id: str = Field(index=True)
    target_person_id: Optional[str] = Field(default=None, index=True)
    topic: str = ""
    mode: SessionMode = SessionMode.VIRTUAL
    channel: str = "api"
    harvested: bool = False        # 是否已抽过知识卡
    created_at: datetime = Field(default_factory=utcnow)
    closed_at: Optional[datetime] = None


class Turn(SQLModel, table=True):
    id: str = Field(default_factory=_uid, primary_key=True)
    session_id: str = Field(index=True)
    seq: int = 0
    role: TurnRole = TurnRole.USER
    speaker_id: Optional[str] = None
    content: str = ""
    # 分身回答时记录用了哪些卡、置信度多少，反馈闭环靠它
    cited_card_ids: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    confidence: Optional[float] = None
    created_at: datetime = Field(default_factory=utcnow)


class KnowledgeCard(SQLModel, table=True):
    """知识卡 —— 系统里唯一的持久资产。

    刻意做成 "问题 -> 回答" 的成对结构而不是纯文档切片：
    检索时用问题匹配问题，比用问题匹配文档段落准得多，
    而且天然对齐 "下一个人会怎么问" 这个真实场景。
    """

    id: str = Field(default_factory=_uid, primary_key=True)
    owner_id: str = Field(index=True)        # 责任人 = 审核人
    domain: str = Field(default="", index=True)
    question: str = ""                       # 规范化问法
    answer: str = ""
    card_type: CardType = CardType.FACT
    scope: CardScope = CardScope.TEAM
    status: CardStatus = Field(default=CardStatus.CANDIDATE, index=True)

    # 溯源：这张卡是谁在哪次会话里说出来的，必须可回溯到原话
    source_session_id: Optional[str] = None
    source_turn_ids: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    authored_by: Optional[str] = None        # 真人 id；机器改写也要记原作者
    contributors: list[str] = Field(default_factory=list, sa_column=Column(JSON))

    confidence: float = 0.5                  # 综合置信度，随反馈演化
    supersedes: Optional[str] = None
    ttl_days: int = 180                      # 到期强制复核，防止知识库腐烂
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[datetime] = None

    hit_count: int = 0
    helpful_count: int = 0
    unhelpful_count: int = 0

    tags: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    extra: dict[str, Any] = Field(default_factory=dict, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)

    @property
    def searchable_text(self) -> str:
        return f"{self.question}\n{self.answer}"

    def is_expired(self, now: Optional[datetime] = None) -> bool:
        now = now or utcnow()
        base = self.reviewed_at or self.created_at
        if base.tzinfo is None:
            base = base.replace(tzinfo=timezone.utc)
        return (now - base).days > self.ttl_days


class CardVector(SQLModel, table=True):
    card_id: str = Field(primary_key=True)
    dim: int = 0
    vec: bytes = b""
    model: str = ""


class ReviewTask(SQLModel, table=True):
    """责任人的审核队列。自动落盘 + 无人审核 = 知识库污染，所以这一步不能省。"""

    id: str = Field(default_factory=_uid, primary_key=True)
    card_id: str = Field(index=True)
    reviewer_id: str = Field(index=True)
    kind: str = "approve"                # approve | conflict | refresh
    status: str = Field(default="open", index=True)  # open | done | dismissed
    note: str = ""
    peer_card_id: Optional[str] = None   # kind=conflict 时的对方卡
    created_at: datetime = Field(default_factory=utcnow)
    decided_at: Optional[datetime] = None


class Feedback(SQLModel, table=True):
    id: str = Field(default_factory=_uid, primary_key=True)
    card_id: str = Field(index=True)
    session_id: Optional[str] = None
    actor_id: Optional[str] = None
    signal: str = "helpful"              # helpful | unhelpful | cited
    created_at: datetime = Field(default_factory=utcnow)


class ExpertiseStat(SQLModel, table=True):
    """专家画像 —— 由 "实际回答了什么、卡被引用多少" 反推，不是自己填的。"""

    id: str = Field(default_factory=_uid, primary_key=True)
    person_id: str = Field(index=True)
    domain: str = Field(index=True)
    score: float = 0.0
    approved_cards: int = 0
    citations: int = 0
    updated_at: datetime = Field(default_factory=utcnow)
