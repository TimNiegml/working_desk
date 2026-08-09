"""hermes-org —— 组织级 Hermes Agent：让人与人之间的问答自动沉淀成组织知识。"""

from .app import App, build_app
from .config import Settings, settings
from .models import (
    CardScope,
    CardStatus,
    CardType,
    KnowledgeCard,
    Person,
    ReviewTask,
    Session,
    SessionMode,
    Turn,
    TurnRole,
)

__version__ = "0.1.0"

__all__ = [
    "App",
    "build_app",
    "Settings",
    "settings",
    "Person",
    "Session",
    "Turn",
    "TurnRole",
    "SessionMode",
    "KnowledgeCard",
    "CardType",
    "CardStatus",
    "CardScope",
    "ReviewTask",
    "__version__",
]
