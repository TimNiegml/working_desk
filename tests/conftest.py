from __future__ import annotations

import os
import tempfile

# 必须在导入 hermes_org 之前设好：settings 是模块级单例，
# hermes_org.api 在导入时就会按它建库。
os.environ["HERMES_OFFLINE"] = "1"
os.environ.setdefault(
    "HERMES_DB_URL", f"sqlite:///{tempfile.mkdtemp(prefix='hermes-test-')}/api.db"
)

import pytest  # noqa: E402

from hermes_org import Person, build_app  # noqa: E402
from hermes_org.config import Settings  # noqa: E402


@pytest.fixture
def app(tmp_path):
    return build_app(Settings(db_url=f"sqlite:///{tmp_path/'t.db'}", offline=True))


@pytest.fixture
def team(app):
    def mk(name, team_name, domains=()):
        return app.store.add_person(
            Person(name=name, team=team_name, declared_domains=list(domains), im_handle=f"@{name}")
        )

    return {
        "expert": mk("陈曦", "光学组", ["光学标定"]),
        "peer": mk("吴桐", "光学组", ["测试"]),
        "outsider": mk("赵敏", "供应链", ["采购"]),
    }
