"""HTTP 契约的冒烟测试：走一遍 提问 -> 挂起 -> 真人回答 -> 审核 -> 再问 命中。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hermes_org.api import app as fastapi_app

Q = "点胶固化的 UV 能量窗口是多少？"
A = "1200~1500 mJ/cm²，低于 1000 会欠固化，高于 1800 胶层发脆。"


@pytest.fixture(scope="module")
def client():
    with TestClient(fastapi_app) as c:
        yield c


@pytest.fixture(scope="module")
def actors(client):
    def mk(name, team):
        return client.post("/people", json={"name": name, "team": team, "im_handle": f"@{name}"}).json()

    return mk("马骁", "制造"), mk("吴桐", "制造")


def test_healthz(client):
    body = client.get("/healthz").json()
    assert body["ok"] is True


def test_full_loop_over_http(client, actors):
    expert, asker = actors

    r = client.post("/ask", json={
        "question": Q, "asker_id": asker["id"], "target_id": expert["id"]
    }).json()
    assert r["status"] == "awaiting_human"
    assert r["handoff"]["im_handle"] == "@马骁"

    r = client.post("/resume", json={"thread_id": r["thread_id"], "answer": A}).json()
    assert r["status"] == "done" and r["answered_by"] == "human"

    inbox = client.get(f"/inbox/{expert['id']}").json()
    assert inbox
    task_id = inbox[0]["task"]["id"]

    card = client.post(f"/review/{task_id}/approve", json={
        "reviewer_id": expert["id"], "domain": "点胶工艺", "scope": "org"
    }).json()
    assert card["status"] == "approved"

    r = client.post("/ask", json={
        "question": Q, "asker_id": asker["id"], "target_id": expert["id"]
    }).json()
    assert r["status"] == "done" and r["answered_by"] == "persona"
    assert card["id"] in r["cited_card_ids"]


def test_unhelpful_feedback_lowers_confidence(client, actors):
    expert, asker = actors
    cards = client.get("/cards", params={"owner_id": expert["id"], "status": "approved"}).json()
    assert cards
    before = cards[0]["confidence"]

    client.post("/feedback", json={
        "card_id": cards[0]["id"], "actor_id": asker["id"], "signal": "unhelpful"
    })
    after = client.get("/cards", params={"owner_id": expert["id"]}).json()[0]["confidence"]
    assert after < before


def test_approve_by_wrong_reviewer_is_rejected(client, actors):
    expert, asker = actors
    r = client.post("/ask", json={
        "question": "固化炉温度曲线怎么设？", "asker_id": asker["id"], "target_id": expert["id"]
    }).json()
    client.post("/resume", json={"thread_id": r["thread_id"], "answer": "分三段：80/120/150℃。"})

    task_id = client.get(f"/inbox/{expert['id']}").json()[0]["task"]["id"]
    resp = client.post(f"/review/{task_id}/approve", json={"reviewer_id": asker["id"]})
    assert resp.status_code == 404, "别人的待办不能替他确认"
