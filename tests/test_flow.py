"""锁住这套系统的行为契约。

这些断言不是"覆盖率"，每一条都对应一个如果坏掉就会让知识库失去信用的性质。
"""

from __future__ import annotations

from datetime import timedelta

from hermes_org.models import CardScope, CardStatus, TurnRole, utcnow

Q = "AA 机 Z 轴 repeatability 合格线是多少？"
A = "3σ ≤ 0.5μm，产线卡 0.4μm 留余量；超 0.8μm 时 MTF 峰值会漂移。"


def _teach(app, expert, asker, question=Q, answer=A, scope=CardScope.ORG):
    """走完整链路教给系统一条知识，返回已确认的卡。"""
    r = app.workflow.ask(question=question, asker_id=asker.id, target_id=expert.id)
    assert r["status"] == "awaiting_human"
    r = app.workflow.resume(r["thread_id"], answer)
    assert r["status"] == "done"

    inbox = app.review.inbox(expert.id)
    assert inbox, "真人回答后必须产生候选卡"
    cards = [
        app.review.approve(i["task"].id, expert.id, domain="光学标定", scope=scope)
        for i in inbox
    ]
    return [c for c in cards if c]


# --------------------------------------------------------------------- #
def test_empty_kb_escalates_instead_of_hallucinating(app, team):
    r = app.workflow.ask(
        question=Q, asker_id=team["peer"].id, target_id=team["expert"].id
    )
    assert r["status"] == "awaiting_human"
    assert r["handoff"]["draft_confidence"] == 0.0
    assert r["handoff"]["im_handle"] == "@陈曦"


def test_human_answer_becomes_traceable_card(app, team):
    cards = _teach(app, team["expert"], team["peer"])
    assert len(cards) == 1
    card = cards[0]
    assert card.status == CardStatus.APPROVED
    assert card.owner_id == team["expert"].id, "责任人是回答者，不是提问者"
    assert card.authored_by == team["expert"].id
    assert card.source_session_id and card.source_turn_ids, "必须可溯源到原始会话"
    assert team["peer"].id in card.contributors


def test_knowledge_flows_to_the_next_person(app, team):
    """本系统存在的全部理由：第二个人问同样的事，不再打扰真人。"""
    _teach(app, team["expert"], team["peer"])

    r = app.workflow.ask(
        question="Z 轴 repeatability 的合格线是多少？",
        asker_id=team["outsider"].id,
        target_id=team["expert"].id,
    )
    assert r["status"] == "done"
    assert r["answered_by"] == "persona"
    assert r["escalated"] is False
    assert r["cited_card_ids"]


def test_persona_answers_are_not_harvested(app, team):
    """分身的话是既有卡片拼出来的，再抽回库里就成了自我强化的回音室。"""
    _teach(app, team["expert"], team["peer"])
    before = len(app.store.list_cards())

    r = app.workflow.ask(question=Q, asker_id=team["outsider"].id, target_id=team["expert"].id)
    assert r["answered_by"] == "persona"
    assert len(app.store.list_cards()) == before, "分身回答不得产生新卡"


def test_duplicate_question_reinforces_not_duplicates(app, team):
    cards = _teach(app, team["expert"], team["peer"])
    card_id, conf_before = cards[0].id, cards[0].confidence
    n_before = len(app.store.list_cards())

    # 同一个问题再被真人回答一次（比如有人直接私聊了本人）
    r = app.workflow.ask(question=Q, asker_id=team["outsider"].id,
                         target_id=team["expert"].id, force_human=True)
    app.workflow.resume(r["thread_id"], A)

    assert len(app.store.list_cards()) == n_before, "重复知识应合并而非新建"
    assert app.store.get_card(card_id).confidence >= conf_before, "反复被问=更可信"


def test_contradicting_answer_raises_conflict_for_both_owners(app, team):
    _teach(app, team["expert"], team["peer"])

    r = app.workflow.ask(question=Q, asker_id=team["outsider"].id,
                         target_id=team["expert"].id, force_human=True)
    app.workflow.resume(r["thread_id"], "改了，现在 3σ ≤ 0.3μm，新平台上收紧了。")

    conflicts = [t for t in app.store.open_reviews() if t.kind == "conflict"]
    assert conflicts, "语义相同但结论不同必须报冲突，不能悄悄并存"


def test_conflict_resolution_supersedes_loser(app, team):
    old = _teach(app, team["expert"], team["peer"])[0]
    r = app.workflow.ask(question=Q, asker_id=team["outsider"].id,
                         target_id=team["expert"].id, force_human=True)
    app.workflow.resume(r["thread_id"], "改了，现在 3σ ≤ 0.3μm。")

    task = next(t for t in app.store.open_reviews(team["expert"].id) if t.kind == "conflict")
    new_id = task.card_id if task.card_id != old.id else task.peer_card_id
    winner = app.review.resolve_conflict(task.id, team["expert"].id, new_id)

    assert winner.status == CardStatus.APPROVED
    assert winner.supersedes == old.id
    assert app.store.get_card(old.id).status == CardStatus.SUPERSEDED, "旧结论保留为组织记忆"
    assert not [t for t in app.store.open_reviews() if t.kind == "conflict"]


def test_conflict_winner_inherits_reach_of_loser(app, team):
    """裁决不能制造黑洞：旧答案下架了，新答案却因 scope 更窄而没人看得见。"""
    old = _teach(app, team["expert"], team["peer"], scope=CardScope.ORG)[0]
    r = app.workflow.ask(question=Q, asker_id=team["outsider"].id,
                         target_id=team["expert"].id, force_human=True)
    app.workflow.resume(r["thread_id"], "改了，现在 3σ ≤ 0.3μm。")

    task = next(t for t in app.store.open_reviews(team["expert"].id) if t.kind == "conflict")
    new_id = task.card_id if task.card_id != old.id else task.peer_card_id
    winner = app.review.resolve_conflict(task.id, team["expert"].id, new_id)

    assert winner.scope == CardScope.ORG, "新卡默认 team，必须继承旧卡的 org 可见范围"
    assert winner.domain == "光学标定"
    # 原本能看到旧结论的人，现在要能看到新结论
    assert any(c.id == winner.id for c in app.store.visible_cards(team["outsider"]))


def test_team_scope_hides_card_from_other_team(app, team):
    _teach(app, team["expert"], team["peer"], scope=CardScope.TEAM)

    assert app.store.visible_cards(team["peer"]), "同 team 可见"
    assert not app.store.visible_cards(team["outsider"]), "跨 team 不可见"

    r = app.workflow.ask(question=Q, asker_id=team["outsider"].id, target_id=team["expert"].id)
    assert r["status"] == "awaiting_human", "看不见的卡不能被分身用来回答"


def test_routing_follows_the_knowledge_base(app, team):
    _teach(app, team["expert"], team["peer"])
    decision = app.router.route(Q, team["outsider"])
    assert decision.person.id == team["expert"].id
    assert "投票" in decision.reason


def test_expertise_is_derived_not_declared(app, team):
    _teach(app, team["expert"], team["peer"])
    stats = app.review.recompute_expertise()
    mine = [s for s in stats if s.person_id == team["expert"].id]
    assert mine and mine[0].domain == "光学标定" and mine[0].score > 0
    # 声明了"采购"但从没答过任何问题的人，画像里不该凭空出现
    assert not [s for s in stats if s.person_id == team["outsider"].id]


def test_stale_sweep_demotes_and_queues_refresh(app, team):
    card = _teach(app, team["expert"], team["peer"])[0]
    card.reviewed_at = utcnow() - timedelta(days=card.ttl_days + 1)
    app.store.save_card(card)

    flagged = app.review.sweep_stale()
    assert len(flagged) == 1
    refreshed = app.store.get_card(card.id)
    assert refreshed.status == CardStatus.STALE
    assert refreshed.confidence < 0.8, "过期知识必须降权"


def test_rejected_card_never_enters_retrieval(app, team):
    r = app.workflow.ask(question=Q, asker_id=team["peer"].id, target_id=team["expert"].id)
    app.workflow.resume(r["thread_id"], "随口一说，别当真。")
    task = app.review.inbox(team["expert"].id)[0]["task"]
    app.review.reject(task.id, team["expert"].id, note="不准确")

    assert not app.store.visible_cards(team["peer"])
    r = app.workflow.ask(question=Q, asker_id=team["peer"].id, target_id=team["expert"].id)
    assert r["status"] == "awaiting_human"


def test_resume_without_pending_handoff_raises(app, team):
    """没有挂起点却 resume，LangGraph 会当成全新 invoke 从头跑，
    静默开出一个空会话。必须报错而不是"看起来成功了"。"""
    import pytest

    from hermes_org.workflow import PendingHandoffNotFound

    r = app.workflow.ask(question=Q, asker_id=team["peer"].id, target_id=team["expert"].id)
    app.workflow.resume(r["thread_id"], A)

    with pytest.raises(PendingHandoffNotFound):
        app.workflow.resume(r["thread_id"], "再答一次")
    with pytest.raises(PendingHandoffNotFound):
        app.workflow.resume("thread-does-not-exist", "喂？")


def test_handoff_survives_a_fresh_process(app, team, tmp_path):
    """挂起点必须落盘：真人十分钟后才回话，这期间进程可能已经重启过。"""
    from hermes_org import build_app
    from hermes_org.config import Settings

    cfg = Settings(db_url=f"sqlite:///{tmp_path/'durable.db'}", offline=True)
    first = build_app(cfg)
    expert = first.store.add_person(type(team["expert"])(name="陈曦", team="光学组"))
    asker = first.store.add_person(type(team["peer"])(name="吴桐", team="光学组"))
    r = first.workflow.ask(question=Q, asker_id=asker.id, target_id=expert.id)
    assert r["status"] == "awaiting_human"

    # 全新装配，模拟进程重启后另一个实例接手
    second = build_app(cfg)
    done = second.workflow.resume(r["thread_id"], A)
    assert done["status"] == "done" and done["answered_by"] == "human"
    assert second.review.inbox(expert.id), "重启后恢复的会话照样要沉淀"


def test_session_transcript_records_who_said_what(app, team):
    r = app.workflow.ask(question=Q, asker_id=team["peer"].id, target_id=team["expert"].id)
    r = app.workflow.resume(r["thread_id"], A)
    turns = app.store.turns(r["session_id"])
    roles = [t.role for t in turns]
    # 分身没兜住的那一轮也照样入库 —— 未命中记录就是知识库的缺口地图
    assert roles == [TurnRole.USER, TurnRole.PERSONA, TurnRole.HUMAN]
    assert turns[1].confidence == 0.0
    assert turns[2].speaker_id == team["expert"].id
    assert turns[2].content == A
