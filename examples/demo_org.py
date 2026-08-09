"""端到端演示：知识如何从一个人流到组织。

    python examples/demo_org.py

不需要任何 API key —— 未配置模型时自动走离线 stub，链路完全一样。
配上 HERMES_API_KEY / HERMES_MODEL 后，抽卡和应答质量会明显变好，代码一行不改。

演示脚本会依次证明四件事：
  1. 库是空的时候，分身老实说不知道，问题被转给真人（而不是硬编一个答案）
  2. 真人回答完，知识自动落盘成候选卡，责任人一键确认
  3. **另一个人**再问类似问题时，分身直接答了 —— 知识流动完成
  4. 专家画像和路由表没人手工维护，全是从行为里长出来的
"""

from __future__ import annotations

import os
import tempfile

os.environ.setdefault("HERMES_OFFLINE", "1")

from hermes_org import CardScope, CardStatus, Person, build_app  # noqa: E402
from hermes_org.config import Settings  # noqa: E402

TEAM = [
    ("陈曦", "光学算法", "AA 标定组", ["光学标定", "AA", "MTF"],
     "回答偏工程实操，习惯先给结论再给条件。"),
    ("林越", "结构设计", "结构组", ["镜筒结构", "公差", "治具"], ""),
    ("赵敏", "供应链", "采购", ["供应商", "交期", "物料成本"], ""),
    ("周航", "嵌入式", "固件组", ["ISP 调参", "驱动", "I2C"], ""),
    ("吴桐", "测试", "质量组", ["产线测试", "良率", "SPC"], ""),
    ("郑楠", "数据平台", "平台组", ["数据管道", "看板", "埋点"], ""),
    ("孙磊", "项目管理", "PMO", ["排期", "里程碑", "跨部门协调"], ""),
    ("何静", "算法平台", "平台组", ["模型训练", "推理部署", "GPU 资源"], ""),
    ("马骁", "工艺", "制造工程", ["点胶", "固化", "贴合工艺"], ""),
    ("徐斌", "法务合规", "法务", ["合同", "专利", "数据合规"], ""),
]


def hr(title: str) -> None:
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}")


def main() -> None:
    db = os.path.join(tempfile.mkdtemp(prefix="hermes-org-"), "demo.db")
    app = build_app(Settings(db_url=f"sqlite:///{db}", offline=True))

    hr("0. 建组织：10 个人，每人一个分身，知识库全空")
    people = {}
    for name, title, team, domains, style in TEAM:
        p = app.store.add_person(
            Person(
                name=name, title=title, team=team,
                declared_domains=domains, persona_prompt=style,
                im_handle=f"@{name}",
            )
        )
        people[name] = p
    print("  " + " / ".join(f"{n}({t})" for n, t, *_ in TEAM))

    # ------------------------------------------------------------------ #
    hr("1. 周航问一个光学标定问题。库是空的 —— 分身不硬答，转真人")
    q1 = "AA 机 Z 轴 repeatability 要压到多少才算合格？超了会怎样？"
    r = app.workflow.ask(question=q1, asker_id=people["周航"].id, target_id=people["陈曦"].id)
    print(f"  状态: {r['status']}")
    ho = r["handoff"]
    print(f"  转给: {ho['target_name']} ({ho['im_handle']})")
    print(f"  草稿置信度: {ho['draft_confidence']}  （0 = 完全没检索到）")

    hr("2. 陈曦本人在 IM 里回了一句 —— 系统把它落盘")
    a1 = (
        "Z 轴 repeatability 要求 3σ ≤ 0.5μm，我们产线卡的是 0.4μm 留余量。"
        "超过 0.8μm 时 MTF 离焦曲线峰值会漂移，AA 找到的最佳焦面不可复现，"
        "表现是同一颗模组重测两次 MTF 差 5% 以上。先查气浮平台和 Z 轴光栅尺。"
    )
    print(f"  陈曦: {a1[:40]}...")
    r = app.workflow.resume(r["thread_id"], a1)
    print(f"  状态: {r['status']}  |  沉淀结果: {r['harvest']}")

    hr("3. 陈曦的待办里出现一张候选卡，一键确认")
    inbox = app.review.inbox(people["陈曦"].id)
    for item in inbox:
        c = item["card"]
        print(f"  [待确认] 问: {c.question[:40]}...")
        print(f"           答: {c.answer[:50]}...")
        # 顺手把可见范围放到全组织（默认只在本 team 内可见）
        app.review.approve(
            item["task"].id, people["陈曦"].id, domain="光学标定", scope=CardScope.ORG
        )
    print(f"  已确认 {len(inbox)} 张，可见范围=org，进入检索池")

    # ------------------------------------------------------------------ #
    hr("4. 换个人 —— 吴桐问类似的问题。这次没人被打扰")
    q2 = "AA 机 Z 轴 repeatability 合格线是多少？"
    r = app.workflow.ask(question=q2, asker_id=people["吴桐"].id, target_id=people["陈曦"].id)
    print(f"  状态: {r['status']}  |  回答者: {r['answered_by']}  |  置信度: {r['confidence']}")
    print(f"  答: {r['answer'][:120]}...")
    print(f"  引用卡片: {r['cited_card_ids']}")
    print("\n  ↑ 这就是全部要点：陈曦只回答了一次，吴桐直接受益，陈曦没被第二次打扰。")

    # ------------------------------------------------------------------ #
    hr("5. 路由是自动的 —— 郑楠不指定找谁，系统按知识库投票")
    r = app.workflow.ask(
        question="Z 轴 repeatability 超标会有什么现象？", asker_id=people["郑楠"].id
    )
    print(f"  路由理由: {r.get('route_reason')}")
    print(f"  状态: {r['status']} | 回答者: {r.get('answered_by')}")
    if r["status"] == "awaiting_human":
        print(f"  转给: {r['handoff']['target_name']}")

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    hr("6. 标准变了 —— 陈曦给出新结论，系统不会静默覆盖，而是报冲突让人裁决")
    # 注意：这里沿用 q1 的原问法。离线 hash 向量只能做字面判重，
    # 换了说法就抓不到；配上真实 embedding（HERMES_EMBED_MODEL）后改写过的问法同样能命中。
    r = app.workflow.ask(
        question=q1, asker_id=people["马骁"].id,
        target_id=people["陈曦"].id, force_human=True,
    )
    a2 = "换了新平台，现在 3σ ≤ 0.3μm，老的 0.5μm 标准从 M3 起作废。"
    r = app.workflow.resume(r["thread_id"], a2)
    print(f"  沉淀结果: {r['harvest']}")

    task = next(t for t in app.store.open_reviews(people["陈曦"].id) if t.kind == "conflict")
    old_card, new_card = app.store.get_card(task.peer_card_id), app.store.get_card(task.card_id)
    print(f"  [冲突待裁决] 旧: {old_card.answer[:30]}...")
    print(f"               新: {new_card.answer[:30]}...")
    winner = app.review.resolve_conflict(task.id, people["陈曦"].id, new_card.id)
    print(f"  陈曦选了新的。旧卡状态 -> {app.store.get_card(old_card.id).status.value}")
    print("  （旧结论不删除：「我们以前是这么定的、后来改了」本身就是组织记忆）")

    r = app.workflow.ask(question="Z 轴 repeatability 合格线？", asker_id=people["林越"].id,
                         target_id=people["陈曦"].id)
    print(f"\n  林越再问，拿到的是新结论: {r.get('answer', '')[:45]}...")

    hr("7. 专家画像：没人手工填过，全是从「实际回答了什么」反推出来的")
    for stat in app.review.recompute_expertise():
        owner = app.store.get_person(stat.person_id)
        print(
            f"  {owner.name:<6} {stat.domain:<10} score={stat.score:<8} "
            f"已确认卡={stat.approved_cards} 被引用={stat.citations}"
        )

    hr("8. 库存盘点")
    for st in CardStatus:
        n = len(app.store.list_cards(status=st))
        if n:
            print(f"  {st.value:<12} {n}")
    print(f"\n  DB: {db}")


if __name__ == "__main__":
    main()
