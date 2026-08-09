"""命令行入口：python -m hermes_org.cli <cmd>"""

from __future__ import annotations

import argparse
import json
import sys

from .app import build_app
from .models import CardStatus, Person
from .workflow import PendingHandoffNotFound


def _p(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser("hermes-org")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add-person")
    a.add_argument("name")
    a.add_argument("--team", default="")
    a.add_argument("--title", default="")
    a.add_argument("--im", default="")
    a.add_argument("--domains", default="", help="逗号分隔")

    sub.add_parser("people")

    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--asker", required=True)
    a.add_argument("--target", default=None)
    a.add_argument("--human", action="store_true", help="跳过分身直接找真人")

    a = sub.add_parser("resume")
    a.add_argument("thread_id")
    a.add_argument("answer")

    a = sub.add_parser("inbox")
    a.add_argument("person_id")

    a = sub.add_parser("approve")
    a.add_argument("task_id")
    a.add_argument("--reviewer", required=True)
    a.add_argument("--domain", default=None)

    a = sub.add_parser("cards")
    a.add_argument("--owner", default=None)
    a.add_argument("--status", default=None, choices=[s.value for s in CardStatus])

    sub.add_parser("expertise")
    sub.add_parser("sweep-stale")
    sub.add_parser("harvest-pending")

    args = ap.parse_args(argv)
    app = build_app()

    if args.cmd == "add-person":
        domains = [d.strip() for d in args.domains.split(",") if d.strip()]
        _p(app.store.add_person(
            Person(name=args.name, team=args.team, title=args.title,
                   im_handle=args.im, declared_domains=domains)
        ).model_dump())

    elif args.cmd == "people":
        _p([p.model_dump() for p in app.store.list_people()])

    elif args.cmd == "ask":
        _p(app.workflow.ask(question=args.question, asker_id=args.asker,
                            target_id=args.target, force_human=args.human))

    elif args.cmd == "resume":
        try:
            _p(app.workflow.resume(args.thread_id, args.answer))
        except PendingHandoffNotFound as e:
            print(e, file=sys.stderr)
            return 1

    elif args.cmd == "inbox":
        _p([
            {"task_id": i["task"].id, "kind": i["task"].kind,
             "question": i["card"].question if i["card"] else None,
             "answer": i["card"].answer if i["card"] else None,
             "peer_answer": i["peer"].answer if i["peer"] else None}
            for i in app.review.inbox(args.person_id)
        ])

    elif args.cmd == "approve":
        card = app.review.approve(args.task_id, args.reviewer, domain=args.domain)
        if card is None:
            print("找不到该待办，或不属于你", file=sys.stderr)
            return 1
        _p(card.model_dump())

    elif args.cmd == "cards":
        status = CardStatus(args.status) if args.status else None
        _p([c.model_dump() for c in app.store.list_cards(owner_id=args.owner, status=status)])

    elif args.cmd == "expertise":
        _p([e.model_dump() for e in app.review.recompute_expertise()])

    elif args.cmd == "sweep-stale":
        _p({"flagged": len(app.review.sweep_stale())})

    elif args.cmd == "harvest-pending":
        _p([r.summary for r in app.harvester.harvest_pending()])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
