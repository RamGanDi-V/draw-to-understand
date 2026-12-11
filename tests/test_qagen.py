"""CPU tests for the deterministic QA generator: run with `python -m pytest tests/test_qagen.py`."""
import re

from d2u.qagen import edits, qa, sheet, shortcuts, synth_plan


def test_render_and_svg_agree():
    p = synth_plan.generate(seed=1)
    r = sheet.render(p, sheet.SheetStyle(density=1))
    svg = r["sheets"][0]["svg"]
    assert len(re.findall(r'<g class="door"', svg)) == len(p.doors)
    assert len(re.findall(r'<g class="window"', svg)) == len(p.windows)
    assert all(d in r["sheets"][0]["boxes"] for d in p.doors)


def test_deterministic():
    a = qa.generate(synth_plan.generate(seed=5), per_template=0)
    b = qa.generate(synth_plan.generate(seed=5), per_template=0)
    assert [(i["id"], i["answer"]) for i in a] == [(i["id"], i["answer"]) for i in b]


def test_egress_and_counterfactual():
    p = synth_plan.generate(seed=3)
    for r in p.rooms:
        assert p.doors_to_exit(r) is not None
    d = next(d for d in p.doors.values() if "100" in d.rooms and "EXT" not in d.rooms)
    room = [x for x in d.rooms if x != "100"][0]
    pc, _ = edits.remove_door(p, d.id)
    assert len(pc.doors_of(room)) == len(p.doors_of(room)) - 1
    rows = edits.flipped(edits.reanswer(qa.generate(p, per_template=0), pc))
    assert any(r["template"] == "count_doors_room" for r in rows)


def test_balance_yesno():
    items = []
    for s in range(8):
        items += qa.generate(synth_plan.generate(seed=s), per_template=0, templates=["rule_door_width"])
    bal = shortcuts.balance(items)
    ans = [i["answer"] for i in bal]
    assert ans.count("yes") == ans.count("no")


def test_parse():
    it = dict(answer_type="tag", answer="D07")
    assert qa.score(it, "The door is D7.") == 1.0
    it = dict(answer_type="rooms", answer="101, 105")
    assert qa.score(it, "105 and 101") == 1.0
