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


def test_plansvg_roundtrip_and_reward():
    from d2u.qagen import emit, plansvg
    p = synth_plan.generate_cluster(seed=2, n_rooms=6, density=2)
    svg, ids, _ = emit.emit(p, emit.TileStyle(canvas=512, text_px=7, density=2))
    img, boxes, marks = plansvg.render(plansvg.parse(svg))
    assert len(boxes) == len(ids)
    assert plansvg.render_reward(svg, img)[0] == 1.0
    assert plansvg.render_reward("<svg viewBox='0 0 512 512'></svg>", img)[0] < 0.2
    assert plansvg.render_reward("no svg here", img)[0] == 0.0


def test_dataset_small(tmp_path):
    from d2u.qagen import dataset
    recs = dataset.build_split(str(tmp_path), "train", 12, 0, workers=1)
    base = [r for r in recs if "pair_id" not in r]
    assert len(base) == 12 and all(r["qa"] for r in base)
    within = sum(len(r["svg"]) <= dataset.SVG_BUDGET_CHARS["train"] for r in base)
    assert within >= 0.75 * len(base)   # the budget shrinks the floor down to 3 rooms, a few stay above
