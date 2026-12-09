"""CPU unit tests: python -m pytest tests/ -q"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d2u.synth import make_sample, FAMILIES
from d2u.rewards import score
from d2u.perturb import CASES
from d2u.schema import parse

# all diagnostics weighted: used to check that every term reacts to its own error
ALL = dict(render=0.35, dimcons=0.2, value=0.2, bind=0.25)


def test_gt_scores_high_for_every_family():
    for f in FAMILIES:
        s = make_sample(1, f)
        assert score(s["svg"], s["image"], s["svg"], s["mm_per_unit"]).total > 0.9, f


def test_every_corruption_is_penalised():
    for seed in range(5):
        s = make_sample(seed)
        gt = score(s["svg"], s["image"], s["svg"], s["mm_per_unit"], ALL).total
        for name, fn in CASES.items():
            if name.startswith("GT"):
                continue
            r = score(fn(s["svg"]), s["image"], s["svg"], s["mm_per_unit"], ALL)
            assert r.total < gt - 0.02, (seed, name, r.total, gt)


def test_empty_svg_gets_zero_render_reward():
    s = make_sample(0)
    r = score('<svg viewBox="0 0 512 512"></svg>', s["image"], s["svg"], s["mm_per_unit"])
    assert r.parts["render"] == 0.0 and r.total == 0.0


def test_hacks_rejected_by_schema():
    s = make_sample(0)["svg"]
    for name in ["HACK embed raster", "HACK style attr"]:
        r = score(CASES[name](s), make_sample(0)["image"])
        assert r.parts["format"] == 0.0


def test_svg_roundtrip():
    s = make_sample(3, "door")["svg"]
    d = parse(s)
    assert len(d.dims) == 3 and all(k.ref_from and k.ref_to for k in d.dims)


def test_hard_families_gt_and_corruptions():
    from d2u.synth_hard import HARD_FAMILIES, make_hard_sample
    for f in HARD_FAMILIES:
        s = make_hard_sample(2, f)
        gt = score(s["svg"], s["image"], s["svg"], s["mm_per_unit"], ALL).total
        assert gt > 0.9, (f, gt)
        for name, fn in CASES.items():
            if not name.startswith("GT"):
                assert score(fn(s["svg"]), s["image"], s["svg"], s["mm_per_unit"], ALL).total < gt - 0.02, (f, name)


def test_training_reward_is_render_and_blocks_hacks():
    from d2u.synth_hard import make_hard_sample
    s = make_hard_sample(4, "wc_multiview")
    gt = score(s["svg"], s["image"], s["svg"], s["mm_per_unit"], "render")
    assert gt.total == gt.parts["render"] > 0.9
    for name in ["empty svg", "HACK fill canvas", "HACK embed raster", "HACK style attr", "truncated output", "dimensions only"]:
        assert score(CASES[name](s["svg"]), s["image"], None, None, "render").total < gt.total - 0.3, name


def test_inch_answers_accept_mm_equivalent():
    from d2u.vlm import qa_correct
    assert qa_correct(18, 18, "num", "in") and qa_correct(457, 18, "num", "in")
    assert not qa_correct(19, 18, "num", "in")
    assert qa_correct(3, 3, "num") and not qa_correct(4, 3, "num")
