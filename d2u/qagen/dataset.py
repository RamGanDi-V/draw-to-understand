"""Training-scale plan-drawing dataset: image + plan-SVG GT + rule-computed QA (+ counterfactual twins).

    python -m d2u.qagen.dataset --out work/plan_ds --train 6000 --val 300 --test 600 --workers 4

Splits (seeds never overlap):
  train / val       synthetic, families corridor + cluster, random difficulty knobs
  test_iid          same distribution as train
  test_ood_style    unseen style: outlined walls, very small text, large canvases
  test_ood_size     bigger floors (12-18 rooms) on the same canvases -> tiny everything
  test_ifc          public IFC models (buildingSMART Duplex + Medical-Dental Clinic, CC BY 4.0),
                    real building geometry drawn by our renderer
Real drawings (ADA, Caltrans, CubiCasa) are never generated here: they stay test-only elsewhere.

Each jsonl record follows the d2u split format (id, family, image_path, svg, qa=[{q, a, kind, unit}])
plus svg_schema="plansvg" so the trainer uses plansvg.render_reward, and pair_id / flipped for twins.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from multiprocessing import Pool

from . import edits, emit, plansvg, qa, shortcuts, synth_plan
from .model import renumber

QA_PER_IMAGE = 10
P_TWIN = 0.25

COUNT_TEMPLATES = {"count_doors_room", "count_windows_room", "count_symbol_room", "count_symbol_total", "egress_doors"}


# ----------------------------------------------------------------------------- knobs
def sample_spec(rng, split, k):
    fam = rng.choice(["corridor", "cluster"])
    spec = dict(family=fam, seed=k,
                n_rooms=rng.randint(4, 10) if fam == "corridor" else rng.randint(4, 9),
                canvas=rng.choice([512, 640, 768, 896, 1024]),
                text_px=round(rng.uniform(6.0, 12.0), 1),
                density=rng.choice([0, 1, 1, 2, 2]),
                panel=rng.random() < 0.75, wall="solid")
    if split == "test_ood_style":
        spec.update(wall="outline", text_px=round(rng.uniform(5.0, 6.5), 1), canvas=rng.choice([1024, 1280]),
                    density=2)
    if split == "test_ood_size":
        spec.update(n_rooms=rng.randint(12, 18) if fam == "corridor" else rng.randint(10, 14))
    return spec


def make_plan(spec):
    dens = max(spec["density"], 1)          # symbols exist in the model even when not drawn
    if spec["family"] == "corridor":
        p = synth_plan.generate(seed=spec["seed"], n_rooms=spec["n_rooms"], density=dens)
        p.meta["family"] = "corridor"
    else:
        p = synth_plan.generate_cluster(seed=spec["seed"], n_rooms=spec["n_rooms"], density=dens)
    rng = random.Random(f"ids-{spec['seed']}")
    # random floor / numbering start so ids are not guessable ("101", "D01" would dominate otherwise)
    return renumber(p, room_offset=rng.choice([0, 100, 200, 300]) + rng.choice([0, 10, 20, 40]),
                    tag_offset=rng.choice([0, 0, 10, 20, 100, 200]))


# ----------------------------------------------------------------------------- one drawing
def draw(plan, st, P=None, s=None):
    svg, ids, ppm = emit.emit(plan, st, P, s)
    img, boxes, marks = plansvg.render(plansvg.parse(svg))
    vis = {pid for pid, b in zip(ids, boxes) if b is not None}
    occ = {ids[i] for i in plansvg.occluded(marks)}
    return svg, img, vis, occ, ppm


def candidate_items(plan, st, vis, occ):
    out, n_occ = [], 0
    for it in qa.generate(plan, density=st.density, per_template=0, schedule=st.panel):
        t = qa.TEMPLATES[it["template"]]
        if "legend" in t.needs and not st.panel:
            continue
        ev = [e for e in it["evidence"] if e != "-"]
        if not all(e in vis for e in ev):
            continue
        if any(e in occ for e in ev):
            n_occ += 1
            continue
        out.append(it)
    return out, n_occ


def to_record_qa(it):
    at = it["answer_type"]
    kind = {"int": "num", "yesno": "yesno"}.get(at, at)
    unit = "count" if it["template"] in COUNT_TEMPLATES else "mm"
    return dict(q=it["prompt"], a=it["answer"], kind=kind, unit=unit, fmt=True, template=it["template"],
                level=it["level"], answer_type=at, qid=it["id"], evidence=it["evidence"], params=it["params"])


SVG_BUDGET_CHARS = {"train": 4100, "val": 4100, "test_iid": 4100}   # ~2k Qwen tokens (2.0 chars/token)


def build_one(args):
    split, k, base_seed, out = args
    rng = random.Random(f"{split}-{base_seed + k}")
    spec = sample_spec(rng, split, base_seed + k)
    budget = SVG_BUDGET_CHARS.get(split)
    while True:
        plan = make_plan(spec)
        st = emit.TileStyle(canvas=spec["canvas"], text_px=spec["text_px"], density=spec["density"],
                            panel=spec["panel"], wall=spec["wall"])
        P, s = emit.fit(plan, st)
        # annotation height follows the drawing scale like on paper (about 120-300 mm in the world)
        st.text_px = round(min(max(st.text_px, 5.0, 0.12 * s * 1000), max(5.0, 0.30 * s * 1000)), 1)
        P, s = emit.fit(plan, st)
        svg, img, vis, occ, ppm = draw(plan, st, P, s)
        if budget is None or len(svg) <= budget or spec["n_rooms"] <= 3:
            break
        spec["n_rooms"] -= 1          # keep the target SVG short enough for a 2B policy
    rid = f"{split}-{spec['family']}-{base_seed + k}"
    img.save(os.path.join(out, "images", rid + ".png"))
    items, n_occ = candidate_items(plan, st, vis, occ)
    rec = dict(id=rid, family=f"plan_{spec['family']}", seed=base_seed + k, image_path=f"images/{rid}.png",
               svg=svg, svg_schema="plansvg", mm_per_unit=None, style=st.as_dict(), px_per_m=round(ppm, 2),
               n_rooms=len(plan.rooms), n_doors=len(plan.doors), plan=plan.name, cand=items, n_occluded=n_occ,
               svg_chars=len(svg))
    twin = None
    if rng.random() < P_TWIN:
        try:
            pc, desc = _edit(plan, rng)
            same_frame = pc.bbox == plan.bbox
            svg2, img2, vis2, occ2, ppm2 = draw(pc, st, P if same_frame else None, s if same_frame else None)
            tid = rid + "-cf"
            img2.save(os.path.join(out, "images", tid + ".png"))
            flip_cand = []
            for it in items:
                new = qa.make_item(pc, it["template"], it["params"])
                if new is not None and new["answer"] != it["answer"] and all(e in vis2 for e in new["evidence"]) \
                        and not any(e in occ2 for e in new["evidence"]):
                    flip_cand.append(it)
            twin = dict(id=tid, family=rec["family"], seed=rec["seed"], image_path=f"images/{tid}.png", svg=svg2,
                        svg_schema="plansvg", mm_per_unit=None, style=st.as_dict(), px_per_m=round(ppm2, 2),
                        n_rooms=len(pc.rooms), n_doors=len(pc.doors), plan=pc.name + "-cf", pair_id=rid, edit=desc,
                        _plan=pc, _vis=vis2, _occ=occ2, _flip=flip_cand)
        except Exception as e:   # an edit that does not apply to this plan
            twin = None
    rec["_plan"] = plan
    return rec, twin


def _edit(plan, rng):
    inner = [d for d in plan.doors.values() if "EXT" not in d.rooms]
    choices = []
    if inner:
        d = rng.choice(inner)
        choices += [lambda: edits.remove_door(plan, d.id),
                    lambda: edits.set_door_width(plan, d.id, 760 if d.width >= 815 else 1000)]
    if plan.windows:
        w = rng.choice(list(plan.windows))
        choices.append(lambda: edits.remove_window(plan, w))
    rooms = [r for r in plan.rooms.values() if r.kind != "stair"]
    r = rng.choice(rooms)
    choices.append(lambda: edits.add_symbol(plan, r.id, rng.choice(["smoke_detector", "extinguisher", "outlet", "sprinkler"]),
                                            seed=rng.randrange(1 << 30)))
    if plan.meta.get("family") == "corridor":
        cw = plan.meta["corridor_clear"]
        choices.append(lambda: edits.set_corridor_clear(plan, 1050 if cw >= 1120 else 1500))
    return rng.choice(choices)()


# ----------------------------------------------------------------------------- split
def build_split(out_root, split, n, base_seed, workers=4, qa_per_image=QA_PER_IMAGE, seed=0):
    out = os.path.join(out_root, split)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    jobs = [(split, k, base_seed, out) for k in range(n)]
    if workers > 1:
        with Pool(workers) as pool:
            res = pool.map(build_one, jobs, chunksize=16)
    else:
        res = [build_one(j) for j in jobs]
    recs = [r for r, _ in res]
    twins = {t["pair_id"]: t for _, t in res if t}
    _select_qa(recs, qa_per_image, seed)
    # make sure each pair carries questions that DO flip (up to 3), not only ones that happen to
    for r in recs:
        t = twins.get(r["id"])
        if not t:
            continue
        have = {q["qid"] for q in r["qa"]}
        fl = [it for it in t["_flip"] if it["id"] not in have]
        random.Random(r["id"]).shuffle(fl)
        for it in fl[:3]:
            q = to_record_qa(it); q["_protect"] = True
            r["qa"].append(q)
    _final_balance(recs, seed)
    # twins: the SAME questions, re-answered on the edited plan (if still visible and unoccluded)
    out_recs = []
    for r in recs:
        out_recs.append(r)
        t = twins.get(r["id"])
        if not t:
            continue
        tq = []
        for q in r["qa"]:
            new = qa.make_item(t["_plan"], q["template"], q["params"])
            if new is None or not all(e in t["_vis"] for e in new["evidence"]) or any(e in t["_occ"] for e in new["evidence"]):
                continue
            nq = to_record_qa(new)
            nq["flipped"] = nq["a"] != q["a"]
            q["flips_in_twin"] = nq["flipped"]
            tq.append(nq)
        t["qa"] = tq
        out_recs.append(t)
    for r in out_recs:
        for q in r["qa"]:
            q.pop("_protect", None)
    with open(os.path.join(out, "data.jsonl"), "w") as f:
        for r in out_recs:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_") and k != "cand"}) + "\n")
    return out_recs


def _final_balance(recs, seed):
    """After per-image selection, balance answers per (template, masked question text): the masked text
    keeps room names and rule thresholds, so this removes text-only priors such as "a corridor has no
    windows" or "815 mm doors usually pass". Cap = minority count for yes/no, 2nd most common count
    otherwise; a key with a single possible answer is dropped. Counterfactual flips are protected."""
    rng = random.Random(seed + 7)
    byt = defaultdict(list)
    for r in recs:
        for q in r["qa"]:
            byt[(q["template"], _mask(q["q"]))].append((r, q))
    drop = set()
    for t, pairs in byt.items():
        cnt = Counter(q["a"] for _, q in pairs)
        if len(cnt) < 2:
            if len(pairs) > 1 or pairs[0][1]["answer_type"] == "yesno":
                drop.update(id(q) for _, q in pairs if not q.get("_protect"))
            continue
        vals = sorted(cnt.values(), reverse=True)
        cap = vals[-1] if pairs[0][1]["answer_type"] == "yesno" else vals[1]
        for a, c in cnt.items():
            if c <= cap:
                continue
            cand = [(r, q) for r, q in pairs if q["a"] == a and not q.get("_protect")]
            rng.shuffle(cand)
            for r, q in cand[: c - cap]:
                drop.add(id(q))
    for r in recs:
        r["qa"] = [q for q in r["qa"] if id(q) not in drop]


def _select_qa(recs, k, seed):
    """Pool the candidates of the split, balance answers per template, then keep <= k per image
    (round-robin over templates so every image gets a mix of levels)."""
    rng = random.Random(seed)
    pool = [dict(it, _rid=r["id"]) for r in recs for it in r["cand"]]
    bal = shortcuts.balance(pool, seed=seed)
    by_img = defaultdict(list)
    for it in bal:
        by_img[it["_rid"]].append(it)
    for r in recs:
        its = by_img.get(r["id"], [])
        rng.shuffle(its)
        byt = defaultdict(list)
        for it in its:
            byt[it["template"]].append(it)
        chosen, order = [], list(byt)
        rng.shuffle(order)
        while len(chosen) < k and any(byt.values()):
            for t in order:
                if byt[t] and len(chosen) < k:
                    chosen.append(byt[t].pop())
        r["qa"] = [to_record_qa(it) for it in chosen]


# ----------------------------------------------------------------------------- IFC test split
IFC_SOURCES = {   # buildingSMART community sample files, CC BY 4.0 (see docs/qagen_sources.md)
    "duplex": ("https://media.githubusercontent.com/media/buildingsmart-community/Community-Sample-Test-Files/main/"
               "IFC%202.3.0.1%20(IFC%202x3)/Duplex%20Apartment/Duplex_A_20110907.ifc", ["Level 1", "Level 2"]),
    "clinic": ("https://media.githubusercontent.com/media/buildingsmart-community/Community-Sample-Test-Files/main/"
               "IFC%202.3.0.1%20(IFC%202x3)/Medical-Dental%20Clinic/Clinic_Architectural.ifc", ["First Floor", "Second Floor"]),
}


def build_ifc_split(out_root, src_dir, styles_per_storey=3, qa_per_image=12, seed=0):
    import urllib.request

    from . import ifc_plan
    out = os.path.join(out_root, "test_ifc")
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    rng = random.Random(seed)
    recs = []
    for name, (url, storeys) in IFC_SOURCES.items():
        path = os.path.join(src_dir, f"{name}.ifc")
        if not os.path.exists(path):
            os.makedirs(src_dir, exist_ok=True)
            urllib.request.urlretrieve(url, path)
        for storey in storeys:
            plan = ifc_plan.load(path, storey=storey, seed=0, density=1.0)
            big = len(plan.rooms) > 40
            for j in range(styles_per_storey):
                st = emit.TileStyle(canvas=rng.choice([2048, 2560]) if big else rng.choice([768, 1024]),
                                    text_px=round(rng.uniform(6, 10), 1), density=rng.choice([1, 2]), panel=True)
                svg, img, vis, occ, ppm = draw(plan, st)
                rid = f"test_ifc-{name}-{storey.replace(' ', '')}-{j}"
                img.save(os.path.join(out, "images", rid + ".png"))
                items, n_occ = candidate_items(plan, st, vis, occ)
                recs.append(dict(id=rid, family=f"ifc_{name}", seed=j, image_path=f"images/{rid}.png", svg=svg,
                                 svg_schema="plansvg", mm_per_unit=None, style=st.as_dict(), px_per_m=round(ppm, 2),
                                 n_rooms=len(plan.rooms), n_doors=len(plan.doors), plan=plan.name, cand=items,
                                 n_occluded=n_occ, source=url, license="CC BY 4.0 (buildingSMART community samples)"))
    _select_qa(recs, qa_per_image, seed)
    with open(os.path.join(out, "data.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps({k: v for k, v in r.items() if not k.startswith("_") and k != "cand"}) + "\n")
    return recs


# ----------------------------------------------------------------------------- stats
def stats(recs):
    qs = [q for r in recs for q in r["qa"]]
    base = [r for r in recs if "pair_id" not in r]
    tw = [r for r in recs if "pair_id" in r]
    items = [dict(template=q["template"], answer=q["a"], plan=r["plan"].replace("-cf", ""), answer_type=q["answer_type"])
             for r in base for q in r["qa"]]
    st = shortcuts.answer_stats(items) if items else {}
    chance = {}
    for t, v in st.items():
        chance[t] = round(1 / v["distinct"], 2) if v["distinct"] else 0
    lens = [len(r["svg"]) for r in base]
    edits_ = Counter(("door width" if r["edit"].startswith("door") else " ".join(r["edit"].split(" ")[:2])) for r in tw)
    return dict(
        images=len(base), twins=len(tw), qa=len(qs),
        qa_per_template=dict(Counter(q["template"] for r in base for q in r["qa"])),
        qa_per_level=dict(Counter(q["level"] for r in base for q in r["qa"])),
        majority_share={t: v["majority"] for t, v in st.items()}, chance=chance,
        const_guess_overall=round(sum(st[t]["majority"] * st[t]["n"] for t in st) / max(1, sum(v["n"] for v in st.values())), 3),
        twin_questions=sum(len(r["qa"]) for r in tw), twin_flipped=sum(q.get("flipped", False) for r in tw for q in r["qa"]),
        twin_edits=dict(edits_),
        svg_chars=dict(mean=round(sum(lens) / max(1, len(lens))), p50=_pct(lens, 50), p90=_pct(lens, 90), max=max(lens or [0])),
        px_per_m=dict(p10=_pct([r["px_per_m"] for r in base], 10), p50=_pct([r["px_per_m"] for r in base], 50),
                      p90=_pct([r["px_per_m"] for r in base], 90)),
        text_px=dict(p10=_pct([r["style"]["text_px"] for r in base], 10), p90=_pct([r["style"]["text_px"] for r in base], 90)),
        canvas=dict(Counter(r["style"]["canvas"] for r in base)),
        density=dict(Counter(r["style"]["density"] for r in base)),
        families=dict(Counter(r["family"] for r in base)),
        occlusion_dropped=sum(r.get("n_occluded", 0) for r in base),
    )


def _mask(q):
    """Question text with ids and numbers masked: what a text-only model can condition on
    (room names, thresholds stay because they are words / in the rule)."""
    q = re.sub(r"\broom \S+ \(", "room # (", q)
    q = re.sub(r"\bD\d+\b", "D#", q)
    q = re.sub(r"'\d+'", "'#'", q)
    return q


def prior_baseline(train_recs, test_recs):
    """Text-only prior: the most common TRAIN answer for the same masked question text (falls back to the
    template majority). Accuracy on test = how much is answerable without looking at the drawing."""
    by_key, by_t = defaultdict(Counter), defaultdict(Counter)
    for r in train_recs:
        if "pair_id" in r:
            continue
        for q in r["qa"]:
            by_key[(q["template"], _mask(q["q"]))][q["a"]] += 1
            by_t[q["template"]][q["a"]] += 1
    hit, n, per = 0, 0, defaultdict(list)
    for r in test_recs:
        if "pair_id" in r:
            continue
        for q in r["qa"]:
            c = by_key.get((q["template"], _mask(q["q"]))) or by_t.get(q["template"])
            g = c.most_common(1)[0][0] if c else None
            ok = float(g == q["a"])
            per[q["template"]].append(ok); hit += ok; n += 1
    return dict(overall=round(hit / max(1, n), 3), per_template={t: round(sum(v) / len(v), 2) for t, v in per.items()})


def _pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(math.floor(p / 100 * len(xs))))]


def main(out, n_train=6000, n_val=300, n_test=600, n_ood=300, workers=4, ifc_src=None):
    splits = [("train", n_train, 0), ("val", n_val, 1_000_000), ("test_iid", n_test, 2_000_000),
              ("test_ood_style", n_ood, 3_000_000), ("test_ood_size", n_ood, 4_000_000)]
    report, built = {}, {}
    for name, n, s0 in splits:
        if n:
            built[name] = build_split(out, name, n, s0, workers=workers)
            report[name] = stats(built[name])
            print(name, json.dumps({k: report[name][k] for k in ("images", "twins", "qa", "const_guess_overall")}), flush=True)
    if ifc_src is not None:
        built["test_ifc"] = build_ifc_split(out, ifc_src)
        report["test_ifc"] = stats(built["test_ifc"])
        print("test_ifc", json.dumps({k: report["test_ifc"][k] for k in ("images", "qa", "const_guess_overall")}), flush=True)
    if "train" in built:
        report["text_only_prior"] = {k: prior_baseline(built["train"], v) for k, v in built.items() if k != "train"}
        print("text-only prior:", {k: v["overall"] for k, v in report["text_only_prior"].items()}, flush=True)
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(report, f, indent=1)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/plan_ds")
    ap.add_argument("--train", type=int, default=6000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--test", type=int, default=600)
    ap.add_argument("--ood", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ifc-src", default=None, help="folder to cache the IFC files (omit to skip test_ifc)")
    a = ap.parse_args()
    main(a.out, a.train, a.val, a.test, a.ood, a.workers, a.ifc_src)
