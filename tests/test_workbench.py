from d2u.workbench import results, studio


def test_studio_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "WORK", str(tmp_path))
    s = studio.build(studio.Session(), studio.load_plan("synthetic", 0, 8), studio.make_style(30, 9, 1, 1.5, True, True))
    s = studio.add_batch(s, [1])
    assert s.items and len({i["plan"] for i in s.items}) == 2
    full, crop = studio.evidence_view(s, 0)
    assert full is not None
    s = studio.apply_edit(s, next(c for c in studio.edit_choices(s.plan) if c.startswith("remove door")))
    assert studio.cf_table(s.cf_rows)
    assert studio.cf_diff(s)[1] is not None
    assert studio.export(s, "t").endswith(".zip")


def test_results_pivot():
    rows = results.load(results.find_files())
    assert rows
    t = results.pivot(results.frame(rows))
    assert "full" in t.columns


def test_itemset_run(tmp_path, monkeypatch):
    from d2u.workbench import evalrun
    monkeypatch.setattr(studio, "WORK", str(tmp_path))
    monkeypatch.setattr(evalrun, "WORK", str(tmp_path))
    s = studio.build(studio.Session(), studio.load_plan("synthetic", 0, 8), studio.make_style(30, 9, 1, 1.5, True, True),
                     per_template=2)
    s = studio.add_batch(s, [1, 2], per_template=2)
    studio.export(s, "set", [1.0, 0.5])
    spec = evalrun.item_sets()[0]
    conds = evalrun.conditions(spec)
    assert conds == ["full@1.00", "full@0.50", "crop", "text", "cf"]
    st = evalrun.open_set(spec)
    assert any(it["cf"]["answer"] != it["answer"] for it in st.items if "cf" in it)
    r = evalrun.make_runner("baseline:majority", st)
    out = [row for _, _, row in evalrun.run(st, r, conds) if row]
    assert len(out) >= len(st.items) * 4
    df = results.frame(results.load([evalrun.out_path(st.name, r.name)]))
    assert results.breakdown(df) is not None
    assert "cf_pair" in results.pivot(df).columns


def test_builtin_ada(tmp_path, monkeypatch):
    from d2u.workbench import evalrun
    monkeypatch.setattr(evalrun, "WORK", str(tmp_path))
    st = evalrun.open_set("builtin:ada")
    r = evalrun.make_runner("baseline:majority", st)
    out = [row for _, _, row in evalrun.run(st, r, ["full"], limit=5) if row]
    assert len(out) == 5 and all(o["level"].startswith("ADA-") for o in out)


def test_compliance():
    from d2u.workbench import compliance
    p = studio.load_plan("synthetic", 0, 8)
    rows = compliance.check(p, door_min=2000)
    assert rows and not all(r["ok"] for r in rows if r["rule"] == "door width")
    assert compliance.marked_sheet(p, studio.make_style(30, 9, 1, 1.5, True, True), rows) is not None
    assert all(q["answer"] in ("yes", "no") or q["answer_type"] == "rooms" for q in compliance.questions(p))
