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
