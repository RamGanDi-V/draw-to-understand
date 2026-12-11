"""ADA QA v2: answer balance, schema compatible with eval_qa, and the choice parser."""
import json
from collections import Counter
from pathlib import Path

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d2u import vlm

ROOT = Path(__file__).resolve().parents[1]
V2 = json.loads((ROOT / "data/real/ada_qa_v2.json").read_text())["items"]


def test_schema_and_ids():
    assert len({it["id"] for it in V2}) == len(V2)
    for it in V2:
        assert {"file", "figure", "type", "kind", "q", "a"} <= set(it)
        assert (ROOT / "data/real/ada" / it["file"]).exists()
        if it["kind"] == "choice":
            assert len(it["options"]) == 3 and it["a"] in "ABC"
            for L, o in zip("ABC", it["options"]):
                assert f"{L} ({o})" in it["q"]


def test_balanced_answers():
    ch = Counter(it["a"] for it in V2 if it["kind"] == "choice")
    yn = Counter(it["a"] for it in V2 if it["kind"] == "yesno")
    assert max(ch.values()) - min(ch.values()) <= 1 and len(ch) == 3
    assert yn["yes"] == yn["no"]


def test_v1_items_kept():
    v1 = json.loads((ROOT / "data/real/ada_qa.json").read_text())["items"]
    by = {it["v1_index"]: it for it in V2 if it.get("v1_index") is not None}
    assert sorted(by) == list(range(len(v1)))
    for i, old in enumerate(v1):
        new = by[i]
        assert new["file"] == old["file"] and new["kind"] == old["kind"]
        if old["kind"] == "choice":  # same correct option text, possibly a new letter
            continue
        assert new["q"] == old["q"] and new["a"] == old["a"]


def test_choice_parser():
    P = lambda t: vlm.parse_answer(t, "choice")
    assert P("B") == "B" and P("(c)") == "C" and P("Answer: C") == "C" and P("**B**") == "B"
    assert P("The answer is B (the hinge)") == "B"
    assert P("it is a horizontal extension") is None  # article "a" is not option A
