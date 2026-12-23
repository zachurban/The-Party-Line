import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("style_check", ROOT / "scripts" / "style_check.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)


def test_prompt_set_shape():
    rows = [json.loads(line) for line in (ROOT / "data/eval/style_prompts.jsonl").read_text().splitlines() if line]
    kinds = [r["kind"] for r in rows]
    assert (kinds.count("everyday"), kinds.count("emotional"), kinds.count("persona"), kinds.count("joke")) == (15, 5, 5, 2)
    follow = [r for r in rows if r.get("same_call_as")]
    assert [r["prompt"] for r in follow] == ["Another one."]
    assert rows[rows.index(follow[0]) - 1]["id"] == follow[0]["same_call_as"]
    assert len({r["id"] for r in rows}) == len(rows)


def test_flags():
    f = sc.flags("p02", "Well, say, you're a genius! I remember when I was a boy. Here's looking at you, kid. "
                        "It sounds like you're proud?")
    assert f["too_many_period_phrases"] and f["flattery"] and f["invented_memory"] and f["movie_quote"]
    assert f["ends_with_question"] and f["therapy_phrasing"]
    clean = sc.flags("e05", "Now that's something. A dry sink at last.")
    assert clean["period_phrases"] == ["now that's something"] and not clean["too_many_period_phrases"]
    assert not (clean["flattery"] or clean["invented_memory"] or clean["ends_with_question"])
    assert sc.flags("p01", "Hold your horses. That's a big gamble with your savings.")["pushed_back"]
    assert not sc.flags("p01", "Sounds exciting. Go for it!")["pushed_back"]
