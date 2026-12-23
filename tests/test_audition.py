import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "audition_voices", Path(__file__).resolve().parent.parent / "scripts" / "audition_voices.py")
av = importlib.util.module_from_spec(spec)
spec.loader.exec_module(av)


def test_speeds_are_announced_as_words():
    assert av.spoken_speed(0.92) == "point nine two"
    assert av.spoken_speed(0.95) == "point nine five"
    assert av.spoken_speed(1.0) == "one point oh"
    assert av.spoken_speed(1.05) == "one point oh five"


def test_voice_names_are_announced_as_words():
    assert av.spoken_name("am_michael") == "Michael, American male."
    assert av.spoken_name("af_heart") == "Heart, American female."


def test_persona_sample_uses_one_period_expression():
    low = av.PERSONA_REPLY.lower()
    assert sum(p in low for p in ("good heavens", "well,", "say,", "swell", "i'll tell you")) == 1
