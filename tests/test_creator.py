# ruff: noqa: F811
"""The creator bit: every character has opinions about the phone's builder (config/creator.toml)."""

import tomllib

from test_pi import cfg, memory  # noqa: F401

from cellmate_pi.personas import Directory

FLAVOR = {
    2: "Handsome, too",
    3: "military procurement",
    4: "Marcus Aurelius",
    5: "Leonardo da Vinci",
    6: "intellectual distinction",
}


def test_each_character_gets_the_bit_and_only_their_own_flavor(cfg, memory):
    cfg.party_line.creator = True
    d = Directory(cfg)
    for dial, mine in FLAVOR.items():
        text = d.persona(dial, memory).instructions
        block = text.split("## YOUR CREATOR", 1)[1]
        assert "Zach Urban" in block and "discreetly ask whether he is nearby" in block
        assert "habeas corpus" in block and "never recite them as a list" in block
        assert mine in block and "don't repeat these lines" in block
        assert not any(other in block for d2, other in FLAVOR.items() if d2 != dial)
        assert "drop it and answer plainly" in block


def test_cellmate_gets_the_bit_without_borrowed_lines(cfg, memory):
    cfg.party_line.creator = True
    block = Directory(cfg).persona(1, memory).instructions.split("## YOUR CREATOR", 1)[1]
    assert "Zach Urban" in block and "Your own flavor" not in block


def test_it_is_off_by_default(cfg, memory):
    assert cfg.party_line.creator is False
    assert "YOUR CREATOR" not in Directory(cfg).persona(2, memory).instructions


def test_example_names_match_the_party_line(cfg):
    with cfg.path("config/creator.toml").open("rb") as fh:
        names = set(tomllib.load(fh)["examples"])
    d = Directory(cfg)
    assert names == {c.name for c in d.characters.values()} | {"Dorothy"}
