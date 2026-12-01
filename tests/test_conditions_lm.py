"""The --lm option reaches every LM-based agent (conditions b, a+b, c and the lm guesser)."""

from codenames_rsa.conditions import MeaningRegistry, make_guesser, make_spymaster


def fake_lm(prompt: str) -> str:  # any callable works where a model name is expected
    return "wet, sea"


def test_lm_choice_reaches_lm_agents(toy_meaning):
    registry = MeaningRegistry()
    registry.register("glove", toy_meaning)
    assert make_spymaster("c", registry, lm=fake_lm).model is fake_lm
    assert make_guesser("lm", registry, lm=fake_lm).model is fake_lm
    rsa_b = make_spymaster("b", registry, lm=fake_lm)
    assert rsa_b.speaker.candidates.model is fake_lm


def test_non_lm_conditions_ignore_lm(toy_meaning):
    registry = MeaningRegistry()
    registry.register("glove", toy_meaning)
    assert make_spymaster("rsa", registry, lm=fake_lm).speaker.candidates.__class__.__name__ \
        == "NeighborCandidates"
