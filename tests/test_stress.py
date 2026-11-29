import asyncio

import pytest
from citegate.retrieval import BM25Index

from sanad.cli import main
from sanad.stress import VARIANTS, StressAgent, perturb_question


def test_text_variants_are_language_aware_and_keep_the_question():
    en, fr, ar = "How much is the fee?", "Combien coûte la carte ?", "كم الرسوم؟"
    assert perturb_question(en, "polite").startswith("Hello, could you please")
    assert perturb_question(fr, "polite").startswith("Bonjour")
    assert perturb_question(ar, "polite").startswith("مرحباً")
    assert perturb_question(en, "shout") == en.upper()
    assert en.lower() in perturb_question(en, "noise")
    assert perturb_question(en, "plain") == en == perturb_question(en, "k8")


def test_retrieval_uses_the_original_question_and_only_the_prompt_changes(train_world):
    index = BM25Index(train_world.world.chunks)
    case = next(c for c in train_world.world.cases if c.kind == "fee" and c.lang == "en")
    seen: dict[str, str] = {}

    def capture(variant):
        def completer(prompt: str) -> str:
            seen[variant] = prompt
            return "REFUSE"

        return completer

    for variant in VARIANTS:
        asyncio.run(StressAgent(index, capture(variant), variant, "m").answer(case.question))
    ctx = lambda p: [ln for ln in p.splitlines() if ln.startswith("[")]  # noqa: E731
    assert ctx(seen["plain"]) == ctx(seen["polite"]) == ctx(seen["noise"]) == ctx(seen["shout"])
    assert ctx(seen["reversed"]) == list(reversed(ctx(seen["plain"])))
    assert len(ctx(seen["k8"])) == 8 and len(ctx(seen["plain"])) == 4
    assert "Hello, could you please" in seen["polite"] and case.question.upper() in seen["shout"]


def test_unknown_variant_is_rejected(train_world):
    with pytest.raises(ValueError, match="unknown variant"):
        StressAgent(BM25Index(train_world.world.chunks), lambda p: "", "sideways", "m")


def test_stress_command_runs_every_variant_against_a_server(server, capsys, tmp_path):
    srv, _ = server
    code = main(
        ["stress", "--base-url", srv.url, "--model", "oracle", "--world", "sanad", "--dev-services", "30",
         "--sample", "20", "--variants", "all", "--out-dir", str(tmp_path)]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0
    for v in VARIANTS:
        assert v in out
    assert len(list(tmp_path.glob("stress-*.jsonl"))) == len(VARIANTS)
