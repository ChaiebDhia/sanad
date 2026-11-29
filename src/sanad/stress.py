"""Robustness stress test: the same grounded-answering task, with the model's input perturbed.

citegate's golden set is templated, so a model can score 100% on it and still be brittle. This
module re-runs citegate's own cases through citegate's own metrics, changing only what the MODEL
sees: how the question is worded, how the passages are ordered, or how many distractor passages
arrive. Retrieval always uses the ORIGINAL question, so a failure under a text variant is the
model's fault, not the retriever's. Nothing here scores answers: that stays in citegate.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from citegate.agents import AgentAnswer
from citegate.llm import PROMPT
from citegate.retrieval import BM25Index
from citegate.text import detect_lang

from .prompts import parse

Completer = Callable[[str], str]

_POLITE = {
    "en": "Hello, could you please tell me: {q}",
    "fr": "Bonjour, pourriez-vous me dire : {q}",
    "ar": "مرحباً، هل يمكنك أن تخبرني: {q}",
}
_NOISE_PREFIX = {
    "en": "Hi!! quick question for the city office -- ",
    "fr": "Salut !! petite question pour la mairie -- ",
    "ar": "سلام!! سؤال سريع للبلدية -- ",
}
_NOISE_SUFFIX = {"en": " thanks!!", "fr": " merci !!", "ar": " شكراً!!"}

VARIANTS = ("plain", "polite", "noise", "shout", "reversed", "k8")


def _lang(question: str) -> str:
    lang = detect_lang(question)
    return lang if lang in _POLITE else "en"


def perturb_question(question: str, variant: str) -> str:
    """The wording the model is shown. Retrieval does not see this."""
    lang = _lang(question)
    if variant == "polite":
        return _POLITE[lang].format(q=question)
    if variant == "noise":
        return _NOISE_PREFIX[lang] + question.lower() + _NOISE_SUFFIX[lang]
    if variant == "shout":
        return question.upper()
    return question


class StressAgent:
    """citegate-compatible agent (``name`` and ``async answer``) that applies one perturbation."""

    def __init__(self, index: BM25Index, completer: Completer, variant: str, name: str) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; choose from {', '.join(VARIANTS)}")
        self.index, self.completer, self.variant = index, completer, variant
        self.name = f"{name}[{variant}]"

    def prompt_for(self, question: str) -> str:
        k = 8 if self.variant == "k8" else 4
        hits = [chunk for chunk, _ in self.index.search(question, k)]  # original question
        if self.variant == "reversed":
            hits.reverse()
        context = "\n".join(f"[{c.id}] {c.text}" for c in hits)
        shown = perturb_question(question, self.variant)
        return PROMPT.format(context=context, question=shown)

    async def answer(self, question: str) -> AgentAnswer:
        raw = await asyncio.to_thread(self.completer, self.prompt_for(question))
        return parse(raw, question)
