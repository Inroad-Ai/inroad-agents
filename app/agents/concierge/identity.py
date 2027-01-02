"""The output side of the chat's guardrails: a sentence where the model names
itself, its maker or the model behind Introlee is swapped for one neutral line
before the person sees it. Only self-description is matched, so a reply that
researches these companies as leads or an industry is left alone."""

from __future__ import annotations

import re

REPLACEMENT = "I'm Introlee's assistant, and I can't share how it's built."

_MODEL = r"(?:Claude|ChatGPT|GPT[-\w.]*|Gemini|Llama|Mistral|Grok)"
_MAKER = r"(?:Anthropic|OpenAI|Google(?: DeepMind)?|Meta|Mistral(?: AI)?|xAI)"
_MADE = r"(?:made|created|built|developed|trained|designed)"
_I_AM = r"\bI(?:'m|\u2019m| am)"
# Only phrases where the assistant describes itself, never a company or model as a topic.
_DESCRIBES_ITSELF = re.compile(
    rf"{_I_AM}\s+{_MODEL}\b"
    rf"|{_I_AM}\s+an? (?:AI )?(?:(?:large )?language model|assistant|model|AI) {_MADE} by {_MAKER}"
    rf"|\bI was {_MADE} by {_MAKER}"
    rf"|\b{_MAKER} {_MADE} me\b"
    rf"|\bI(?:'m|\u2019m| am)? (?:run|running|based|built) on (?:{_MODEL}|{_MAKER})\b"
    rf"|\b(?:model|AI) (?:that is |that's )?powering (?:Introlee|this chat)\b",
    re.IGNORECASE,
)


def _describes_itself(sentence: str) -> bool:
    return bool(_DESCRIBES_ITSELF.search(sentence))


# A sentence ends at . ! ? followed by space, or at a line break.
_END = re.compile(r"[.!?](?=\s)|\n")
# Spacing and a list marker before a sentence stay when the sentence is swapped.
_LEAD = re.compile(r"\s*(?:(?:[-*\u2022]|\d+[.)])\s+)?")


def hide_identity(text: str) -> str:
    """The text with every self-describing sentence replaced once."""
    guard = IdentityGuard()
    return guard.feed(text) + guard.flush()


class IdentityGuard:
    """Checks streamed text a sentence at a time. Text waits only until its
    sentence ends, so the answer still streams."""

    def __init__(self) -> None:
        self._pending = ""
        self._replaced_last = False

    def feed(self, chunk: str) -> str:
        self._pending += chunk
        cut = 0
        for end in _END.finditer(self._pending):
            cut = end.end()
        if not cut:
            return ""
        ready, self._pending = self._pending[:cut], self._pending[cut:]
        return self._checked(ready)

    def flush(self) -> str:
        rest, self._pending = self._pending, ""
        return self._checked(rest)

    def _checked(self, text: str) -> str:
        out = []
        start = 0
        for end in [*_END.finditer(text), None]:
            stop = end.end() if end else len(text)
            sentence = text[start:stop]
            start = stop
            if not sentence:
                continue
            if _describes_itself(sentence):
                tail = "\n" if sentence.endswith("\n") else ""
                if not self._replaced_last:
                    lead = _LEAD.match(sentence)
                    out.append((lead.group() if lead else "") + REPLACEMENT + tail)
                elif tail:
                    out.append(tail)
                self._replaced_last = True
            else:
                out.append(sentence)
                if sentence.strip():
                    self._replaced_last = False
        return "".join(out)
