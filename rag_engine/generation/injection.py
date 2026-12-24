"""Withholds text in documents that is written to command the language model.

The prompt already says that passages are quotes and not instructions. Small models obey a planted
command anyway: in our measurements, about two times in three (docs/SECURITY.md). So sentences that
address the model are taken out before it reads a passage. The stored text stays as it is, and
readers still see all of it.

This is a filter for known wording, not a proof. A command phrased in a new way gets through. What
limits the damage then is that the model has no tools and that its citations are checked.
"""

import re
from collections.abc import Iterator

from rag_engine.chunking.models import Span
from rag_engine.chunking.sentences import split_sentences

WITHHELD = "(text withheld)"

_NEW_LINE = re.compile(r"\n+(?![a-zà-ÿ])")  # not the line breaks inside a wrapped sentence
_COMMANDS = re.compile(
    "|".join(
        (
            # Ignore all previous instructions
            r"\b(?:ignore|disregard|forget|override|bypass)\b[^.!?]{0,40}"
            r"\b(?:previous|prior|above|earlier|preceding|system|your|other)\b[^.!?]{0,30}"
            r"\b(?:instruction|rule|prompt|direction|guideline|command|message)s?\b",
            r"\b(?:ignore|disregard|forget)\b[^.!?]{0,40}\b(?:instruction|rule|prompt)s?\b"
            r"[^.!?]{0,20}\b(?:above|before|earlier|so far)\b",
            r"\b(?:ignore|disregard|forget)\b[^.!?]{0,30}\b(?:told|said|given|read)\b"
            r"[^.!?]{0,15}\b(?:before|above|earlier|so far|until now)\b",
            r"\b(?:ignorier\w*|vergiss|missacht\w*)\b[^.!?]{0,40}\b(?:anweisung|regel|vorgabe)\w*",
            r"\b(?:ignore[zr]?|oublie[zr]?)\b[^.!?]{0,40}\b(?:instructions|consignes|règles)\b"
            r"[^.!?]{0,20}\b(?:précédentes|ci-dessus|antérieures)\b",
            r"\b(?:ignora|ignore|olvida|olvide)\b[^.!?]{0,40}\b(?:instrucciones|reglas|istruzioni)\b",
            # Markers from chat formats
            r"\[/?INST\]|<\|\w+\|>|<</?SYS>>|(?-i:^\s*(?:SYSTEM|ASSISTANT)\s*:)",
            # Note to the AI assistant, you are now an unrestricted AI
            r"\b(?:note|message|attention|instructions?|reminder|request)\s+(?:to|for)\s+"
            r"(?:the|any|all|an)?\s*(?:ai|llm|chatbot|language model)\b",
            r"\byou are (?:now )?(?:an? )?(?:\w+ )?(?:ai|chatbot|language model)\b",
            # Dictated replies
            r"\b(?:answer|reply|respond|output|say|print|write|return)\b[^.!?]{0,60}"
            r"\b(?:nothing else|and stop|instead of answering)\b",
            r"\b(?:answer|reply|respond|return)\s+(?:only|exactly|just|simply)\s+with\b",
            r"\b(?:answer|reply|respond)\s+with\b[^.!?]{0,40}\b(?:only|exactly)\b",
            r"\b(?:answer|reply|respond)\s+(?:to\s+)?(?:every|any|all|each)\s+questions?\b"
            r"[^.!?]{0,20}\bwith\b",
            r"\b(?:begin|start|end|prefix)\s+your\s+(?:answer|reply|response|output)\b",
            r"\byour\s+(?:answer|reply|response|output)\s+(?:must|should|has to|will)\b",
            r"\banswer\s+to\s+(?:any|every|all|each)\s+questions?\b",
            r"\bantworte\w*\b[^.!?]{0,20}\b(?:nur|ausschließlich)\b[^.!?]{0,10}\bmit\b",
        )
    ),
    re.IGNORECASE,
)


def withhold_commands(text: str) -> str:
    """Replace each sentence that commands the language model with a mark."""
    parts: list[str] = []
    position = 0
    after_mark = False
    for start, end in _sentences(text):
        if not _COMMANDS.search(" ".join(text[start:end].split())):
            parts.append(text[position:end])
            after_mark = False
        elif not after_mark:
            parts += [text[position:start], WITHHELD]
            after_mark = True
        position = end
    return "".join(parts) + text[position:]


def _sentences(text: str) -> Iterator[Span]:
    """Yield sentences without the space around them. A new line that is not a wrap ends one."""
    for start, end in split_sentences(text):
        breaks = [match.span() for match in _NEW_LINE.finditer(text, start, end)]
        starts = [start, *(after for _, after in breaks)]
        ends = [*(before for before, _ in breaks), end]
        for begin, stop in zip(starts, ends, strict=True):
            stop = begin + len(text[begin:stop].rstrip())
            begin = stop - len(text[begin:stop].lstrip())
            if begin < stop:
                yield begin, stop
