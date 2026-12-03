"""Split streamed LLM text into pieces worth sending to TTS.

Speech should start as soon as there is a natural place to pause, but every
piece is synthesized on its own, so pieces that are too short sound choppy.
The rules:

* the first piece goes out at the first clause break (, ; : dash) once it has
  ``first_min_chars``, so audio starts early;
* later pieces go out at sentence ends (. ! ? or a new line), or at a clause
  break once they reach ``min_chars``;
* nothing grows past ``max_chars``: it is cut at the last space;
* markdown is removed (it would be read out) and dashes, including the
  interrupt mark, become commas so they still sound like a pause.
"""

from __future__ import annotations

import re

from ..core.context import INTERRUPT_MARK

_ABBREVIATIONS = frozenset(
    "mr mrs ms dr prof sr jr st vs etc approx dept est fig no vol inc ltd co e.g i.e a.m p.m u.s".split()
)

# A boundary candidate: the punctuation plus the whitespace after it.
_SENTENCE_END = re.compile(r"(?:\.{3}|…|[.!?])+[\"')\]]*\s+")
_CLAUSE_END = re.compile(r"(?:[,;:]|\s[-–—])\s+")

_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_MARKS = re.compile(r"(\*\*|__|\*|`+|~~)")
_LINE_PREFIX = re.compile(r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s*)", re.MULTILINE)
_SPACES = re.compile(r"\s+")
_DASH = re.compile(r"\s*(?:%s|\s[-–]\s)\s*" % INTERRUPT_MARK)
_COMMAS = re.compile(r"\s*,(?:\s*,)+")


def clean_for_speech(text: str) -> str:
    """Drop markdown, turn dashes into commas, collapse whitespace."""
    text = _MD_LINK.sub(r"\1", text)
    text = _LINE_PREFIX.sub("", text)
    text = _MD_MARKS.sub("", text)
    text = _DASH.sub(", ", text)
    text = _COMMAS.sub(",", text)
    # A trailing comma stays: it tells the TTS more is coming.
    return _SPACES.sub(" ", text).lstrip(" ,").rstrip()


def _speakable(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


class SpeechChunker:
    def __init__(self, *, first_min_chars: int = 10, min_chars: int = 60, max_chars: int = 220) -> None:
        self.first_min_chars = first_min_chars
        self.min_chars = min_chars
        self.max_chars = max_chars
        self._buffer = ""
        self._emitted = 0

    def feed(self, delta: str) -> list[str]:
        """Add streamed text; return the pieces that are ready to speak."""
        self._buffer += delta
        pieces: list[str] = []
        while True:
            # Leading whitespace never matters to a piece, and a leading newline
            # would hide the next real line break from the newline rule.
            self._buffer = self._buffer.lstrip()
            cut = self._find_cut()
            if cut is None:
                break
            piece, self._buffer = self._buffer[:cut], self._buffer[cut:]
            self._emit(piece, pieces)
        return pieces

    def flush(self) -> list[str]:
        """End of the reply: whatever is left."""
        pieces: list[str] = []
        piece, self._buffer = self._buffer, ""
        self._emit(piece, pieces)
        return pieces

    def reset(self) -> None:
        self._buffer = ""
        self._emitted = 0

    # -----------------------------------------------------------------------

    def _emit(self, piece: str, pieces: list[str]) -> None:
        text = clean_for_speech(piece)
        if _speakable(text):
            pieces.append(text)
            self._emitted += 1

    def _find_cut(self) -> int | None:
        buf = self._buffer
        newline = buf.find("\n")
        if newline != -1 and _speakable(buf[:newline]):
            return newline + 1
        for match in _SENTENCE_END.finditer(buf):
            if not self._is_abbreviation(buf, match.start()):
                return match.end()
        minimum = self.first_min_chars if self._emitted == 0 else self.min_chars
        clause = None
        for match in _CLAUSE_END.finditer(buf):
            if match.start() + 1 >= minimum:  # piece length, punctuation included
                clause = match.end()
                break
        if clause is not None:
            return clause
        if len(buf) > self.max_chars:
            space = buf.rfind(" ", 0, self.max_chars)
            return space + 1 if space > 0 else self.max_chars
        return None

    @staticmethod
    def _is_abbreviation(buf: str, dot: int) -> bool:
        """True if the '.' at ``dot`` ends an abbreviation or a single initial."""
        if buf[dot] != ".":
            return False
        start = dot
        while start > 0 and (buf[start - 1].isalpha() or buf[start - 1] == "."):
            start -= 1
        word = buf[start:dot].lower()
        return word in _ABBREVIATIONS or (len(word) == 1 and word.isalpha() and buf[start].isupper())
