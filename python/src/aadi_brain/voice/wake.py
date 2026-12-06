"""Wake word matching on transcripts.

Wake word mode keeps the mic open but only answers utterances that name Aadi:
"Hey Aadi, what time is it?" or "What time is it, Aadi?". Parakeet spells the
name several ways ("Adi", "Aadi", "Addy", "Addie", "Aadhi", "Audie"), so words
are compared after a rough phonetic squeeze: no "h", a leading "au" read as "a",
"ie"/"y"/"ee" endings read as "i", doubled letters collapsed. "Eddie", "Andy",
"audio" or "add" stay different words. (The car brand "Audi" does match, at the
start or end of a sentence.)

Some voices make Parakeet spell the name as letters ("A D", "R D", "RD", "ID";
measured with Phonon voices, docs/progress.md Phase 6). Runs of capital letters
that sound like the name are read by their letter names: A, R and I as "a", D as
"di", E as "i".

And sometimes the name is lost entirely: "Hey Aadi." comes out as "Hey." A
greeting alone that lasted as long as a greeting plus a name (GREETING_NAME_MS
of speech, where a lone "hey" measured 320-544 ms and "Hey Aadi" 576-736 ms)
counts as the name alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Words people put before a name: "hey", "okay so", "yo bro".
_FILLERS = {
    "hey", "hi", "hello", "ok", "okay", "yo", "um", "uh", "so", "oh", "hay",
    "a", "and", "please", "bro", "brother", "buddy", "man", "dude", "listen",
}
_GREETINGS = {"hey", "hi", "hello", "ok", "okay", "yo", "hay"}
_LEADING_HESITATION = re.compile(r"^(?:uh+|um+|er+|hm+)\b[\s,.;:-]*", re.I)
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_EDGE = " \t,.;:!?-—"
# Capital letters Parakeet uses for the name, read by how they sound.
_LETTER_SOUNDS = {"A": "a", "R": "a", "I": "a", "D": "di", "E": "i"}
# Mixed-case abbreviations Parakeet writes for a trailing "Aadi" ("... Rd.").
_ABBREV_SOUNDS = {"Rd": "adi"}
# Extra phonetic spellings Parakeet produces for "Aadi" on Indian/casual accents.
_NAME_ALIASES: dict[str, set[str]] = {"adi": {"adi", "ali", "ardi", "arti"}}
# Command/question words that turn "Hey, are the <verb>..." into "Hey Aadi, <verb>...".
_REQUEST_STARTERS = {
    "open", "play", "search", "find", "show", "tell", "what", "what's", "whats",
    "who", "where", "when", "how", "can", "could", "set", "turn", "mute", "unmute",
    "pause", "stop", "close", "switch", "check", "read", "copy", "lock", "give",
}
# Speech (aadi-core's VAD count) a greeting needs to count as "greeting + name".
GREETING_NAME_MS = 560


def squeeze(word: str) -> str:
    """Rough phonetic form: "Aadhi", "Addie", "Addy", "Audie" and "Adi" all become "adi"."""
    w = word.lower().replace("h", "")
    if w.startswith("au"):
        w = "a" + w[2:]  # Parakeet hears a short "Aadi" as "Audie" now and then
    for ending in ("ie", "ee", "ey", "y"):
        if w.endswith(ending) and len(w) > len(ending):
            w = w[: -len(ending)] + "i"
            break
    return re.sub(r"(.)\1+", r"\1", w)


@dataclass(frozen=True, slots=True)
class _Token:
    text: str
    start: int
    end: int
    letters: bool  # capital letters read one by one ("A D", "RD")

    def sound(self) -> str:
        if self.text in _ABBREV_SOUNDS:
            return _ABBREV_SOUNDS[self.text]
        if self.letters:
            return squeeze("".join(_LETTER_SOUNDS[c] for c in self.text))
        return squeeze(self.text)


def _is_letters(word: str) -> bool:
    return len(word) <= 2 and all(c in _LETTER_SOUNDS for c in word)


def _tokens(text: str) -> list[_Token]:
    """Words, with runs of spelled capitals ("A D", "A.D.") joined into one."""
    out: list[_Token] = []
    for m in _WORD.finditer(text):
        word, letters = m.group(), _is_letters(m.group())
        prev = out[-1] if out else None
        if letters and prev and prev.letters and len(prev.text) + len(word) <= 3 and not text[prev.end : m.start()].strip(" ."):
            out[-1] = _Token(prev.text + word, prev.start, m.end(), True)
        else:
            out.append(_Token(word, m.start(), m.end(), letters))
    return out


@dataclass(frozen=True, slots=True)
class WakeMatch:
    found: bool
    # The request without the wake word ("" when only the name was said).
    request: str = ""
    # True when the name itself wasn't in the transcript (a long greeting).
    guessed: bool = False


class WakeWord:
    def __init__(self, phrase: str) -> None:
        words = _WORD.findall(phrase)
        if not words:
            raise ValueError("the wake word is empty")
        self.phrase = phrase
        self.name = squeeze(words[-1])
        self.names = _NAME_ALIASES.get(self.name, {self.name})
        # Extra words of the configured phrase ("hey") are optional fillers.
        self.fillers = _FILLERS | {w.lower() for w in words[:-1]}
        self.greetings = _GREETINGS | {w.lower() for w in words[:-1]}

    def _is_name(self, token: _Token) -> bool:
        return token.sound() in self.names

    def match(self, text: str, *, speech_ms: int | None = None) -> WakeMatch:
        words = _tokens(text)
        if not words:
            return WakeMatch(False)
        # "Hey Aadi, ..." / "Yo bro Aadi ...": the name after at most three fillers.
        for i, word in enumerate(words[:4]):
            if self._is_name(word):
                if all(w.text.lower() in self.fillers for w in words[:i]):
                    return WakeMatch(True, _tidy(text[word.end :]))
                break
        # "..., Aadi?": the name as the last word.
        last = words[-1]
        if len(words) > 1 and self._is_name(last):
            return WakeMatch(True, _tidy(text[: last.start] + text[last.end :]))
        # "Hey, are the open repositories...": Parakeet sometimes splits "/ɑːdi/"
        # into "are the" right before a command verb.
        if (
            self.name == "adi"
            and len(words) >= 4
            and words[0].text.lower() in self.greetings
            and [w.text.lower() for w in words[1:3]] == ["are", "the"]
            and words[3].text.lower() in _REQUEST_STARTERS
        ):
            return WakeMatch(True, _tidy(text[words[2].end :]))
        # "Hey A.": Parakeet sometimes clips a lone name. A greeting plus the
        # start of the name and nothing else counts as the name alone (a wrong
        # guess costs only a tone and a few seconds of listening).
        if len(words) == 2 and words[0].text.lower() in self.greetings:
            stem = words[1].sound()
            if stem and self.name.startswith(stem):
                return WakeMatch(True, "")
        # "Hey." that took as long to say as "Hey Aadi.": the name got lost.
        if (
            len(words) == 1
            and words[0].text.lower() in self.greetings
            and speech_ms is not None
            and speech_ms >= GREETING_NAME_MS
        ):
            return WakeMatch(True, "", guessed=True)
        return WakeMatch(False)


def _tidy(text: str) -> str:
    """Trim the commas and spaces left where the name was; keep a final "?"."""
    end = "?" if text.rstrip().endswith("?") else ""
    core = _LEADING_HESITATION.sub("", text.strip(_EDGE)).strip(_EDGE)
    if not core:
        return ""
    core = core[0].upper() + core[1:]
    if end and not core.endswith("?"):
        core += end
    return core
