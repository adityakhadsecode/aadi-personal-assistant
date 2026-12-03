"""The spoken cursor: map "N samples of the reply were played" back to words.

Every TTS chunk is recorded with the playback segment it went into and where it
starts in that segment. When aadi-core reports a barge-in after ``played``
samples, chunks before that point were heard in full, the chunk under the
cursor was heard in part (words in proportion, rounded down: never claim more
than the user could have heard), and later chunks were never heard.

Only text after the last tool call counts: that is the reply message a
barge-in cuts (Hermes keeps the text before a tool call as its own message).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(slots=True)
class SpokenChunk:
    text: str
    segment: int
    start: int
    part: int
    samples: int = 0


class SpokenCursor:
    def __init__(self) -> None:
        self._chunks: list[SpokenChunk] = []
        self._part = 0
        self._segment_end: dict[int, int] = {}

    def boundary(self) -> None:
        """A tool call happened: earlier text is no longer part of the reply."""
        self._part += 1

    def begin(self, segment: int, text: str) -> SpokenChunk:
        """Start a chunk. Use ``text=""`` for speech that isn't part of the
        reply (the approval question)."""
        chunk = SpokenChunk(text=text, segment=segment, start=self._segment_end.get(segment, 0), part=self._part)
        self._chunks.append(chunk)
        return chunk

    def extend(self, chunk: SpokenChunk, samples: int) -> None:
        chunk.samples += samples
        self._segment_end[chunk.segment] = chunk.start + chunk.samples

    def heard(self, segment: int | None, played: int) -> str:
        """Reply text heard when ``segment`` was cut after ``played`` samples.
        ``segment=None``: nothing was playing, so every finished segment counts."""
        parts: list[str] = []
        for chunk in self._chunks:
            if chunk.part != self._part or not chunk.text:
                continue
            if segment is None or chunk.segment < segment:
                parts.append(chunk.text)
                continue
            if chunk.segment > segment or played <= chunk.start or chunk.samples == 0:
                continue
            fraction = min(1.0, (played - chunk.start) / chunk.samples)
            if fraction >= 1.0:
                parts.append(chunk.text)
            else:
                words = chunk.text.split()
                take = math.floor(len(words) * fraction)
                if take:
                    parts.append(" ".join(words[:take]))
        return " ".join(parts).strip()
