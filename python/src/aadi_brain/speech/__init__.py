"""Local speech: Parakeet STT, Phonon TTS and the text chunker between the LLM and TTS.

Model packages (``ptts``, ``onnx_asr``) are imported lazily inside the classes so
the rest of aadi-brain (doctor, text chat) starts without loading them.
"""


class SpeechError(Exception):
    """A speech model could not be loaded or run."""
