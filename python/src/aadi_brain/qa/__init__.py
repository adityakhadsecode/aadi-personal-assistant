"""End-to-end QA for the voice assistant.

* ``aadi-brain qa run``: scripted conversations through the real aadi-core
  (fake mic fed with Phonon-made user speech, virtual speaker recorded), real
  STT/TTS and the real agent; checks the answers, the barge-in and the latency.
* ``aadi-brain qa echo``: plays Aadi's voice through the real speakers with the
  real mic open and measures how much of it comes back (open-speaker echo).
* ``aadi-brain qa report``: summary of real voice sessions from
  ``logs/voice-metrics.jsonl``.
"""
