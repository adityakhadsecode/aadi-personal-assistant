from aadi_brain.speech.chunker import SpeechChunker, clean_for_speech


def run(deltas, **kw):
    """Feed deltas one by one; return (pieces in order, piece count before flush)."""
    chunker = SpeechChunker(**kw)
    pieces = []
    for d in deltas:
        pieces += chunker.feed(d)
    before_flush = len(pieces)
    pieces += chunker.flush()
    return pieces, before_flush


def chars(text):
    """Stream a string one character at a time, the worst case for boundaries."""
    return list(text)


def test_first_piece_goes_out_at_the_first_clause():
    pieces, _ = run(chars("Sure thing, I opened Notepad for you. It is on the left screen."))
    assert pieces == ["Sure thing,", "I opened Notepad for you.", "It is on the left screen."]


def test_short_first_clause_waits_for_more_text():
    pieces, _ = run(chars("Yes, I can do that. Done."))
    assert pieces[0] == "Yes, I can do that."


def test_later_clauses_wait_for_min_chars():
    text = "Okay, here it is: the file has three parts, a header, a body and a footer, all short."
    pieces, _ = run(chars(text), min_chars=60)
    assert pieces[0] == "Okay, here it is:"
    assert pieces[1] == "the file has three parts, a header, a body and a footer, all short."


def test_sentence_needs_following_space_so_decimals_and_end_wait():
    chunker = SpeechChunker()
    assert chunker.feed("It costs 3.5 dollars and weighs 2.") == []
    assert chunker.feed("5 kilos. Next") == ["It costs 3.5 dollars and weighs 2.5 kilos."]
    assert chunker.flush() == ["Next"]


def test_abbreviations_and_initials_do_not_end_sentences():
    pieces, _ = run(chars("Ask Dr. Rao about it, e.g. tomorrow at noon. J. K. Rowling wrote it. Bye."))
    assert pieces == ["Ask Dr. Rao about it,", "e.g. tomorrow at noon.", "J. K. Rowling wrote it.", "Bye."]


def test_newlines_split_and_markdown_is_removed():
    text = "\n\n**Here** are your files:\n- `notes.txt`\n- [report](http://x/y.pdf)\n1. done\n"
    pieces, _ = run(chars(text))
    assert pieces == ["Here are your files:", "notes.txt", "report", "done"]


def test_long_text_without_breaks_is_cut_at_a_space():
    word = "abcdefghij "
    pieces, before_flush = run([word * 30], max_chars=50)
    assert before_flush >= 1
    assert all(len(p) <= 50 for p in pieces)
    assert " ".join(pieces).split() == (word * 30).split()


def test_unspeakable_pieces_are_dropped_and_interrupt_mark_removed():
    pieces, _ = run(["... ", "!! ", "Okay — done. ", "— "])
    assert pieces == ["Okay, done."]
    assert clean_for_speech("I was saying—") == "I was saying,"
    assert clean_for_speech("Sure, — ok") == "Sure, ok"


def test_question_and_exclamation_and_ellipsis():
    pieces, _ = run(chars("Really? Yes! Well... maybe."))
    assert pieces == ["Really?", "Yes!", "Well...", "maybe."]


def test_reset_starts_over():
    chunker = SpeechChunker()
    chunker.feed("Half a sente")
    chunker.reset()
    # A sentence that has fully arrived goes out whole (first audio is just as
    # fast, and one piece sounds smoother than two).
    assert chunker.feed("Hello there, friend. ") == ["Hello there, friend."]
