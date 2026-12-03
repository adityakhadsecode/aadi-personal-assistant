import pytest

from aadi_brain.core.context import INTERRUPT_MARK, Conversation


def roles(convo):
    return [(m.role, m.content) for m in convo.messages()]


def test_full_reply_is_kept():
    c = Conversation("sys", max_turns=5)
    c.add_user("hi")
    c.add_assistant("Hello there.")
    assert roles(c) == [("system", "sys"), ("user", "hi"), ("assistant", "Hello there.")]


def test_interrupted_reply_keeps_only_heard_prefix_with_mark():
    c = Conversation("sys", max_turns=5)
    c.add_user("list my files")
    c.add_assistant("I found three Python files in your ", interrupted=True)
    c.add_user("just the newest one")
    msgs = roles(c)
    assert msgs[2] == ("assistant", f"I found three Python files in your{INTERRUPT_MARK}")
    assert msgs[3] == ("user", "just the newest one")
    assert c.turns[0].interrupted is True


def test_interrupt_before_anything_heard_drops_assistant_turn():
    c = Conversation("sys", max_turns=5)
    c.add_user("what's the time")
    c.add_assistant("", interrupted=True)
    c.add_user("never mind")
    assert roles(c) == [("system", "sys"), ("user", "what's the time"), ("user", "never mind")]


def test_history_is_trimmed_to_max_turns():
    c = Conversation("sys", max_turns=2)
    for i in range(4):
        c.add_user(f"q{i}")
        c.add_assistant(f"a{i}")
    assert roles(c) == [("system", "sys"), ("user", "q2"), ("assistant", "a2"), ("user", "q3"), ("assistant", "a3")]


def test_assistant_without_pending_user_turn_is_an_error():
    c = Conversation("sys", max_turns=2)
    with pytest.raises(RuntimeError):
        c.add_assistant("hello")
    c.add_user("hi")
    c.add_assistant("hello")
    with pytest.raises(RuntimeError):
        c.add_assistant("again")


def test_reset_and_empty_user_text():
    c = Conversation("sys", max_turns=2)
    with pytest.raises(ValueError):
        c.add_user("   ")
    c.add_user("hi")
    c.reset()
    assert roles(c) == [("system", "sys")]
