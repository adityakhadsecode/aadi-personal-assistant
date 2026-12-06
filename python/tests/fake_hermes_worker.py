"""Stand-in for hermes_worker.py that speaks the same protocol, for bridge tests.

run "hi"      -> deltas "Hel", "lo", final
run "tool"    -> tool start/done, then "Done."
run "slow"    -> "one ", "two ", then waits for interrupt -> final(interrupted)
run "sleepy"  -> nothing for 0.6 s, then "Awake."
run "history" -> replies with the JSON of what it has recorded via "heard"
run "boom"    -> error event
run "danger"  -> asks approval for "rm -rf x", then "allowed" / "denied"
run "aadi TOOL {json}" -> asks the bridge to run Aadi's TOOL, replies "tool said: <result>"
"""

import json
import sys
import threading
import time

lock = threading.Lock()
heard_log: list[str] = []
interrupts: dict[str, threading.Event] = {}
approvals: dict[str, dict] = {}
results: dict[str, dict] = {}


def send(ev, **fields):
    with lock:
        sys.stdout.write(json.dumps({"ev": ev, **fields}) + "\n")
        sys.stdout.flush()


def run(turn_id, text):
    if text == "hi":
        send("delta", id=turn_id, text="Hel")
        send("delta", id=turn_id, text="lo")
        send("final", id=turn_id, text="Hello", interrupted=False, usage={"api_calls": 1})
    elif text == "tool":
        send("tool", id=turn_id, phase="start", name="terminal", args='{"command": "dir"}')
        send("tool", id=turn_id, phase="done", name="terminal", result="ok")
        send("delta", id=turn_id, text="Done.")
        send("final", id=turn_id, text="Done.", interrupted=False)
    elif text == "slow":
        stop = interrupts.setdefault(turn_id, threading.Event())
        send("delta", id=turn_id, text="one ")
        send("delta", id=turn_id, text="two ")
        stop.wait(10)
        send("final", id=turn_id, text="one two three", interrupted=stop.is_set())
    elif text == "sleepy":
        time.sleep(0.6)  # like a silent rate-limit wait inside Hermes
        send("delta", id=turn_id, text="Awake.")
        send("final", id=turn_id, text="Awake.", interrupted=False)
    elif text == "history":
        send("final", id=turn_id, text=json.dumps(heard_log), interrupted=False)
    elif text == "boom":
        send("error", id=turn_id, message="model exploded")
    elif text.startswith("aadi "):
        # One of Aadi's own tools: ask the bridge to run it, answer with its result.
        tool, _, args = text[5:].partition(" ")
        slot = results["c1"] = {"done": threading.Event(), "result": None}
        send("call", id=turn_id, req="c1", tool=tool, args=json.loads(args or "{}"))
        slot["done"].wait(10)
        send("final", id=turn_id, text=f"tool said: {slot['result']}", interrupted=False)
    elif text == "danger":
        slot = approvals["a1"] = {"done": threading.Event(), "allow": False}
        send("approve", id=turn_id, req="a1", command="rm -rf x", description="delete in root path")
        slot["done"].wait(10)
        send("final", id=turn_id, text="allowed" if slot["allow"] else "denied", interrupted=False)


send("ready", hermes_version="fake", model="fake-model", tools=["terminal"])
for raw in sys.stdin:
    msg = json.loads(raw)
    op = msg.get("op")
    if op == "run":
        threading.Thread(target=run, args=(msg["id"], msg["text"]), daemon=True).start()
    elif op == "interrupt":
        interrupts.setdefault(msg["id"], threading.Event()).set()
        for slot in approvals.values():
            slot["done"].set()
    elif op == "approval":
        slot = approvals.setdefault(msg["req"], {"done": threading.Event(), "allow": False})
        slot["allow"] = msg.get("allow") is True
        slot["done"].set()
    elif op == "result":
        slot = results.setdefault(msg["req"], {"done": threading.Event(), "result": None})
        slot["result"] = msg.get("result")
        slot["done"].set()
    elif op == "heard":
        time.sleep(0.05)
        heard_log.append(msg["text"])
    elif op == "shutdown":
        break
