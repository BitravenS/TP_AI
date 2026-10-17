"""Structured interface (Block 1): JSON scenarios + command line + a small interactive shell.

Everything entered here is converted to the internal ``Environment`` and then to Knowledge-Base facts."""
from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from .agent import EmergencyAgent, Trace
from .environment import Environment

SCEN_DIR = Path(__file__).resolve().parent.parent / "scenarios"


def load(path: str):
    p = Path(path)
    if not p.exists():
        p = SCEN_DIR / (path if path.endswith(".json") else path + ".json")
    spec = json.loads(p.read_text())
    return spec, Environment.from_dict(spec)


def cmd_run(a) -> None:
    spec, env = load(a.scenario)
    agent = EmergencyAgent(env, trace=Trace(echo=True))
    print(f"Scenario: {spec.get('name')} — {spec.get('description', '')}\n\nInitial environment:\n{env.summary()}")
    agent.run(spec.get("events", []))


def cmd_query(a) -> None:
    spec, env = load(a.scenario)
    agent = EmergencyAgent(env, trace=Trace(echo=False))
    agent.deliberate("query")
    agent.trace.lines.clear()
    agent.trace.echo = True
    agent.ask(a.query)


def parse_kv(tokens):
    out = {}
    for t in tokens:
        k, v = t.split("=", 1)
        out[k] = v
    return out


def cmd_repl(a) -> None:
    env = Environment.from_dict({"resources": {"doctors": [{"id": "D1", "specialty": "Cardiology"}, {"id": "D2", "specialty": "General"}],
                                               "nurses": [{"id": "N1"}, {"id": "N2"}],
                                               "beds": [{"id": "ICU1", "type": "ICU"}, {"id": "ER1", "type": "ER"}, {"id": "ER2", "type": "ER"}, {"id": "EX1", "type": "EXAM"}],
                                               "equipment": [{"id": "MON1", "location": "ICU1"}]}, "patients": []})
    if a.scenario:
        _, env = load(a.scenario)
    agent = EmergencyAgent(env, trace=Trace(echo=True))
    print("Commands: patient ID age=.. hr=.. sbp=.. spo2=.. temp=.. [rr=..] [symptoms=A,B] | vitals ID k=v.. | down RID | up RID |\n"
          "          think | step [n] | run | ask Pred(args) | state | quit")
    for line in iter(lambda: input("agent> ") if sys.stdin.isatty() else sys.stdin.readline(), None):
        if not line:
            break
        try:
            tok = shlex.split(line)
            if not tok:
                continue
            c, rest = tok[0], tok[1:]
            if c in ("quit", "exit"):
                break
            elif c == "patient":
                kv = parse_kv(rest[1:])
                spec = dict(id=rest[0], age=int(kv["age"]), hr=float(kv["hr"]), spo2=float(kv["spo2"]), temp=float(kv["temp"]),
                            rr=float(kv.get("rr", 16)), symptoms=[s for s in kv.get("symptoms", "").split(",") if s])
                if "sbp" in kv:
                    spec["sbp"] = float(kv["sbp"])
                else:
                    spec["bp"] = kv.get("bp", "Normal")
                env.add_patient(spec)
                agent.react() if agent.decision else agent.deliberate("new patient")
            elif c == "vitals":
                env.update_vitals(rest[0], **{k: (v if k == "bp" else float(v)) for k, v in parse_kv(rest[1:]).items()})
                agent.react()
            elif c in ("down", "up"):
                env.set_operational(rest[0], c == "up")
                agent.react()
            elif c == "think":
                agent.deliberate("manual request")
            elif c == "step":
                for _ in range(int(rest[0]) if rest else 1):
                    agent.execute_next()
            elif c == "run":
                agent.run()
            elif c == "ask":
                agent.ask(" ".join(rest))
            elif c == "state":
                print(env.summary())
            else:
                print("unknown command")
        except Exception as e:  # keep the shell alive
            print(f"error: {e}")


def cmd_train(a) -> None:
    import runpy
    runpy.run_path(str(Path(__file__).resolve().parent.parent / "scripts" / "train_models.py"), run_name="__main__")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="hospital_agent", description="Integrated AI agent for emergency management (educational simulation)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a JSON scenario end to end (including its dynamic events)")
    r.add_argument("scenario")
    r.set_defaults(fn=cmd_run)
    q = sub.add_parser("query", help="reason about a scenario and answer a query by resolution refutation")
    q.add_argument("scenario")
    q.add_argument("query")
    q.set_defaults(fn=cmd_query)
    s = sub.add_parser("repl", help="interactive shell")
    s.add_argument("scenario", nargs="?")
    s.set_defaults(fn=cmd_repl)
    t = sub.add_parser("train", help="re-train and evaluate the ML and DL models")
    t.set_defaults(fn=cmd_train)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
