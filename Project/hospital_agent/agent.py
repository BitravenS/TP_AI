"""Block 6 — the integrated intelligent agent (sense → learn → reason → search → plan → act → re-consider)."""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .dl_model import RiskDL
from .environment import Environment
from .logic import A, Atom, KnowledgeBase, parse_atom, resolution_prove
from .ml_model import RiskML
from .planner import GroundAction, Plan, alloc_facts, causal_links, goal_for, make_plan, validate_plan
from .rules import default_rules
from .search import AllocationProblem, SearchResult, extract_needs, solve

SHOWN_PREDICATES = ["HighRisk", "MLHighRisk", "CriticalRisk", "RequiresUrgentEvaluation", "RequiresICU", "RequiresEmergencyBed",
                    "RequiresExamRoom", "RequiresDoctor", "RequiresNurse", "RequiresSpecialist"]
PLAIN_PREDICATES = {"RequiresDoctor", "RequiresNurse", "RequiresSpecialist", "RequiresExamRoom", "RequiresEmergencyBed"}   # one-line, no proof tree
CARRIED_PREDICATES = {"CriticalRisk", "RequiresUrgentEvaluation", "Qualified", "CoverAvailable", "RequiresICU"}          # reasoning results the planner reads


class Trace:
    """Collects (and optionally prints) the narrative of what the agent does."""

    def __init__(self, echo: bool = False):
        self.lines: List[str] = []
        self.echo = echo

    def section(self, title: str) -> None:
        self.line(f"\n=== {title} ===")

    def line(self, text: str = "") -> None:
        self.lines.append(text)
        if self.echo:
            print(text)

    def block(self, lines, indent: str = "") -> None:
        for l in lines:
            self.line(indent + l)

    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass
class Decision:
    reason: str
    env_version: int
    needs: list
    results: Dict[str, SearchResult]
    chosen: SearchResult
    plan: Plan
    valid: bool
    facts: List[Atom] = field(default_factory=list)

    @property
    def signature(self) -> tuple:
        """Comparable summary of the allocation (used to report what a re-plan changed)."""
        return tuple(sorted((pid, a.bed, a.doctor, a.nurse, a.quality) for pid, a in self.chosen.assignments.items()))


def apply_action(env: Environment, act: GroundAction) -> None:
    """Execute a (validated) action on the simulated hospital: this is the agent's actuator."""
    p = env.patients[act.patient]
    n, a = act.name, act.args
    if n in ("AssignDoctor", "AssignGeneralistCover"):
        p.doctor = a[1]
        env.resources[a[1]].holder = p.id
    elif n == "AssignNurse":
        p.nurse = a[1]
        env.resources[a[1]].holder = p.id
    elif n in ("ReserveICUBed", "ReserveERBed", "ReserveExamRoom"):
        p.bed = a[1]
        env.resources[a[1]].holder = p.id
    elif n == "UrgentEvaluation":
        p.evaluated = p.urgently_evaluated = True
    elif n in ("RoutineEvaluation", "NurseTriage"):
        p.evaluated = True
    elif n == "TransferPatient":
        p.in_bed = True
    elif n == "StartMonitoring":
        p.monitored = True
    elif n == "Reevaluate":
        p.reevaluated = True
    else:
        raise ValueError(f"unknown action {n}")


class EmergencyAgent:
    def __init__(self, env: Environment, ml: Optional[RiskML] = None, dl: Optional[RiskDL] = None, trace: Optional[Trace] = None):
        self.env = env
        self.ml = ml or RiskML.load()
        self.dl = dl or RiskDL.load()
        self.trace = trace or Trace()
        self.kb = KnowledgeBase(default_rules())
        self.evidence: Dict[str, Dict[str, Any]] = {}
        self.decision: Optional[Decision] = None
        self.executed: List[str] = []
        self.replans = 0

    # ------------------------------------------------------------------ learning evidence
    def _refresh_evidence(self) -> None:
        for p in self.env.patients.values():
            ev = self.evidence.get(p.id)
            if ev and ev["version"] == p.vitals_version:
                continue  # vitals unchanged since the last prediction
            ml, dl = self.ml.predict(p), self.dl.predict(p)
            self.evidence[p.id] = dict(version=p.vitals_version, ml=ml, dl=dl)
            self.trace.line(f"  {p.id}: ML  -> {ml[0]} (p={ml[1]:.2f})   [current structured state]")
            self.trace.line(f"  {p.id}: DL  -> " + (f"{dl[0]} (p={dl[1]:.2f})   [GRU over the last {self.dl.MIN_READINGS} readings]" if dl
                                                  else f"not run (only {len(p.readings())} readings, {self.dl.MIN_READINGS} needed)"))

    def severity(self, pid: str) -> float:
        """Expected risk level in [0,1] from the class probabilities; the larger of the ML and DL estimates."""
        ev = self.evidence[pid]
        expected = lambda pr: sum(i * x for i, x in enumerate(pr)) / 3.0
        return max(expected(ev["ml"][2]), expected(ev["dl"][2]) if ev["dl"] else 0.0)

    # ------------------------------------------------------------------ knowledge base
    def rebuild_kb(self) -> None:
        """New KB = perception facts + current ML/DL evidence, then forward chaining to a fixpoint."""
        self.kb = KnowledgeBase(default_rules())
        self.kb.tell_all(self.env.to_facts(), "env")
        for pid, ev in self.evidence.items():
            if pid in self.env.patients:
                self.kb.tell(A("ML_Risk", pid, ev["ml"][0], round(ev["ml"][1], 2)), "ML")
                if ev["dl"]:
                    self.kb.tell(A("DL_Risk", pid, ev["dl"][0], round(ev["dl"][1], 2)), "DL")
        self.kb.saturate()

    def _update_kb(self) -> None:
        """Rebuild the KB and report what is new / retracted compared with the previous cycle."""
        t, kb = self.trace, self.kb
        prev_base, prev_derived = set(kb.base), set(kb.derived)
        self.rebuild_kb()
        kb = self.kb
        t.line(f"  KB: {len(kb.base)} base facts (env + ML/DL), {len(kb.rules)} rules, {len(kb.derived)} derived facts")
        for f, src in kb.base.items():
            if src in ("ML", "DL") and f not in prev_base:
                t.line(f"  new fact from {src}: {f}")
        for f in sorted((f for f in prev_base if f.pred in ("ML_Risk", "DL_Risk") and f not in kb.base), key=str):
            t.line(f"  retracted (outdated evidence): {f}")
        for f in sorted((f for f in prev_derived if f.pred in SHOWN_PREDICATES and f not in kb.derived), key=str):
            t.line(f"  retracted (no longer derivable): {f}")
        unchanged = 0
        for pred in SHOWN_PREDICATES:
            for f in sorted((f for f in kb.derived if f.pred == pred), key=str):
                if f in prev_derived:
                    unchanged += 1
                elif pred in PLAIN_PREDICATES:
                    t.line(f"  derived: {f}")
                else:
                    t.block(kb.explain(f), "  ")
        if unchanged:
            t.line(f"  ({unchanged} earlier conclusions are unchanged and not repeated)")

    def ask(self, query: str) -> bool:
        """Answer a ground query by *resolution refutation* and print the trace."""
        res = resolution_prove(self.kb, parse_atom(query))
        self.trace.line(res.trace())
        return res.entailed

    # ------------------------------------------------------------------ the deliberation cycle
    def deliberate(self, reason: str) -> Decision:
        """One full pass: evidence -> KB + reasoning -> requirements -> search -> plan -> validation."""
        t, env = self.trace, self.env
        t.section(f"DELIBERATION — {reason}")
        released = env.release_uncommitted()
        if released:
            t.line(f"Rollback: reservations of not-yet-transferred patients {released} are cancelled (their resources return to the pool).")
        t.line("\n[1] Learning evidence (Block 3)")
        self._refresh_evidence()
        t.line("\n[2] Knowledge Base update and logical reasoning (Block 2)")
        self._update_kb()

        pids = [p.id for p in env.revisable_patients()]
        needs = extract_needs(self.kb, env, {pid: self.severity(pid) for pid in pids}, pids)
        t.line("[3] Requirements passed to Search")
        for n in needs:
            t.line(f"  {n.pid}: priority {n.priority} (severity {n.severity:.2f}), bed class {n.bed}, doctor {'yes, qualified=' + str(list(n.qualified)) if n.doctor else 'no'}, "
                   f"nurse {'yes' if n.nurse else 'no'}")
        free = lambda kind, sub=None: len(env.free(kind, sub))
        t.line(f"  free resources: ICU beds {free('bed', 'ICU')}, ER beds {free('bed', 'ER')}, exam rooms {free('bed', 'EXAM')}, "
               f"doctors {free('doctor')}, nurses {free('nurse')}")

        t.line("\n[4] Resource-allocation search (Block 4)")
        problem = AllocationProblem(env, needs)
        results = {s: solve(problem, s) for s in ("ucs", "astar", "fcfs")}
        t.line(f"  {'strategy':<8}{'cost':>9}{'expanded':>10}{'generated':>11}{'time(ms)':>10}")
        for s, r in results.items():
            t.line(f"  {s:<8}{r.cost:>9.2f}{r.expanded:>10}{r.generated:>11}{r.seconds * 1000:>10.2f}")
        chosen = results["astar"]
        t.line("  Selected allocation (A*):")
        t.block(chosen.describe(), "    ")

        t.line("\n[5] Planning (Block 5)")
        facts = self.kb.all_facts
        goal = goal_for(chosen, {f.args[0] for f in facts if f.pred == "RequiresUrgentEvaluation"})
        plan = make_plan(facts, chosen, {n.pid: n.priority for n in needs}, goal)
        with_alloc = facts + list(alloc_facts(chosen))
        ok, msgs = validate_plan(with_alloc, plan.actions, goal) if plan.found else (False, ["no plan found"])
        t.line(f"  planner expanded {plan.expanded} states; plan found: {plan.found}; validation: {msgs[0]}")
        t.line(str(plan))
        if plan.actions:
            t.line("  Causal structure:")
            t.block(causal_links(with_alloc, plan.actions))

        prev, self.decision = self.decision, Decision(reason, env.version, needs, results, chosen, plan, ok, facts)
        if prev is not None:
            self._report_changes(prev)
        return self.decision

    def _report_changes(self, prev: Decision) -> None:
        sig, old = self.decision.signature, {s[0]: s for s in prev.signature}
        self.trace.line("\n  Comparison with the previous decision: " + ("UNCHANGED" if prev.signature == sig else "CHANGED"))
        fmt = lambda x: "not present" if x is None else f"{x[4]}: bed {x[1] or '-'}, doctor {x[2] or '-'}, nurse {x[3] or '-'}"
        for s in sig:
            if old.get(s[0]) != s:
                self.trace.line(f"    {s[0]}: {fmt(old.get(s[0]))}   ->   {fmt(s)}")

    # ------------------------------------------------------------------ acting in a dynamic world
    def apply_event(self, ev: Dict[str, Any]) -> None:
        t, env = self.trace, self.env
        t.section(f"ENVIRONMENT EVENT: {ev.get('description', ev)}")
        if "new_patient" in ev:
            env.add_patient(ev["new_patient"])
        if "resource_down" in ev:
            env.set_operational(ev["resource_down"], False)
        if "resource_up" in ev:
            env.set_operational(ev["resource_up"], True)
        for pid, vit in (ev.get("vitals") or {}).items():
            env.update_vitals(pid, **vit)
        for line in env.log:
            t.line("  " + line)
        env.log.clear()

    def run(self, events: Optional[List[Dict[str, Any]]] = None, max_actions: int = 200) -> None:
        """Deliberate, then execute the plan one action at a time, reacting to scheduled events.

        An event is ``{"before": "<action pattern>"}`` (fires just before that action) or ``{"after_actions": n}``.
        """
        events = list(events or [])
        if self.decision is None or self.decision.env_version != self.env.version:
            self.deliberate("initial situation" if self.decision is None else "environment changed")
        for _ in range(max_actions):
            plan = self.decision.plan.actions
            nxt = plan[0] if plan else None
            due = [e for e in events if self._due(e, nxt, len(self.executed))]
            if not due and not plan and events:
                due = [events[0]]               # nothing left to do: fire the next pending event
            if due:
                for e in due:
                    events.remove(e)
                    self.apply_event(e)
                self.react()
            elif plan:
                self.execute_next()
            else:
                break
        self.trace.section("FINAL STATE")
        self.trace.line(self.env.summary())

    def execute_next(self) -> bool:
        """Execute the first action of the plan if its preconditions hold *now*; otherwise re-deliberate."""
        d = self.decision
        if d is None or not d.plan.actions:
            return False
        act = d.plan.actions[0]
        ok, msgs = validate_plan(self._current_facts(), [act])
        if not ok:
            self.trace.line(f"\n  !! precondition violated at execution time: {msgs[0]}")
            self.deliberate("plan step no longer executable")
            return True
        apply_action(self.env, act)
        d.plan.actions.pop(0)
        self.executed.append(str(act))
        self.trace.line(f"  executed #{len(self.executed)}: {act}")
        return True

    def _current_facts(self) -> List[Atom]:
        """Fresh symbolic view = current environment facts + the conclusions of the last reasoning cycle."""
        keep = [f for f in self.kb.all_facts if f.pred in CARRIED_PREDICATES]
        alloc = list(alloc_facts(self.decision.chosen)) if self.decision else []
        return self.env.to_facts() + keep + alloc

    @staticmethod
    def _due(ev: Dict[str, Any], nxt: Optional[GroundAction], n_done: int) -> bool:
        if "before" in ev:
            return nxt is not None and fnmatch.fnmatch(str(nxt), ev["before"])
        return n_done >= ev["after_actions"] if "after_actions" in ev else False

    def react(self) -> None:
        """Change detection (call after the environment changed): is the remaining plan still valid?  Either way, reconsider everything."""
        t = self.trace
        t.section("CHANGE DETECTION")
        t.line(f"  environment version {self.decision.env_version} -> {self.env.version}: the world changed after the decision was made")
        ok, msgs = validate_plan(self._current_facts(), self.decision.plan.actions)
        t.line("  remaining plan " + ("still executable on the new state, but the decision must be re-examined (new facts/patients)" if ok
                                      else f"is INVALID: {msgs[0]}"))
        self.replans += 1
        self.deliberate("re-planning after environment change")
