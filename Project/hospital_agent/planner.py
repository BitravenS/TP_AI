"""Block 5 — STRIPS-style planning: turn the allocation chosen by Search into an ordered, valid action sequence.

Search decides *which* resources go to which patient (a configuration); the planner decides *in which order*
actions must be executed so that every precondition holds when the action is applied.  Action schemas have
variables; they are grounded by unifying their preconditions with the current state (same unifier as Block 2).
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from .logic import Atom, KnowledgeBase, Var, parse_atom, subst_atom
from .search import PRIORITY_RANK, SearchResult


@dataclass(frozen=True)
class Schema:
    name: str
    params: Tuple[str, ...]
    pre: Tuple[Atom, ...]
    add: Tuple[Atom, ...]
    delete: Tuple[Atom, ...]


def _s(name, params, pre, add, delete=()):
    P = lambda xs: tuple(parse_atom(x) for x in xs)
    return Schema(name, tuple(params), P(pre), P(add), P(delete))


# Variables: p patient, d doctor, n nurse, b bed/room.  `Allocated*` facts restrict the domain to the Search result.
SCHEMAS = [
    _s("AssignDoctor", "pd", ["PatientWaiting(p)", "Available(d)", "AllocDoctor(p,d)", "Qualified(d,p)"],
       ["DoctorAssigned(p,d)"], ["Available(d)"]),
    _s("AssignGeneralistCover", "pd", ["PatientWaiting(p)", "Available(d)", "AllocDoctor(p,d)", "CoverAvailable(d,p)"],
       ["DoctorAssigned(p,d)"], ["Available(d)"]),
    _s("AssignNurse", "pn", ["PatientWaiting(p)", "Available(n)", "AllocNurse(p,n)"],
       ["NurseAssigned(p,n)"], ["Available(n)"]),
    _s("ReserveICUBed", "pb", ["CriticalRisk(p)", "PatientWaiting(p)", "Available(b)", "Type(b,ICU)", "AllocBed(p,b)"],
       ["Reserved(p,b)", "PatientAssignedToICU(p)"], ["Available(b)"]),
    _s("ReserveERBed", "pb", ["PatientWaiting(p)", "Available(b)", "Type(b,ER)", "AllocBed(p,b)"],
       ["Reserved(p,b)"], ["Available(b)"]),
    _s("ReserveExamRoom", "pb", ["PatientWaiting(p)", "Available(b)", "Type(b,EXAM)", "AllocBed(p,b)"],
       ["Reserved(p,b)"], ["Available(b)"]),
    _s("UrgentEvaluation", "pd", ["DoctorAssigned(p,d)", "RequiresUrgentEvaluation(p)"],
       ["Evaluated(p)", "UrgentlyEvaluated(p)"]),
    _s("RoutineEvaluation", "pd", ["DoctorAssigned(p,d)"], ["Evaluated(p)"]),
    _s("NurseTriage", "pn", ["NurseAssigned(p,n)"], ["Evaluated(p)"]),
    _s("TransferPatient", "pb", ["Reserved(p,b)", "Evaluated(p)"], ["InBed(p,b)"], ["PatientWaiting(p)"]),
    _s("StartMonitoring", "pb", ["InBed(p,b)", "HasMonitor(b)"], ["Monitored(p)"]),
    _s("Reevaluate", "pd", ["Monitored(p)", "DoctorAssigned(p,d)"], ["Reevaluated(p)"]),
]
DYNAMIC = {a.pred for s in SCHEMAS for a in s.add + s.delete} | {"PatientWaiting", "Available"}


@dataclass(frozen=True)
class GroundAction:
    name: str
    args: Tuple[str, ...]
    pre: Tuple[Atom, ...]
    add: Tuple[Atom, ...]
    delete: Tuple[Atom, ...]

    def __str__(self) -> str:
        return f"{self.name}({','.join(self.args)})"

    @property
    def patient(self) -> str:
        return self.args[0]


def applicable_actions(state: FrozenSet[Atom], static_idx: Dict[str, List[Atom]]) -> List[GroundAction]:
    idx = {k: list(v) for k, v in static_idx.items()}
    for a in state:
        idx.setdefault(a.pred, []).append(a)
    out = []
    for sc in SCHEMAS:
        for s, _ in KnowledgeBase.match(sc.pre, idx, {}):
            args = tuple(str(s[Var(v)]) for v in sc.params)
            out.append(GroundAction(sc.name, args, tuple(subst_atom(a, s) for a in sc.pre),
                                    tuple(subst_atom(a, s) for a in sc.add), tuple(subst_atom(a, s) for a in sc.delete)))
    return out


def alloc_facts(result: SearchResult) -> Set[Atom]:
    """The configuration chosen by Search, as static constraints restricting which ground actions the planner may use."""
    out: Set[Atom] = set()
    for pid, a in result.assignments.items():
        if a.quality == "deferred":
            continue
        out.add(Atom("AllocBed", (pid, a.bed)))
        if a.doctor:
            out.add(Atom("AllocDoctor", (pid, a.doctor)))
        if a.nurse:
            out.add(Atom("AllocNurse", (pid, a.nurse)))
    return out


def goal_for(result: SearchResult, needs_urgent: Set[str], env_evaluated: Set[str]) -> Set[Atom]:
    """Goal literals implied by the allocation (each plan action adds at most one of them -> goal-count is admissible)."""
    G: Set[Atom] = set()
    for pid, a in result.assignments.items():
        if a.quality == "deferred":
            continue
        if a.doctor:
            G.add(Atom("DoctorAssigned", (pid, a.doctor)))
        if a.nurse:
            G.add(Atom("NurseAssigned", (pid, a.nurse)))
        G.add(Atom("Reserved", (pid, a.bed)))
        G.add(Atom("UrgentlyEvaluated", (pid,)) if pid in needs_urgent else Atom("Evaluated", (pid,)))
        G.add(Atom("InBed", (pid, a.bed)))
        if a.bed_class == "ICU":
            G.add(Atom("Monitored", (pid,)))
            if a.doctor:
                G.add(Atom("Reevaluated", (pid,)))
    return G


@dataclass
class Plan:
    actions: List[GroundAction]
    expanded: int
    goal: Set[Atom]
    found: bool = True

    def __str__(self) -> str:
        return "\n".join(f"  {i + 1:>2}. {a}" for i, a in enumerate(self.actions)) or "  (empty plan: nothing to do)"


def make_plan(facts: Iterable[Atom], result: SearchResult, priorities: Dict[str, str], goal: Set[Atom]) -> Plan:
    """Forward A* (goal-count heuristic) over the STRIPS state, then list-schedule by patient priority."""
    facts = set(facts)
    alloc = alloc_facts(result)
    # the patients being planned are exactly those in the allocation; others' dynamic literals are irrelevant
    planned = {pid for pid, a in result.assignments.items() if a.quality != "deferred"}
    static = [f for f in facts if f.pred not in DYNAMIC] + list(alloc)
    static_idx = KnowledgeBase.index(static)
    init = frozenset(f for f in facts if f.pred in DYNAMIC and (not f.args or f.args[0] in planned or f.pred == "Available"))
    if goal <= init:
        return Plan([], 0, goal)
    tick = itertools.count()
    h = lambda st: len(goal - st)
    frontier = [(h(init), next(tick), 0, init, None)]
    seen = {init: 0}
    expanded = 0
    while frontier:
        _, _, g, st, node = heapq.heappop(frontier)
        if goal <= st:
            seq = []
            while node:
                seq.append(node[0])
                node = node[1]
            seq.reverse()
            return Plan(schedule_by_priority(seq, init, static_idx, priorities), expanded, goal)
        if g > seen.get(st, 1e9):
            continue
        expanded += 1
        for act in applicable_actions(st, static_idx):
            ns = frozenset((st - set(act.delete)) | set(act.add))
            if ns == st or seen.get(ns, 1e9) <= g + 1:
                continue
            seen[ns] = g + 1
            heapq.heappush(frontier, (g + 1 + h(ns), -next(tick), g + 1, ns, (act, node)))
    return Plan([], expanded, goal, found=False)


def schedule_by_priority(actions: List[GroundAction], init: FrozenSet[Atom], static_idx, priorities: Dict[str, str]) -> List[GroundAction]:
    """Reorder a valid plan so that higher-priority patients' actions come first, keeping validity (list scheduling)."""
    remaining = list(actions)
    state = set(init)
    static = {a for v in static_idx.values() for a in v}
    out = []
    order = {sc.name: i for i, sc in enumerate(SCHEMAS)}
    key = lambda a: (-PRIORITY_RANK.get(priorities.get(a.patient, "Medium"), 1), a.patient, order[a.name])
    while remaining:
        ready = [a for a in remaining if all(p in state or p in static for p in a.pre)]
        nxt = min(ready, key=key)
        out.append(nxt)
        remaining.remove(nxt)
        state = (state - set(nxt.delete)) | set(nxt.add)
    return out


def validate_plan(facts: Iterable[Atom], actions: List[GroundAction], goal: Set[Atom] = frozenset()) -> Tuple[bool, List[str]]:
    """Independent validator: simulate the plan on the facts; report the first violated precondition and unmet goals."""
    state = set(facts)
    msgs = []
    for i, a in enumerate(actions, 1):
        missing = [p for p in a.pre if p not in state]
        if missing:
            msgs.append(f"step {i} {a}: precondition(s) not satisfied: {', '.join(map(str, missing))}")
            return False, msgs
        state = (state - set(a.delete)) | set(a.add)
    unmet = [g for g in goal if g not in state]
    if unmet:
        msgs.append("goal not reached: " + ", ".join(map(str, unmet)))
        return False, msgs
    return True, ["all preconditions hold at execution time; goal reached"]


def causal_links(facts: Iterable[Atom], actions: List[GroundAction]) -> List[str]:
    """For each step list which earlier step (or the initial state) established each precondition."""
    producer: Dict[Atom, str] = {f: "initial state" for f in facts}
    lines = []
    for i, a in enumerate(actions, 1):
        deps = sorted({producer[p] for p in a.pre if p in producer and producer[p] != "initial state"})
        lines.append(f"  {i:>2}. {a}  <- needs {', '.join(deps) if deps else 'only the initial state'}")
        for d in a.delete:
            producer.pop(d, None)
        for ad in a.add:
            producer[ad] = f"step {i}"
    return lines
