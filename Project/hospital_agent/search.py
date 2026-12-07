"""Block 4 — resource allocation as state-space search (Uniform-Cost Search and A*, plus an FCFS baseline).

Problem formulation
-------------------
* **Input from reasoning (Block 2)**: per patient a ``Need`` — priority, bed class (ICU / ER / EXAM), whether a
  doctor / nurse is required, and the doctors the KB says are ``Qualified``.
* **State**: ``(i, usage)`` — the first ``i`` patients (taken in priority order) have been decided, ``usage``
  counts the resources consumed per class (ICU beds, ER beds, exam rooms, doctors per specialty, nurses).
  Resources of one class are interchangeable, which removes symmetric permutations; concrete ids are
  assigned after the search.
* **Actions**: ``Allocate(patient_i, bed_class, doctor_specialty, nurse)`` — a macro-action bundling
  ``AssignDoctor`` + ``AssignNurse`` + ``Reserve*Bed`` for one patient — or ``Defer(patient_i)``.
* **Transition**: increments the usage counters (a resource can never be used by two patients).
* **Goal test**: every patient has been decided (``i == n``).  Hard constraints (capacity, qualification) hold by
  construction; unmet *needs* (downgrades, deferrals) are penalised by the cost instead of being forbidden,
  so the agent always returns the best feasible compromise when the hospital is overloaded.
* **Cost** of deciding patient *p*: ``w_p * q`` with
  ``w_p = base(priority) * (1 + severity)`` (Critical 8, High 4, Medium 2, Low 1) and the quality factor
  ``q``: 1 exact match; ``1 + 2·k`` when a bed *k* classes above the need is used (waste of scarce capacity);
  10 when a critical patient is downgraded from ICU to an ER bed (priority violation); 20 when deferred
  (waiting time).  A specialist used for a General need adds ``+1·w_p``.  So the cost = priority-weighted
  waiting / mismatch penalty: it is minimal when critical patients get exactly what they need.
* **Heuristic for A\\***: ``h(i) = Σ_{j≥i} min_option_cost(j)`` — each remaining patient pays at least its
  cheapest option, ignoring conflicts between patients.  It never overestimates (admissible) and satisfies
  ``h(n) ≤ c(n,n') + h(n')`` (consistent), so A* is optimal and never expands more nodes than UCS.
"""
from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .environment import Environment
from .logic import A, KnowledgeBase, Var

BASE_WEIGHT = {"Critical": 8.0, "High": 4.0, "Medium": 2.0, "Low": 1.0}
PRIORITY_RANK = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
BED_RANK = {"EXAM": 0, "ER": 1, "ICU": 2}
BED_FOR = (("RequiresICU", "ICU"), ("RequiresEmergencyBed", "ER"), ("RequiresExamRoom", "EXAM"))   # strongest need first
C_DOWNGRADE, C_DEFER, C_OVER_STEP, C_SPECIALIST_WASTE, C_COVER = 10.0, 20.0, 2.0, 1.0, 4.0


@dataclass
class Need:
    pid: str
    priority: str
    severity: float                  # 0..1, expected risk from ML/DL evidence
    bed: str                         # ICU | ER | EXAM
    doctor: bool
    nurse: bool
    qualified: Tuple[str, ...]       # doctor ids the KB says are qualified
    cover: Tuple[str, ...]           # generalists that may temporarily cover a missing specialist
    specialties: Tuple[str, ...]     # specialties the patient actually requires (exact match)
    arrival: int = 0

    @property
    def weight(self) -> float:
        return BASE_WEIGHT[self.priority] * (1.0 + self.severity)


def extract_needs(kb: KnowledgeBase, env: Environment, severity: Dict[str, float], pids: List[str]) -> List[Need]:
    """Read the conclusions of the reasoning engine (forward-chained KB) as search requirements."""
    doctors = {r.id for r in env.resources.values() if r.kind == "doctor"}
    needs = []
    for order, pid in enumerate(pids):
        holds = lambda pred, *a: kb.holds(A(pred, pid, *a))
        prio = max((lvl for lvl in PRIORITY_RANK if holds("Priority", lvl)), key=PRIORITY_RANK.get, default="Medium")
        bed = next((b for pred, b in BED_FOR if holds(pred)), "ER")      # no conclusion available -> cautious default
        doctors_for = lambda pred: tuple(sorted(f.args[0] for f in kb.query(pred, Var("d"), pid) if f.args[0] in doctors))
        qualified = doctors_for("Qualified")
        cover = tuple(d for d in doctors_for("CoverAvailable") if d not in qualified)
        specs = tuple(sorted({f.args[1] for f in kb.query("RequiresSpecialist", pid, Var("t"))}))
        needs.append(Need(pid, prio, severity.get(pid, 0.5), bed, holds("RequiresDoctor"), holds("RequiresNurse"), qualified, cover, specs, order))
    return needs


# --------------------------------------------------------------------------- the search problem
@dataclass(frozen=True)
class Choice:
    bed: Optional[str]            # bed class or None (deferred)
    doctor_spec: Optional[str]
    nurse: bool
    cost: float
    quality: str                  # exact | over | downgrade | deferred
    reqs: Tuple[int, ...] = ()    # indices of the resource classes this choice consumes (one unit each)
    cover: bool = False           # doctor is a generalist covering a missing specialist


class AllocationProblem:
    def __init__(self, env: Environment, needs: List[Need]):
        self.env = env
        self.needs = sorted(needs, key=lambda n: (-PRIORITY_RANK[n.priority], -n.severity, n.arrival))
        # resource classes (interchangeable units) and their capacity = what is currently free
        capacity = {("bed", t): len(env.free("bed", t)) for t in BED_RANK}
        capacity.update({("doc", s): len(env.free("doctor", s)) for s in sorted({r.subtype for r in env.free("doctor")})})
        capacity[("nurse", "")] = len(env.free("nurse"))
        self.classes, self.cap = list(capacity), tuple(capacity.values())
        self.options: List[List[Choice]] = [self._options(n) for n in self.needs]
        self.suffix = [0.0] * (len(self.needs) + 1)      # suffix[i] = Σ_{j≥i} cheapest option of j  (the A* heuristic)
        for i in range(len(self.needs) - 1, -1, -1):
            self.suffix[i] = self.suffix[i + 1] + min(c.cost for c in self.options[i])
        self.initial = (0, (0,) * len(self.classes))

    # -- action model
    def _options(self, n: Need) -> List[Choice]:
        cidx = self.classes.index
        doc_specs = [(None, 0.0, False)]
        if n.doctor:
            docs = {r.id: r.subtype for r in self.env.free("doctor")}
            exact = {docs[d] for d in n.qualified if d in docs}
            doc_specs = [(s, 0.0 if s in n.specialties else C_SPECIALIST_WASTE, False) for s in sorted(exact)]
            doc_specs += [(s, C_COVER, True) for s in sorted({docs[d] for d in n.cover if d in docs} - exact)]
        opts: List[Choice] = []
        for bed in BED_RANK:
            if self.cap[cidx(("bed", bed))] == 0:
                continue
            diff = BED_RANK[bed] - BED_RANK[n.bed]
            if diff == 0:
                q, tag = 1.0, "exact"
            elif diff > 0:
                if bed == "ICU":
                    continue                  # hard rule: the ICU is reserved for patients that require it
                q, tag = 1.0 + C_OVER_STEP * diff, "over"
            elif n.bed == "ICU" and bed == "ER":
                q, tag = C_DOWNGRADE, "downgrade"
            else:
                continue                      # cannot treat an ER patient in a mere exam room, etc.
            for spec, extra, cover in doc_specs:
                reqs = [cidx(("bed", bed))] + ([cidx(("doc", spec))] if spec else []) + ([cidx(("nurse", ""))] if n.nurse else [])
                opts.append(Choice(bed, spec, n.nurse, n.weight * (q + extra), tag, tuple(reqs), cover))
        opts.append(Choice(None, None, False, n.weight * C_DEFER, "deferred"))
        return opts

    def applicable(self, state) -> List[Tuple[Choice, Tuple[int, ...]]]:
        """Choices for the next patient that fit in the remaining capacity, with the resulting usage vector."""
        i, use = state
        out = []
        for ch in self.options[i]:
            new = list(use)
            for r in ch.reqs:
                new[r] += 1
            if all(new[r] <= self.cap[r] for r in ch.reqs):
                out.append((ch, tuple(new)))
        return out

    def is_goal(self, state) -> bool:
        return state[0] == len(self.needs)

    def h(self, state) -> float:
        return self.suffix[state[0]]


@dataclass
class Assignment:
    pid: str
    quality: str
    cover: bool = False              # doctor is a generalist covering a missing specialist
    bed: Optional[str] = None
    bed_class: Optional[str] = None
    doctor: Optional[str] = None
    nurse: Optional[str] = None


@dataclass
class SearchResult:
    strategy: str
    assignments: Dict[str, Assignment]
    cost: float
    expanded: int
    generated: int
    seconds: float
    order: List[str] = field(default_factory=list)

    def describe(self) -> List[str]:
        lines = []
        for pid in self.order:
            a = self.assignments[pid]
            if a.quality == "deferred":
                lines.append(f"{pid}: DEFERRED (no feasible resources) -> stays in the waiting queue")
            else:
                lines.append(f"{pid}: bed {a.bed} ({a.bed_class}), doctor {a.doctor or '-'}{' (generalist cover)' if a.cover else ''}, "
                             f"nurse {a.nurse or '-'}   [{a.quality}]")
        return lines


def solve(problem: AllocationProblem, strategy: str = "astar", node_limit: int = 2_000_000) -> SearchResult:
    """Best-first search.  ``strategy``: 'ucs' (f=g), 'astar' (f=g+h) or 'fcfs' (baseline, no search)."""
    t0 = time.perf_counter()
    if strategy == "fcfs":
        return _fcfs(problem, t0)
    h = problem.h if strategy == "astar" else (lambda state: 0.0)
    tick = itertools.count()                                   # FIFO tie-break between equal f
    start = problem.initial
    frontier = [(h(start), next(tick), 0.0, start, None)]      # (f, tie, g, state, path); path = (choice, parent path)
    best_g = {start: 0.0}
    expanded = generated = 0
    while frontier:
        _, _, g, state, path = heapq.heappop(frontier)
        if g > best_g[state] + 1e-12:
            continue                                           # stale entry: a cheaper way to this state was found
        if problem.is_goal(state):
            break
        expanded += 1
        if expanded > node_limit:
            raise RuntimeError("node limit exceeded")
        for ch, new_use in problem.applicable(state):
            ns, ng = (state[0] + 1, new_use), g + ch.cost
            if ng < best_g.get(ns, float("inf")) - 1e-12:
                best_g[ns] = ng
                generated += 1
                heapq.heappush(frontier, (ng + h(ns), next(tick), ng, ns, (ch, path)))
    choices = []
    while path:
        choices.append(path[0])
        path = path[1]
    return _materialise(problem, choices[::-1], g, strategy, expanded, generated, time.perf_counter() - t0)


def _fcfs(problem: AllocationProblem, t0: float) -> SearchResult:
    """Baseline: arrival order, each patient takes the cheapest option that fits at that moment (no look-ahead, no priorities)."""
    picked: Dict[int, Choice] = {}
    use = problem.initial[1]
    for k in sorted(range(len(problem.needs)), key=lambda k: problem.needs[k].arrival):
        picked[k], use = min(problem.applicable((k, use)), key=lambda t: t[0].cost)
    n = len(picked)
    choices = [picked[k] for k in range(n)]
    return _materialise(problem, choices, sum(c.cost for c in choices), "fcfs", n, n, time.perf_counter() - t0)


def _materialise(problem: AllocationProblem, choices: List[Choice], cost: float, strategy: str, expanded: int, generated: int, secs: float) -> SearchResult:
    """Replace resource classes by concrete ids (first free of each class, in id order)."""
    env = problem.env
    pool = {("bed", t): sorted(r.id for r in env.free("bed", t)) for t in BED_RANK}
    pool.update({c: sorted(r.id for r in env.free("doctor", c[1])) for c in problem.classes if c[0] == "doc"})
    pool[("nurse", "")] = sorted(r.id for r in env.free("nurse"))
    out: Dict[str, Assignment] = {}
    for need, ch in zip(problem.needs, choices):
        a = Assignment(need.pid, ch.quality, cover=ch.cover)
        if ch.bed:
            a.bed_class, a.bed = ch.bed, pool[("bed", ch.bed)].pop(0)
        if ch.doctor_spec:
            a.doctor = pool[("doc", ch.doctor_spec)].pop(0)
        if ch.nurse:
            a.nurse = pool[("nurse", "")].pop(0)
        out[need.pid] = a
    return SearchResult(strategy, out, cost, expanded, generated, secs, [n.pid for n in problem.needs])
