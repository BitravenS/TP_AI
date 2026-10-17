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
    needs = []
    docs = {r.id: r for r in env.resources.values() if r.kind == "doctor"}
    for order, pid in enumerate(pids):
        holds = lambda pred, *a: kb.holds(A(pred, pid, *a))
        prio = max((lvl for lvl in PRIORITY_RANK if holds("Priority", lvl)), key=PRIORITY_RANK.get, default="Medium")
        if holds("RequiresICU"):
            bed = "ICU"
        elif holds("RequiresEmergencyBed"):
            bed = "ER"
        elif holds("RequiresExamRoom"):
            bed = "EXAM"
        else:
            bed = "ER"  # no conclusion available -> cautious default
        qualified = tuple(sorted(f.args[0] for f in kb.query("Qualified", Var("d"), pid)
                                 if f.args[0] in docs))
        cover = tuple(sorted(f.args[0] for f in kb.query("CoverAvailable", Var("d"), pid) if f.args[0] in docs and f.args[0] not in qualified))
        specs = tuple(sorted({f.args[1] for f in kb.all_facts if f.pred == "RequiresSpecialist" and f.args[0] == pid}))
        needs.append(Need(pid, prio, severity.get(pid, 0.5), bed, holds("RequiresDoctor"), holds("RequiresNurse"),
                          qualified, cover, specs, order))
    return needs


# --------------------------------------------------------------------------- the search problem
@dataclass(frozen=True)
class Choice:
    bed: Optional[str]            # bed class or None (deferred)
    doctor_spec: Optional[str]
    nurse: bool
    cost: float
    quality: str                  # exact | over | downgrade | deferred


class AllocationProblem:
    def __init__(self, env: Environment, needs: List[Need]):
        self.env = env
        self.needs = sorted(needs, key=lambda n: (-PRIORITY_RANK[n.priority], -n.severity, n.arrival))
        # resource classes and capacities (only what is currently free)
        self.bed_cap = {t: len(env.free("bed", t)) for t in BED_RANK}
        self.nurse_cap = len(env.free("nurse"))
        specs = sorted({r.subtype for r in env.free("doctor")})
        self.doc_cap = {s: len(env.free("doctor", s)) for s in specs}
        self.classes = [("bed", t) for t in BED_RANK] + [("doc", s) for s in specs] + [("nurse", "")]
        self.cidx = {c: i for i, c in enumerate(self.classes)}
        self.cap = tuple([self.bed_cap[t] for t in BED_RANK] + [self.doc_cap[s] for s in specs] + [self.nurse_cap])
        self.options: List[List[Choice]] = [self._options(n) for n in self.needs]
        self.min_cost = [min(c.cost for c in opts) for opts in self.options]
        self.suffix = [0.0] * (len(self.needs) + 1)
        for i in range(len(self.needs) - 1, -1, -1):
            self.suffix[i] = self.suffix[i + 1] + self.min_cost[i]
        self.initial = (0, tuple(0 for _ in self.classes))

    # -- action model
    def _options(self, n: Need) -> List[Choice]:
        opts: List[Choice] = []
        doc_specs = [(None, 0.0)]
        if n.doctor:
            docs = {r.id: r for r in self.env.free("doctor")}
            exact = {docs[d].subtype for d in n.qualified if d in docs}
            doc_specs = [(s, 0.0 if s in n.specialties else C_SPECIALIST_WASTE) for s in sorted(exact)]
            doc_specs += [(s, C_COVER) for s in sorted({docs[d].subtype for d in n.cover if d in docs} - exact)]
        for bed in BED_RANK:
            if self.bed_cap[bed] == 0:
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
            for ds, extra in doc_specs:
                opts.append(Choice(bed, ds, n.nurse, n.weight * (q + extra), tag))
        opts.append(Choice(None, None, False, n.weight * C_DEFER, "deferred"))
        return opts

    def applicable(self, state) -> List[Tuple[Choice, Tuple[int, ...]]]:
        i, use = state
        out = []
        for ch in self.options[i]:
            new = list(use)
            ok = True
            reqs = []
            if ch.bed:
                reqs.append(self.cidx[("bed", ch.bed)])
            if ch.doctor_spec:
                reqs.append(self.cidx[("doc", ch.doctor_spec)])
            if ch.nurse:
                reqs.append(self.cidx[("nurse", "")])
            for r in reqs:
                new[r] += 1
                if new[r] > self.cap[r]:
                    ok = False
            if ok:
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
    use_h = strategy == "astar"
    tick = itertools.count()
    start = problem.initial
    frontier = [((problem.h(start) if use_h else 0.0), next(tick), 0.0, start, None, None)]
    best_g: Dict[tuple, float] = {start: 0.0}
    expanded = generated = 0
    goal = None
    while frontier:
        f, _, g, state, parent, choice = heapq.heappop(frontier)
        if g > best_g.get(state, 1e18) + 1e-12:
            continue
        node = (state, parent, choice, g)
        if problem.is_goal(state):
            goal = node
            break
        expanded += 1
        if expanded > node_limit:
            raise RuntimeError("node limit exceeded")
        for ch, new_use in problem.applicable(state):
            ns = (state[0] + 1, new_use)
            ng = g + ch.cost
            if ng < best_g.get(ns, 1e18) - 1e-12:
                best_g[ns] = ng
                generated += 1
                heapq.heappush(frontier, (ng + (problem.h(ns) if use_h else 0.0), next(tick), ng, ns, node, ch))
    # reconstruct
    choices: List[Choice] = []
    node = goal
    while node and node[2] is not None:
        choices.append(node[2])
        node = node[1]
    choices.reverse()
    return _materialise(problem, choices, goal[3], strategy, expanded, generated, time.perf_counter() - t0)


def _fcfs(problem: AllocationProblem, t0: float) -> SearchResult:
    """Baseline: arrival order, each patient takes the cheapest option that fits at that moment (no look-ahead, no priorities)."""
    order = sorted(range(len(problem.needs)), key=lambda k: problem.needs[k].arrival)
    use = list(problem.initial[1])
    picked: Dict[int, Choice] = {}
    total = 0.0
    for k in order:
        st = (k, tuple(use))
        feasible = problem.applicable(st)
        ch, new = min(feasible, key=lambda t: t[0].cost)
        picked[k] = ch
        use = list(new)
        total += ch.cost
    return _materialise(problem, [picked[k] for k in range(len(problem.needs))], total, "fcfs", len(order), len(order), time.perf_counter() - t0)


def _materialise(problem: AllocationProblem, choices: List[Choice], cost: float, strategy: str, expanded: int, generated: int, secs: float) -> SearchResult:
    """Replace resource classes by concrete ids (first free of each class, in id order)."""
    env = problem.env
    pool = {("bed", t): sorted(r.id for r in env.free("bed", t)) for t in BED_RANK}
    pool.update({("doc", s): sorted(r.id for r in env.free("doctor", s)) for s in problem.doc_cap})
    pool[("nurse", "")] = sorted(r.id for r in env.free("nurse"))
    out: Dict[str, Assignment] = {}
    for need, ch in zip(problem.needs, choices):
        a = Assignment(need.pid, ch.quality)
        a.cover = bool(ch.doctor_spec and need.specialties and ch.doctor_spec not in need.specialties
                       and not any(env.resources[d].subtype == ch.doctor_spec for d in need.qualified))
        if ch.bed:
            a.bed_class, a.bed = ch.bed, pool[("bed", ch.bed)].pop(0)
        if ch.doctor_spec:
            a.doctor = pool[("doc", ch.doctor_spec)].pop(0)
        if ch.nurse:
            a.nurse = pool[("nurse", "")].pop(0)
        out[need.pid] = a
    return SearchResult(strategy, out, cost, expanded, generated, secs, [n.pid for n in problem.needs])
