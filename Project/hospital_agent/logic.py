"""Block 2 — first-order Horn logic: terms, unification, forward chaining, resolution.

Conventions (same as the handout): predicates and constants start with an upper-case
letter (``HighRisk``, ``P1``, ``ChestPain``); variables are lower-case identifiers
(``x``, ``p``).  Numbers are constants.  Only function-free Horn clauses are used.
"""
from __future__ import annotations

import heapq
import itertools
import re
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Tuple, Union


# --------------------------------------------------------------------------- terms
@dataclass(frozen=True, repr=False)
class Var:
    name: str

    def __repr__(self) -> str:
        return self.name

    def __str__(self) -> str:
        return self.name


Term = Union[Var, str, int, float]
Subst = Dict[Var, Term]


@dataclass(frozen=True)
class Atom:
    pred: str
    args: Tuple[Term, ...] = ()

    def __str__(self) -> str:
        return f"{self.pred}({','.join(fmt_term(a) for a in self.args)})" if self.args else self.pred

    @property
    def ground(self) -> bool:
        return not any(isinstance(a, Var) for a in self.args)


def fmt_term(t: Term) -> str:
    return f"{t:g}" if isinstance(t, float) else str(t)


def A(pred: str, *args: Term) -> Atom:
    """Shorthand constructor: ``A('Age', 'P1', 72)``."""
    return Atom(pred, tuple(args))


# --------------------------------------------------------------------------- parsing
_ATOM_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*)\))?\s*$")


def parse_term(tok: str) -> Term:
    tok = tok.strip()
    if re.fullmatch(r"-?\d+", tok):
        return int(tok)
    if re.fullmatch(r"-?\d*\.\d+", tok):
        return float(tok)
    if tok[:1].islower():
        return Var(tok)
    return tok


def parse_atom(text: str) -> Atom:
    m = _ATOM_RE.match(text)
    if not m:
        raise ValueError(f"cannot parse atom: {text!r}")
    args = tuple(parse_term(t) for t in m.group(2).split(",")) if m.group(2) else ()
    return Atom(m.group(1), args)


@dataclass(frozen=True)
class Rule:
    name: str
    body: Tuple[Atom, ...]
    head: Atom

    def __str__(self) -> str:
        return f"{' AND '.join(map(str, self.body))} -> {self.head}"


def parse_rule(name: str, text: str) -> Rule:
    body_txt, head_txt = re.split(r"->|→", text)
    body = tuple(parse_atom(p) for p in re.split(r"\bAND\b|∧|&", body_txt))
    return Rule(name, body, parse_atom(head_txt))


# --------------------------------------------------------------------------- builtins
BUILTINS = {
    "GE": lambda a, b: a >= b,
    "GT": lambda a, b: a > b,
    "LE": lambda a, b: a <= b,
    "LT": lambda a, b: a < b,
}


def is_builtin(atom: Atom) -> bool:
    return atom.pred in BUILTINS


def eval_builtin(atom: Atom) -> bool:
    a, b = atom.args
    return BUILTINS[atom.pred](a, b)


# --------------------------------------------------------------------------- unification
def walk(t: Term, s: Subst) -> Term:
    while isinstance(t, Var) and t in s:
        t = s[t]
    return t


def unify(x: Term, y: Term, s: Optional[Subst]) -> Optional[Subst]:
    """Most general unifier of two terms extending ``s`` (None if they do not unify)."""
    if s is None:
        return None
    x, y = walk(x, s), walk(y, s)
    if x == y:
        return s
    if isinstance(x, Var):
        return {**s, x: y}
    if isinstance(y, Var):
        return {**s, y: x}
    return None  # two different constants


def unify_atoms(a: Atom, b: Atom, s: Optional[Subst] = None) -> Optional[Subst]:
    if a.pred != b.pred or len(a.args) != len(b.args):
        return None
    s = {} if s is None else s
    for x, y in zip(a.args, b.args):
        s = unify(x, y, s)
        if s is None:
            return None
    return s


def subst_atom(a: Atom, s: Subst) -> Atom:
    return Atom(a.pred, tuple(walk(t, s) for t in a.args))


_rename_counter = itertools.count(1)


def rename_apart(atoms: Iterable[Atom]) -> List[Atom]:
    """Give every variable of ``atoms`` a fresh suffix (clauses must share no variable before they are resolved)."""
    n, ren = next(_rename_counter), {}
    return [Atom(a.pred, tuple(ren.setdefault(t, Var(f"{t.name}_{n}")) if isinstance(t, Var) else t for t in a.args)) for a in atoms]


# --------------------------------------------------------------------------- knowledge base
@dataclass
class Derivation:
    fact: Atom
    rule: str
    premises: Tuple[Atom, ...]


class KnowledgeBase:
    """Facts (``base``, supplied by perception/ML/DL) + Horn rules + derived facts (``derived``).

    ``saturate`` (forward chaining) recomputes ``derived`` from scratch, so retracting a base fact
    automatically retracts everything that depended on it (truth maintenance by recomputation).
    """

    def __init__(self, rules: Iterable[Rule] = ()):
        self.rules: List[Rule] = list(rules)
        self.base: Dict[Atom, str] = {}  # fact -> source label ("env", "ML", "DL", ...)
        self.derived: Dict[Atom, Derivation] = {}

    # -- fact management
    def tell(self, fact: Atom, source: str = "env") -> None:
        assert fact.ground, f"facts must be ground: {fact}"
        self.base.setdefault(fact, source)

    def tell_all(self, facts: Iterable[Atom], source: str = "env") -> None:
        for f in facts:
            self.tell(f, source)

    def retract(self, pred: str, source: Optional[str] = None) -> None:
        for f in [f for f, s in self.base.items() if f.pred == pred and (source is None or s == source)]:
            del self.base[f]

    @property
    def all_facts(self) -> List[Atom]:
        return list(self.base) + [f for f in self.derived if f not in self.base]

    def holds(self, fact: Atom) -> bool:
        return fact in self.base or fact in self.derived

    def query(self, pred: str, *args: Term) -> List[Atom]:
        """All known facts (base ∪ derived) unifying with the pattern."""
        pat = Atom(pred, tuple(args))
        return [f for f in self.all_facts if unify_atoms(pat, f) is not None]

    # -- matching (shared by forward chaining and the planner)
    @staticmethod
    def index(facts: Iterable[Atom]) -> Dict[str, List[Atom]]:
        idx: Dict[str, List[Atom]] = {}
        for f in facts:
            idx.setdefault(f.pred, []).append(f)
        return idx

    @staticmethod
    def match(body: Tuple[Atom, ...], idx: Dict[str, List[Atom]], s: Subst) -> Iterator[Tuple[Subst, Tuple[Atom, ...]]]:
        """Yield every substitution (and the matched ground premises) satisfying the conjunction."""
        if not body:
            yield s, ()
            return
        first, rest = body[0], body[1:]
        if is_builtin(first):
            g = subst_atom(first, s)
            if g.ground and eval_builtin(g):
                for s2, prem in KnowledgeBase.match(rest, idx, s):
                    yield s2, (g,) + prem
            return
        for fact in idx.get(first.pred, ()):
            s2 = unify_atoms(first, fact, s)
            if s2 is not None:
                for s3, prem in KnowledgeBase.match(rest, idx, s2):
                    yield s3, (fact,) + prem

    # -- forward chaining (deduction)
    def saturate(self) -> List[Derivation]:
        """Apply all rules until fixpoint.  Returns derivations in the order they were produced."""
        self.derived = {}
        order: List[Derivation] = []
        known = set(self.base)
        changed = True
        while changed:
            changed = False
            idx = self.index(known)
            for rule in self.rules:
                for s, prem in self.match(rule.body, idx, {}):
                    head = subst_atom(rule.head, s)
                    if not head.ground:
                        raise ValueError(f"unsafe rule (head variable not bound by body): {rule.name}")
                    if head not in known:
                        known.add(head)
                        d = Derivation(head, rule.name, prem)
                        self.derived[head] = d
                        order.append(d)
                        changed = True
        return order

    def explain(self, fact: Atom, depth: int = 0, seen: Optional[set] = None) -> List[str]:
        """Inference trace for a fact established by forward chaining (tree of premises)."""
        seen = set() if seen is None else seen
        pad = "  " * depth
        if fact in self.base:
            return [f"{pad}{fact}   [given by {self.base[fact]}]"]
        if fact in seen:
            return [f"{pad}{fact}   [see above]"]
        seen.add(fact)
        d = self.derived.get(fact)
        if d is None:
            return [f"{pad}{fact}   [unknown]"]
        lines = [f"{pad}{fact}   [{d.rule}]"]
        for p in d.premises:
            if is_builtin(p):
                lines.append(f"{pad}  {p}   [arithmetic check]")
            else:
                lines += self.explain(p, depth + 1, seen)
        return lines


# --------------------------------------------------------------------------- resolution refutation
@dataclass(frozen=True)
class Lit:
    atom: Atom
    neg: bool

    def __str__(self) -> str:
        return ("¬" if self.neg else "") + str(self.atom)


Clause = Tuple[Lit, ...]


def canon(clause: Iterable[Lit]) -> Clause:
    """Canonical clause: variables renamed v0,v1,… by first occurrence, literals sorted and deduplicated."""
    lits = sorted(set(clause), key=lambda l: (str(l.atom.pred), l.neg, str(l)))
    # rename variables by order of appearance in the sorted list; iterate to a stable naming
    for _ in range(2):
        ren: Dict[Var, Var] = {}
        out = []
        for l in lits:
            out.append(Lit(Atom(l.atom.pred, tuple(ren.setdefault(t, Var(f"v{len(ren)}")) if isinstance(t, Var) else t
                                                    for t in l.atom.args)), l.neg))
        lits = sorted(set(out), key=lambda l: (str(l.atom.pred), l.neg, str(l)))
    return tuple(lits)


def fmt_clause(c: Clause) -> str:
    return " ∨ ".join(map(str, c)) if c else "□ (empty clause)"


def rule_to_clause(r: Rule) -> Clause:
    return canon([Lit(b, True) for b in r.body] + [Lit(r.head, False)])


def _subst_lit(l: Lit, s: Subst) -> Lit:
    return Lit(subst_atom(l.atom, s), l.neg)


def _simplify(lits: List[Lit]) -> Optional[List[Lit]]:
    """Evaluate ground arithmetic literals.  Returns None if the clause is a tautology."""
    out = []
    for l in lits:
        if is_builtin(l.atom) and l.atom.ground:
            truth = eval_builtin(l.atom)
            if truth != l.neg:  # literal is true -> clause is a tautology
                return None
            continue  # literal is false -> drop it
        out.append(l)
    return out


def _tautology(lits: List[Lit]) -> bool:
    pos = {l.atom for l in lits if not l.neg}
    return any(l.neg and l.atom in pos for l in lits)


@dataclass
class ResolutionStep:
    idx: int
    clause: Clause
    parents: Optional[Tuple[int, int]]
    note: str


@dataclass
class ResolutionResult:
    entailed: bool
    steps: List[ResolutionStep]  # only the steps contributing to the refutation (if entailed)
    explored: int
    reason: str = ""

    def trace(self) -> str:
        head = f"Resolution refutation: {'ENTAILED' if self.entailed else 'NOT ENTAILED'} ({self.explored} clauses generated)"
        if not self.entailed:
            return f"{head}\n  {self.reason}"
        lines = [head]
        for st in self.steps:
            par = f"  from ({st.parents[0]}),({st.parents[1]})" if st.parents else ""
            lines.append(f"  ({st.idx}) {fmt_clause(st.clause)}   [{st.note}]{par}")
        return "\n".join(lines)


def _resolvents(clause: Clause, lit: Lit, other: Clause) -> Iterator[Tuple[Clause, Subst]]:
    """Binary resolvents of ``clause`` on ``lit`` with every complementary literal of ``other`` (renamed apart)."""
    renamed = [Lit(a, l.neg) for a, l in zip(rename_apart(l.atom for l in other), other)]
    for ol in renamed:
        if ol.atom.pred != lit.atom.pred or ol.neg == lit.neg:
            continue
        s = unify_atoms(lit.atom, ol.atom, {})
        if s is None:
            continue
        rest = _simplify([_subst_lit(x, s) for x in clause if x is not lit] + [_subst_lit(x, s) for x in renamed if x is not ol])
        if rest is not None and not _tautology(rest):
            yield canon(rest), s


def resolution_prove(kb: KnowledgeBase, query: Atom, max_clauses: int = 20000) -> ResolutionResult:
    """Prove ``query`` by refutation: add ¬query and derive the empty clause (set-of-support strategy).

    Only the *base* facts and the rules are used (derived facts are *not*), so the proof is a genuine
    independent derivation.  Unit preference (shortest clause first) keeps the search focused.
    """
    nodes: Dict[int, Tuple[Clause, Optional[Tuple[int, int]], str]] = {}   # id -> (clause, parents, note)
    ids: Dict[Clause, int] = {}
    index: Dict[Tuple[str, bool], List[int]] = {}                           # (pred, negated) -> clause ids

    def add(c: Clause, parents, note) -> Tuple[int, bool]:
        if c in ids:
            return ids[c], False
        i = ids[c] = len(nodes) + 1
        nodes[i] = (c, parents, note)
        for l in c:
            index.setdefault((l.atom.pred, l.neg), []).append(i)
        return i, True

    for f, src in kb.base.items():
        add((Lit(f, False),), None, f"fact:{src}")
    for r in kb.rules:
        add(rule_to_clause(r), None, f"rule {r.name}")
    goal = canon([Lit(query, True)])
    gi, _ = add(goal, None, "negated query")

    sos, done, generated = [(len(goal), gi)], set(), 0
    while sos:
        _, ci = heapq.heappop(sos)
        if ci in done:
            continue
        done.add(ci)
        clause = nodes[ci][0]
        for lit in clause:
            if is_builtin(lit.atom):
                continue
            for pj in list(index.get((lit.atom.pred, not lit.neg), ())):
                for new, s in _resolvents(clause, lit, nodes[pj][0]):
                    generated += 1
                    note = "resolvent {" + ", ".join(f"{k.name.split('_')[0]}/{fmt_term(walk(v, s))}" for k, v in s.items()) + "}"
                    ni, fresh = add(new, (ci, pj), note)
                    if not fresh:
                        continue
                    if not new:
                        return ResolutionResult(True, _refutation_steps(nodes, ni), generated)
                    heapq.heappush(sos, (len(new), ni))
                    if generated > max_clauses:
                        return ResolutionResult(False, [], generated, "clause limit reached")
    return ResolutionResult(False, [], generated,
                            "saturation reached without deriving the empty clause: the query does not follow from the KB")


def _refutation_steps(nodes, empty_id: int) -> List[ResolutionStep]:
    """Keep only the ancestors of the empty clause and renumber them 1..k."""
    needed, stack = set(), [empty_id]
    while stack:
        i = stack.pop()
        if i not in needed:
            needed.add(i)
            stack.extend(nodes[i][1] or ())
    renum = {old: k + 1 for k, old in enumerate(sorted(needed))}
    return [ResolutionStep(renum[i], nodes[i][0], tuple(renum[p] for p in nodes[i][1]) if nodes[i][1] else None, nodes[i][2])
            for i in sorted(needed)]
