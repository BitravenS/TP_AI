"""Compare UCS, A* and the FCFS baseline on random overloaded hospitals (Block 4 experiments)."""
import json
import random
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hospital_agent.environment import Environment
from hospital_agent.search import AllocationProblem, Need, solve

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
rng = random.Random(7)
BED_FOR = {"Critical": "ICU", "High": "ER", "Medium": "ER", "Low": "EXAM"}
STRATEGIES = ("ucs", "astar", "fcfs")


def random_instance(n: int) -> AllocationProblem:
    """A small overloaded hospital and ``n`` patients; 35 % of them need a cardiologist (generalists can only cover)."""
    env = Environment.with_capacity(icu=rng.randint(1, 2), er=rng.randint(1, 3), exam=rng.randint(1, 2),
                                    doctors=rng.choice([("Cardiology", "General"), ("Cardiology", "General", "General"), ("General", "General")]),
                                    nurses=rng.randint(2, 4))
    docs = [r.id for r in env.resources.values() if r.kind == "doctor"]
    cardio = [d for d in docs if env.resources[d].subtype == "Cardiology"]
    needs = []
    for i in range(n):
        prio = rng.choices(list(BED_FOR), [.2, .25, .3, .25])[0]
        needs_cardio = rng.random() < .35
        severity = rng.random()
        needs.append(Need(f"P{i}", prio, severity, BED_FOR[prio], prio != "Low", prio in ("Critical", "Low"),
                          qualified=tuple(cardio if needs_cardio else docs), cover=tuple(d for d in docs if d not in cardio) if needs_cardio else (),
                          specialties=("Cardiology",) if needs_cardio else ("General",), arrival=i))
    return AllocationProblem(env, needs)


rows = []
for n in (3, 4, 5, 6, 7, 8):
    stats = {s: dict(expanded=[], generated=[], ms=[], cost=[]) for s in STRATEGIES}
    for _ in range(30):
        problem = random_instance(n)
        for s in STRATEGIES:
            r = solve(problem, s)
            for key, val in (("expanded", r.expanded), ("generated", r.generated), ("ms", r.seconds * 1000), ("cost", r.cost)):
                stats[s][key].append(val)
    assert all(abs(a - b) < 1e-9 for a, b in zip(stats["ucs"]["cost"], stats["astar"]["cost"]))   # both are optimal
    rows.append(dict(patients=n, **{f"{s}_{k}": st.mean(v) for s in STRATEGIES for k, v in stats[s].items()},
                     fcfs_excess_cost_pct=100 * (st.mean(stats["fcfs"]["cost"]) / st.mean(stats["astar"]["cost"]) - 1)))

md = ["| patients | UCS expanded | A* expanded | UCS time (ms) | A* time (ms) | optimal cost (UCS=A*) | FCFS cost | FCFS excess |", "|---|---|---|---|---|---|---|---|"]
md += [f"| {r['patients']} | {r['ucs_expanded']:.1f} | {r['astar_expanded']:.1f} | {r['ucs_ms']:.2f} | {r['astar_ms']:.2f} | "
       f"{r['astar_cost']:.1f} | {r['fcfs_cost']:.1f} | +{r['fcfs_excess_cost_pct']:.1f}% |" for r in rows]
(OUT / "search_benchmark.md").write_text("\n".join(md) + "\n")
(OUT / "search_benchmark.json").write_text(json.dumps(rows, indent=1))
print("\n".join(md))
