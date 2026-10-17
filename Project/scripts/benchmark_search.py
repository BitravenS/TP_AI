"""Compare UCS, A* and the FCFS baseline on random overloaded hospitals (Block 4 experiments)."""
import json
import random
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from hospital_agent.search import AllocationProblem, Need, solve
from test_search_planning import hospital

OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)
rng = random.Random(7)


def random_instance(n):
    env = hospital(icu=rng.randint(1, 2), er=rng.randint(1, 3), exam=rng.randint(1, 2),
                   docs=rng.choice([("Cardiology", "General"), ("Cardiology", "General", "General"), ("General", "General")]),
                   nurses=rng.randint(2, 4))
    needs = []
    for i in range(n):
        prio = rng.choices(["Critical", "High", "Medium", "Low"], [.2, .25, .3, .25])[0]
        bed = {"Critical": "ICU", "High": "ER", "Medium": "ER", "Low": "EXAM"}[prio]
        spec_card = rng.random() < .35
        qual = tuple(sorted(r.id for r in env.resources.values() if r.kind == "doctor" and (r.subtype == "Cardiology" or not spec_card)))
        cover = tuple(sorted(r.id for r in env.resources.values() if r.kind == "doctor" and r.subtype == "General" and r.id not in qual))
        needs.append(Need(f"P{i}", prio, rng.random(), bed, prio != "Low", prio in ("Critical", "Low"), qual if spec_card else tuple(sorted(r.id for r in env.resources.values() if r.kind == "doctor")),
                          cover if spec_card else (), ("Cardiology",) if spec_card else ("General",), i))
    return AllocationProblem(env, needs)


rows = []
for n in (3, 4, 5, 6, 7, 8):
    stats = {s: dict(expanded=[], generated=[], ms=[], cost=[]) for s in ("ucs", "astar", "fcfs")}
    for _ in range(30):
        pr = random_instance(n)
        for s in stats:
            r = solve(pr, s)
            stats[s]["expanded"].append(r.expanded)
            stats[s]["generated"].append(r.generated)
            stats[s]["ms"].append(r.seconds * 1000)
            stats[s]["cost"].append(r.cost)
    assert all(abs(a - b) < 1e-9 for a, b in zip(stats["ucs"]["cost"], stats["astar"]["cost"]))
    rows.append(dict(patients=n, **{f"{s}_{k}": st.mean(v) for s in stats for k, v in stats[s].items()},
                     fcfs_excess_cost_pct=100 * (st.mean(stats["fcfs"]["cost"]) / st.mean(stats["astar"]["cost"]) - 1)))
md = ["| patients | UCS expanded | A* expanded | UCS time (ms) | A* time (ms) | optimal cost (UCS=A*) | FCFS cost | FCFS excess |", "|---|---|---|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['patients']} | {r['ucs_expanded']:.1f} | {r['astar_expanded']:.1f} | {r['ucs_ms']:.2f} | {r['astar_ms']:.2f} | "
              f"{r['astar_cost']:.1f} | {r['fcfs_cost']:.1f} | +{r['fcfs_excess_cost_pct']:.1f}% |")
(OUT / "search_benchmark.md").write_text("\n".join(md) + "\n")
(OUT / "search_benchmark.json").write_text(json.dumps(rows, indent=1))
print("\n".join(md))
