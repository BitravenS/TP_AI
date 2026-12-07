"""Run every scenario and the Block-2 reasoning showcase; transcripts go to outputs/."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hospital_agent.agent import EmergencyAgent, Trace
from hospital_agent.dl_model import RiskDL
from hospital_agent.environment import Environment
from hospital_agent.logic import A, KnowledgeBase, parse_atom, parse_rule, resolution_prove, unify_atoms
from hospital_agent.ml_model import RiskML

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
ml, dl = RiskML.load(), RiskDL.load()
SCENARIOS = ("end_to_end", "dynamic_icu_lost", "dynamic_new_critical", "dynamic_deterioration", "dynamic_icu_restored")


def reasoning_showcase() -> str:
    """Unification, deduction (forward chaining) and resolution on the handout's own examples."""
    out = ["BLOCK 2 SHOWCASE — unification, deduction and resolution\n", "1. Unification"]
    for a, b in [("RequiresSpecialist(x,Cardiology)", "RequiresSpecialist(P1,Cardiology)"), ("R(x,x)", "R(A,B)"),
                 ("HasSymptom(x,s)", "HasSymptom(P1,ChestPain)"), ("Age(P1,a)", "Age(P2,72)")]:
        out.append(f"   unify({a}, {b}) = {unify_atoms(parse_atom(a), parse_atom(b))}")
    kb = KnowledgeBase([parse_rule("R1", "HasSymptom(x,ChestPain) AND LowBloodPressure(x) -> HighRisk(x)"),
                        parse_rule("R2", "HighRisk(x) -> RequiresUrgentEvaluation(x)"),
                        parse_rule("R3", "DL_Risk(x,Critical,p) AND GE(p,0.8) -> CriticalRisk(x)"),
                        parse_rule("R4", "CriticalRisk(x) -> RequiresICU(x)")])
    kb.tell_all([A("HasSymptom", "P1", "ChestPain"), A("LowBloodPressure", "P1"), A("OxygenSaturation", "P1", 88)])
    kb.saturate()
    icu = parse_atom("RequiresICU(P1)")
    out.append("\n2. Deduction (forward chaining) on the handout's example: ChestPain(P1), LowBloodPressure(P1)")
    out += ["   " + l for f in kb.derived for l in kb.explain(f)]
    out.append("\n   Query RequiresICU(P1)? before any learning evidence -> " + ("yes" if resolution_prove(kb, icu).entailed else "NO (not entailed)"))
    for step, (title, prob) in enumerate([("the Deep Learning model inserts DL_Risk(P1,Critical,0.91)", 0.91),
                                          ("Low-confidence evidence DL_Risk(P1,Critical,0.55) does NOT pass the GE(p,0.8) test", 0.55)], 3):
        kb.retract("DL_Risk")
        kb.tell(A("DL_Risk", "P1", "Critical", prob), "DL")
        kb.saturate()
        out.append(f"\n{step}. {'Integration: ' if step == 3 else ''}{title}\n   Query RequiresICU(P1)?")
        out += ["   " + l for l in resolution_prove(kb, icu).trace().splitlines()]
    return "\n".join(out)


def run(name: str) -> str:
    spec = json.loads((ROOT / "scenarios" / f"{name}.json").read_text())
    env = Environment.from_dict(spec)
    agent = EmergencyAgent(env, ml, dl, Trace())
    head = f"SCENARIO {spec['name']}: {spec['description']}\n\nInitial environment:\n{env.summary()}\n"
    agent.run(spec.get("events", []))
    if name == "end_to_end":   # extra: formal queries on the final KB
        agent.trace.section("QUERIES (resolution refutation)")
        for q in ("RequiresICU(P1)", "RequiresICU(P2)", "RequiresUrgentEvaluation(P1)"):
            agent.trace.line(f"\n? {q}")
            agent.ask(q)
    return head + agent.trace.text()


showcase = reasoning_showcase()
(OUT / "block2_reasoning_demo.txt").write_text(showcase)
print(showcase)
for name in SCENARIOS:
    txt = run(name)
    (OUT / f"demo_{name}.txt").write_text(txt)
    print(f"[written outputs/demo_{name}.txt: {len(txt.splitlines())} lines]")
