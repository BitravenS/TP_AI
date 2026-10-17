"""Run every scenario and the Block-2 reasoning showcase; transcripts go to outputs/."""
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hospital_agent.agent import EmergencyAgent, Trace
from hospital_agent.environment import Environment
from hospital_agent.logic import A, KnowledgeBase, parse_atom, parse_rule, resolution_prove, unify_atoms
from hospital_agent.ml_model import RiskML
from hospital_agent.dl_model import RiskDL

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
ml, dl = RiskML(), RiskDL()


def reasoning_showcase() -> str:
    lines = ["BLOCK 2 SHOWCASE — unification, deduction and resolution\n"]
    lines.append("1. Unification")
    for a, b in [("RequiresSpecialist(x,Cardiology)", "RequiresSpecialist(P1,Cardiology)"), ("R(x,x)", "R(A,B)"),
                 ("HasSymptom(x,s)", "HasSymptom(P1,ChestPain)"), ("Age(P1,a)", "Age(P2,72)")]:
        lines.append(f"   unify({a}, {b}) = {unify_atoms(parse_atom(a), parse_atom(b))}")
    kb = KnowledgeBase([parse_rule("R1", "HasSymptom(x,ChestPain) AND LowBloodPressure(x) -> HighRisk(x)"),
                        parse_rule("R2", "HighRisk(x) -> RequiresUrgentEvaluation(x)"),
                        parse_rule("R3", "DL_Risk(x,Critical,p) AND GE(p,0.8) -> CriticalRisk(x)"),
                        parse_rule("R4", "CriticalRisk(x) -> RequiresICU(x)")])
    kb.tell_all([A("HasSymptom", "P1", "ChestPain"), A("LowBloodPressure", "P1"), A("OxygenSaturation", "P1", 88)])
    kb.saturate()
    lines.append("\n2. Deduction (forward chaining) on the handout's example: ChestPain(P1), LowBloodPressure(P1)")
    for f in kb.derived:
        lines += ["   " + l for l in kb.explain(f)]
    lines.append("\n   Query RequiresICU(P1)? before any learning evidence -> " + ("yes" if resolution_prove(kb, parse_atom("RequiresICU(P1)")).entailed else "NO (not entailed)"))
    lines.append("\n3. Integration: the Deep Learning model inserts DL_Risk(P1,Critical,0.91)")
    kb.tell(A("DL_Risk", "P1", "Critical", 0.91), "DL")
    kb.saturate()
    lines.append("   Query RequiresICU(P1)?")
    lines += ["   " + l for l in resolution_prove(kb, parse_atom("RequiresICU(P1)")).trace().splitlines()]
    kb.retract("DL_Risk")
    kb.tell(A("DL_Risk", "P1", "Critical", 0.55), "DL")
    kb.saturate()
    lines.append("\n4. Low-confidence evidence DL_Risk(P1,Critical,0.55) does NOT pass the GE(p,0.8) test")
    lines += ["   " + l for l in resolution_prove(kb, parse_atom("RequiresICU(P1)")).trace().splitlines()]
    return "\n".join(lines)


def run(name: str) -> str:
    spec = json.loads((ROOT / "scenarios" / f"{name}.json").read_text())
    env = Environment.from_dict(spec)
    agent = EmergencyAgent(env, ml, dl, Trace())
    head = f"SCENARIO {spec['name']}: {spec['description']}\n\nInitial environment:\n{env.summary()}\n"
    agent.run(spec.get("events", []))
    if name == "end_to_end":   # extra: formal queries on the final KB
        agent.trace.section("QUERIES (resolution refutation + backward chaining)")
        for q in ("RequiresICU(P1)", "RequiresICU(P2)", "RequiresUrgentEvaluation(P1)"):
            agent.trace.line(f"\n? {q}")
            agent.ask(q)
    return head + agent.trace.text()


(OUT / "block2_reasoning_demo.txt").write_text(reasoning_showcase())
print(reasoning_showcase())
for name in ("end_to_end", "dynamic_icu_lost", "dynamic_new_critical", "dynamic_deterioration", "dynamic_icu_restored"):
    txt = run(name)
    (OUT / f"demo_{name}.txt").write_text(txt)
    print(f"[written outputs/demo_{name}.txt: {len(txt.splitlines())} lines]")
