from hospital_agent.logic import (A, KnowledgeBase, Var, parse_atom, parse_rule, resolution_prove, subst_atom, unify_atoms)

RULES = [parse_rule("R1", "HasSymptom(x,ChestPain) AND LowBloodPressure(x) -> HighRisk(x)"),
         parse_rule("R2", "HighRisk(x) -> RequiresUrgentEvaluation(x)"),
         parse_rule("R3", "DL_Risk(x,Critical,p) AND GE(p,0.8) -> CriticalRisk(x)"),
         parse_rule("R4", "CriticalRisk(x) -> RequiresICU(x)")]


def kb(dl=0.91):
    k = KnowledgeBase(RULES)
    k.tell_all([A("HasSymptom", "P1", "ChestPain"), A("LowBloodPressure", "P1"), A("DL_Risk", "P1", "Critical", dl),
                A("HasSymptom", "P2", "ChestPain")])
    k.saturate()
    return k


def test_unification_handout_example():
    s = unify_atoms(parse_atom("RequiresSpecialist(x,Cardiology)"), parse_atom("RequiresSpecialist(P1,Cardiology)"))
    assert s == {Var("x"): "P1"}


def test_unification_failures():
    assert unify_atoms(parse_atom("R(x,x)"), parse_atom("R(A,B)")) is None
    assert unify_atoms(parse_atom("R(A)"), parse_atom("S(A)")) is None
    assert unify_atoms(parse_atom("R(A,B)"), parse_atom("R(A)")) is None
    s = unify_atoms(parse_atom("R(x,y)"), parse_atom("R(y,C)"))
    assert subst_atom(parse_atom("R(x,y)"), s) == parse_atom("R(C,C)")


def test_forward_chaining_derives_chain():
    k = kb()
    for f in ("HighRisk(P1)", "RequiresUrgentEvaluation(P1)", "CriticalRisk(P1)", "RequiresICU(P1)"):
        assert k.holds(parse_atom(f))
    assert not k.holds(parse_atom("HighRisk(P2)"))


def test_arithmetic_threshold_blocks_low_confidence():
    assert not kb(dl=0.5).holds(parse_atom("RequiresICU(P1)"))


def test_backward_chaining_finds_proof_and_bindings():
    sols = list(kb().prove(parse_atom("RequiresICU(x)")))
    assert len(sols) == 1 and subst_atom(parse_atom("RequiresICU(x)"), sols[0][0]) == parse_atom("RequiresICU(P1)")


def test_resolution_entailed_with_trace():
    r = resolution_prove(kb(), parse_atom("RequiresICU(P1)"))
    assert r.entailed and "empty clause" in r.trace() and r.steps[-1].clause == ()


def test_resolution_not_entailed():
    assert not resolution_prove(kb(), parse_atom("RequiresICU(P2)")).entailed
    assert not resolution_prove(kb(dl=0.5), parse_atom("RequiresICU(P1)")).entailed


def test_resolution_agrees_with_forward_chaining():
    k = kb()
    for f in list(k.derived):
        assert resolution_prove(k, f).entailed, f
    for f in ("HighRisk(P2)", "CriticalRisk(P2)"):
        assert not resolution_prove(k, parse_atom(f)).entailed


def test_retraction_removes_dependent_conclusions():
    k = kb()
    k.retract("DL_Risk")
    k.saturate()
    assert not k.holds(parse_atom("RequiresICU(P1)")) and k.holds(parse_atom("HighRisk(P1)"))
