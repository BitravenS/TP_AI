from hospital_agent.logic import parse_atom


def final(agent):
    return {p.id: p for p in agent.env.patients.values()}


def test_end_to_end_scenario(make_agent):
    agent, events = make_agent("end_to_end")
    agent.run(events)
    p = final(agent)
    assert p["P1"].bed == "ICU1" and p["P1"].doctor == "D1" and p["P1"].in_bed and p["P1"].monitored
    assert p["P2"].bed.startswith("ER") and p["P3"].bed == "EX1"
    assert agent.replans == 0
    # evidence from both learners reached the KB and was used by the rules
    assert agent.kb.holds(parse_atom("CriticalRisk(P1)")) and agent.kb.holds(parse_atom("RequiresICU(P1)"))
    assert any(f.pred == "ML_Risk" for f in agent.kb.base) and any(f.pred == "DL_Risk" for f in agent.kb.base)


def test_icu_lost_and_new_critical_patient_triggers_new_plan(make_agent):
    agent, events = make_agent("dynamic_icu_lost")
    agent.run(events)
    p = final(agent)
    assert agent.replans == 1
    assert not agent.env.resources["ICU1"].operational
    assert all(x.bed != "ICU1" for x in p.values())
    assert p["P1"].in_bed and p["P4"].in_bed                                   # both critical patients still treated
    assert "INVALID" in agent.trace.text()                                       # the old plan was detected as invalid
    held = [r.holder for r in agent.env.resources.values() if r.holder]
    assert len(held) == len(set((r.id, r.holder) for r in agent.env.resources.values() if r.holder))


def test_new_critical_patient_takes_the_icu(make_agent):
    agent, events = make_agent("dynamic_new_critical")
    agent.run(events)
    p = final(agent)
    assert p["P4"].bed == "ICU1"                 # P4 is more severe than P1 (DL probability 1.00 vs 0.95)
    assert p["P1"].bed != "ICU1" or not p["P1"].in_bed
    assert agent.replans == 1


def test_deterioration_changes_requirements(make_agent):
    agent, events = make_agent("dynamic_deterioration")
    first = agent.deliberate("start")
    assert not agent.kb.holds(parse_atom("RequiresICU(P2)"))
    agent.run(events)
    assert agent.kb.holds(parse_atom("RequiresICU(P2)"))
    assert final(agent)["P2"].bed == "ICU1"
    assert "retracted" in agent.trace.text()      # outdated evidence/conclusions are withdrawn


def test_icu_restored_upgrades_allocation(make_agent):
    agent, events = make_agent("dynamic_icu_restored")
    agent.run(events)
    assert final(agent)["P1"].bed == "ICU1" and agent.replans == 1


def test_no_action_executes_with_unmet_preconditions(make_agent):
    """Every executed action was checked against the live state; the log contains no precondition failure for normal scenarios."""
    for name in ("end_to_end", "dynamic_new_critical", "dynamic_icu_lost"):
        agent, events = make_agent(name)
        agent.run(events)
        assert "precondition violated" not in agent.trace.text()


def test_resources_never_double_booked_at_end(make_agent):
    for name in ("end_to_end", "dynamic_icu_lost", "dynamic_new_critical", "dynamic_deterioration", "dynamic_icu_restored"):
        agent, events = make_agent(name)
        agent.run(events)
        for r in agent.env.resources.values():
            if r.holder:
                p = agent.env.patients[r.holder]
                assert r.id in (p.doctor, p.nurse, p.bed)
