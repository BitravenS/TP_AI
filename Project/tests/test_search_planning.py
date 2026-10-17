import itertools
import random

from hospital_agent.environment import Environment, Patient
from hospital_agent.planner import alloc_facts, goal_for, make_plan, validate_plan
from hospital_agent.search import AllocationProblem, Need, solve


def hospital(icu=1, er=2, exam=1, docs=("Cardiology", "General"), nurses=2):
    return Environment.from_dict({"resources": {
        "doctors": [{"id": f"D{i + 1}", "specialty": s} for i, s in enumerate(docs)],
        "nurses": [{"id": f"N{i + 1}"} for i in range(nurses)],
        "beds": [{"id": f"ICU{i + 1}", "type": "ICU"} for i in range(icu)] + [{"id": f"ER{i + 1}", "type": "ER"} for i in range(er)]
        + [{"id": f"EX{i + 1}", "type": "EXAM"} for i in range(exam)]}})


def need(pid, prio, bed, doctor=True, nurse=False, q=("D1", "D2"), cover=(), sev=0.5, order=0):
    return Need(pid, prio, sev, bed, doctor, nurse, tuple(q), tuple(cover), ("General",), order)


def brute_force(problem):
    """Exhaustive optimum over all option combinations (reference for optimality tests)."""
    best = 1e18
    for combo in itertools.product(*problem.options):
        state = problem.initial
        cost, ok = 0.0, True
        for i, ch in enumerate(combo):
            hit = [(c, n) for c, n in problem.applicable((i, state[1])) if c == ch]
            if not hit:
                ok = False
                break
            cost += ch.cost
            state = (i + 1, hit[0][1])
        if ok:
            best = min(best, cost)
    return best


def test_single_icu_goes_to_most_severe():
    env = hospital()
    needs = [need("A", "Critical", "ICU", nurse=True, sev=0.9, order=0), need("B", "Critical", "ICU", nurse=True, sev=1.0, order=1)]
    r = solve(AllocationProblem(env, needs), "astar")
    assert r.assignments["B"].bed == "ICU1" and r.assignments["A"].quality == "downgrade"


def test_no_resource_used_twice():
    env = hospital()
    needs = [need(f"P{i}", "High", "ER", order=i) for i in range(5)]
    r = solve(AllocationProblem(env, needs), "astar")
    used = [x for a in r.assignments.values() for x in (a.bed, a.doctor, a.nurse) if x]
    assert len(used) == len(set(used))


def test_ucs_and_astar_are_optimal_and_astar_not_worse():
    rng = random.Random(1)
    for _ in range(25):
        env = hospital(icu=rng.randint(0, 2), er=rng.randint(0, 3), exam=rng.randint(0, 2), nurses=rng.randint(1, 3))
        needs = [need(f"P{i}", rng.choice(["Critical", "High", "Medium", "Low"]), rng.choice(["ICU", "ER", "EXAM"]),
                      doctor=rng.random() < .7, nurse=rng.random() < .5, sev=rng.random(), order=i) for i in range(rng.randint(1, 4))]
        pr = AllocationProblem(env, needs)
        u, a = solve(pr, "ucs"), solve(pr, "astar")
        assert abs(u.cost - a.cost) < 1e-9
        assert abs(a.cost - brute_force(pr)) < 1e-9
        assert a.expanded <= u.expanded
        assert solve(pr, "fcfs").cost >= a.cost - 1e-9


def test_heuristic_admissible_along_optimal_path():
    env = hospital()
    needs = [need("A", "Critical", "ICU", nurse=True, order=0), need("B", "Medium", "ER", order=1), need("C", "Low", "EXAM", doctor=False, nurse=True, order=2)]
    pr = AllocationProblem(env, needs)
    assert pr.h(pr.initial) <= solve(pr, "ucs").cost + 1e-9


def test_planner_orders_actions_and_respects_preconditions(make_agent):
    agent, _ = make_agent("end_to_end")
    d = agent.deliberate("test")
    assert d.valid and d.plan.found
    names = [str(a) for a in d.plan.actions]
    i = {n: k for k, n in enumerate(names)}
    # handout ordering constraints: cannot transfer before reserving + evaluating; monitoring after transfer
    assert i["ReserveICUBed(P1,ICU1)"] < i["TransferPatient(P1,ICU1)"]
    assert i["UrgentEvaluation(P1,D1)"] < i["TransferPatient(P1,ICU1)"] < i["StartMonitoring(P1,ICU1)"] < i["Reevaluate(P1,D1)"]
    assert i["AssignDoctor(P1,D1)"] < i["UrgentEvaluation(P1,D1)"]
    ok, _ = validate_plan(d.facts + list(alloc_facts(d.chosen)), d.plan.actions, d.plan.goal)
    assert ok


def test_validator_rejects_bad_orders(make_agent):
    agent, _ = make_agent("end_to_end")
    d = agent.deliberate("test")
    facts = d.facts + list(alloc_facts(d.chosen))
    bad = list(d.plan.actions)
    bad[0], bad[4] = bad[4], bad[0]   # Transfer before anything else
    assert not validate_plan(facts, bad)[0]
    assert not validate_plan(facts, d.plan.actions[:-1], d.plan.goal)[0]   # goal not reached
