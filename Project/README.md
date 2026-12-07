# Integrated Intelligent Agent for Emergency Management (GL4 — AI project)

A **simulated** emergency department in which one agent combines knowledge representation, logical reasoning
(deduction, unification, resolution), Machine Learning, Deep Learning (GRU), state-space search (UCS / A\*) and
STRIPS planning, and **re-plans when the world changes**. It is a decision-support prototype for teaching:
it gives no real medical diagnosis or treatment advice, and the patient data are synthetic.

Plain-language overview: [`COMPANION.md`](COMPANION.md) · Full write-up: [`REPORT.md`](REPORT.md) · raw transcripts and figures: [`outputs/`](outputs/)

## Quick start
```bash
pip install -r requirements.txt
python -m pytest -q tests                       # 24 tests
python -m hospital_agent run end_to_end         # complete scenario: patient data -> action plan
python -m hospital_agent run dynamic_icu_lost   # dynamic scenario: world changes, plan is rebuilt
python -m hospital_agent query end_to_end "RequiresICU(P1)"   # answer a query by resolution refutation
python -m hospital_agent repl                   # interactive shell (add patients, break resources, ask, step)
python scripts/run_demo.py                      # regenerates outputs/demo_*.txt
python scripts/train_models.py                  # re-trains/evaluates ML + DL (models/ and outputs/)
python scripts/benchmark_search.py              # UCS vs A* vs FCFS experiment
```
The trained models are committed in `models/` (`RiskML.load()` / `RiskDL.load()` retrain in memory if they are missing).

## Layout
| Path | Block | Content |
|---|---|---|
| `hospital_agent/environment.py` | 1 | entities, state, JSON interface, conversion to symbolic facts |
| `hospital_agent/logic.py`, `rules.py` | 2 | unification, forward chaining with explanations, resolution refutation with traces, 31 Horn rules |
| `hospital_agent/data_gen.py`, `ml_model.py`, `dl_model.py` | 3 | synthetic datasets, 5 ML models compared, GRU on vital-sign sequences |
| `hospital_agent/search.py` | 4 | allocation problem, UCS, A\*, FCFS baseline |
| `hospital_agent/planner.py` | 5 | STRIPS schemas, A\* planner, priority scheduling, plan validator |
| `hospital_agent/agent.py`, `cli.py` | 6 | integrated agent loop, change detection, command-line / REPL |
| `scenarios/*.json` | 1, 6 | the 5 scenarios (initial state + timed events) + `empty_hospital` (default for the REPL) |
| `tests/` | all | unit and integration tests |

## Scenario input format (JSON)
```json
{"resources": {"doctors": [{"id": "D1", "specialty": "Cardiology"}], "nurses": [{"id": "N1"}],
               "beds": [{"id": "ICU1", "type": "ICU"}], "equipment": [{"id": "MON1", "location": "ICU1"}]},
 "patients": [{"id": "P1", "age": 72, "hr": 132, "sbp": 84, "spo2": 87, "temp": 39,
               "symptoms": ["ChestPain"], "history": [{"hr": 105, "sbp": 110, "spo2": 95}]}],
 "events": [{"before": "TransferPatient(P1,*)", "resource_down": "ICU1", "new_patient": {"...": "..."}}]}
```
Events fire just before the first plan action matching the pattern (`before`) or after N executed actions
(`after_actions`) and may contain `new_patient`, `resource_down`, `resource_up`, `vitals`.
