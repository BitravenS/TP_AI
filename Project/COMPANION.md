# Companion: Integrated AI Agent for Emergency Management

A short guide for anyone who wants to know what this project is, what it produced, and how it works without reading the whole report. The details are in [`REPORT.md`](REPORT.md) and the run instructions are in [`README.md`](README.md).

> This is a simulation. The hospital is a classroom case study, the patient data are synthetic, and the medical rules are made up for illustration. Nothing here is diagnosis or treatment advice.

## 1. The goal

The assignment asks for one AI agent that manages a simulated emergency department. It has to hold the state of the hospital, reason about it with logic, learn risk patterns from data, decide who gets the scarce resources (say, the single ICU bed), and turn that decision into an ordered list of actions. When something changes, such as a new critical patient or a broken ICU bed, it has to notice and start over.

The techniques are not meant to run side by side. The decision should come out of their interaction, with no single component making it alone.

## 2. How it works

```
patient data ──► Knowledge Base (facts)
                    ▲        ▲
        ML model ───┘        └─── GRU model     "High, p=0.66"  /  "Critical, p=0.95"
                    │
              logic rules  ──►  "needs ICU bed, urgent evaluation, a cardiologist"
                    │
              search (UCS / A*) ──►  which bed, doctor and nurse for whom
                    │
              planner (STRIPS)  ──►  assign doctor, assign nurse, reserve ICU, evaluate,
                    │                transfer, monitor, re-evaluate
                    ▼
              execute step by step ──► if the world changes, go back to the top
```

| Block | What it does | Technique | Code |
|---|---|---|---|
| 1 | Holds the hospital state and turns forms or JSON into facts like `HasSymptom(P1,ChestPain)` | knowledge representation | `environment.py` |
| 2 | Derives new facts from rules (`CriticalRisk(x) → RequiresICU(x)`) and proves queries with a readable trace | unification, forward chaining, resolution | `logic.py`, `rules.py` |
| 3 | Predicts risk as Low, Medium, High or Critical. The ML model reads the current vitals. The GRU reads how the last five readings evolve. Both predictions go into the knowledge base as facts the rules can use | random forest, GRU | `ml_model.py`, `dl_model.py` |
| 4 | Picks the best allocation of beds, doctors and nurses, and compares it with a first-come-first-served baseline | Uniform-Cost Search, A* | `search.py` |
| 5 | Orders the chosen allocation into valid actions (no transfer before the bed is reserved) and checks the plan with a separate validator | STRIPS planning | `planner.py` |
| 6 | The loop that connects all of it and detects change | agent architecture | `agent.py`, `cli.py` |

Search and planning are easy to confuse. Search decides what the final assignment is. Planning decides the order in which to carry it out.

## 3. Results

The learning models were trained on synthetic data, 8,000 patients per dataset. The scores show how well they recover a simulated risk function. They say nothing about clinical accuracy.

| Model | Accuracy | Macro-F1 | Note |
|---|---|---|---|
| Random forest on current vitals | 0.84 | 0.73 | best of five models by cross-validation (tree, forest, logistic regression, k-NN, SVM) |
| Random forest on the last reading only (sequence data) | 0.70 | 0.59 | can't see the trend |
| GRU on five readings | 0.80 | 0.75 | sees the trend, but a random forest given all five readings scores the same |

That last row matters: on this small synthetic task the GRU doesn't beat a well-fed tabular model, and the report says so. The Critical class is the weak spot for the ML model, with recall around 0.5. That's one reason the rules and the second model exist.

On search, UCS and A* always return the same optimal cost. A* expands slightly fewer states, but the problems are small, so the gap is small. The first-come-first-served baseline costs 9 to 48 percent more.

The five scenarios, with full transcripts in `outputs/`:

| Scenario | Event | What the agent did |
|---|---|---|
| `end_to_end` (the handout's example) | none | P1 is judged Critical and gets the ICU bed and the cardiologist. P2 gets an ER bed and P3 an exam room. A 15-step plan is validated and executed |
| `dynamic_icu_lost` | the ICU bed fails and a second critical patient arrives before P1's transfer | the old plan is flagged invalid, the agent re-reasons, both critical patients get the best remaining resources, and a lower-priority patient waits |
| `dynamic_new_critical` | a sicker patient arrives | the ICU bed goes to the new patient, P1 is downgraded, and the trace says so |
| `dynamic_deterioration` | P2's vitals get worse | new predictions replace the old ones, stale conclusions are retracted, and P2 now needs the ICU |
| `dynamic_icu_restored` | the broken ICU bed comes back | the agent re-plans and moves P1 from an ER bed to the ICU |

## 4. Running it

```bash
pip install -r requirements.txt
python -m pytest -q tests                            # 24 tests
python -m hospital_agent run end_to_end              # patient data to action plan
python -m hospital_agent run dynamic_icu_lost        # the world changes, the plan is rebuilt
python -m hospital_agent query end_to_end "RequiresICU(P1)"   # resolution proof with trace
python -m hospital_agent repl                        # add patients, break beds, step through
```

## 5. Limitations

- The data and the risk labels are simulated. Nothing has been validated against real patients.
- A patient already in a bed is never moved again, even if they get worse later.
- The search costs are set by hand, not learned. The logic has no negation and no probabilities beyond confidence thresholds.
- When the hospital is overloaded, the search doesn't refuse. It returns the cheapest compromise and marks what was downgraded or deferred.

## 6. Code audit

I checked the project against the handout and found all six blocks and the end-to-end example covered. I then simplified the code: a redundant prover, duplicated helpers and dead code are gone, about 150 lines fewer in the package. Decisions, costs and plans in every scenario came out identical before and after. `REPORT.md` §9 has the details.
