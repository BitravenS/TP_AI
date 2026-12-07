# Project report — Integrated AI Agent for Emergency Management

> **Scope and disclaimer.** The hospital is an educational case study. The system is a simulation and decision-support
> prototype; it does not diagnose or recommend real treatment. All patient data are **synthetic** (see §3.1) and the
> clinical-looking rules are illustrative.

## 0. Architecture in one picture

```
 JSON / CLI / REPL ──► Environment (Block 1) ──perception──► facts ─┐
        ▲                  ▲  (patients, staff, beds, equipment)     │
        │                  │ act: apply_action                       ▼
 events (new patient,      │                          ┌───── Knowledge Base (Block 2) ◄── ML_Risk(P,level,p)   (Block 3a, RandomForest)
 resource down/up,         │                          │   Horn rules, forward        ◄── DL_Risk(P,level,p)   (Block 3b, GRU)
 new vitals)               │                          ▼   chaining, resolution
        └──────────────────┤                   derived requirements (RequiresICU, Priority, Qualified …)
                           │                          ▼
                           │              Search (Block 4): UCS / A* ── allocation of beds, doctors, nurses
                           │                          ▼
                           └─────────────── Planner (Block 5): STRIPS ordered, validated action list
                                       (change detected ⇒ rollback + back to the top: Block 6)
```
None of the components decides alone: ML/DL give *evidence*, rules *interpret* it (thresholds, corroboration, requirements),
Search *chooses* a resource configuration, Planning *orders* the actions that realise it.

## 1. Block 1 — Environment and knowledge representation
*What does the agent know and how is it represented?* (`environment.py`)

* **Entities**: `Patient` (age, HR, systolic BP / BP category, SpO2, temperature, respiratory rate, symptoms, vital-sign history,
  care state), `Resource` of kind doctor (specialty), nurse, bed (`ICU` / `ER` / `EXAM` room) and equipment (monitor located at a bed).
* **State** = all patients with their care progress (waiting → doctor/nurse assigned → bed reserved → evaluated → in bed →
  monitored → re-evaluated) + the availability/holder of every resource. A resource is *available* iff it is operational and not held.
* **Symbolic view** (`to_facts`): numbers become the predicates of the handout (`Patient(P1)`, `Age(P1,72)`, `HeartRate(P1,132)`,
  `LowBloodPressure(P1)`, `HasSymptom(P1,ChestPain)`, `Doctor(D1)`, `Specialty(D1,Cardiology)`, `Bed(ICU1)`, `Type(ICU1,ICU)`,
  `Available(ICU1)`, `DoctorAssigned(P1,D1)` …) plus qualitative abstractions (`LowOxygen` SpO2<92, `VeryLowOxygen` <90,
  `HighHeartRate`, `Fever`, `Tachypnea`, `Elderly`).
* **Dynamics**: `add_patient`, `update_vitals`, `set_operational`, `release_*`, and `apply_action` change the state; every external change
  increments `env.version`, which is how the agent notices that its decision is outdated. Losing a resource that a patient holds
  cancels that patient's reservation.
* **Objectives** of the agent (encoded in Search's cost): treat critical patients first, satisfy resource requirements, minimise
  waiting, avoid double-booking, avoid wasting scarce capacity (ICU, specialists).
* **Interface**: structured JSON scenarios, command line (`python -m hospital_agent run|query|repl`), and an interactive shell where
  a form-like command (`patient P5 age=60 hr=120 …`) creates the facts and `down ICU1` / `vitals P1 hr=150` update the world.

## 2. Block 2 — Logical reasoning (`logic.py`, `rules.py`)
*What can the agent conclude?*

* **Language**: function-free Horn clauses; predicates/constants capitalised, variables lowercase (as in the handout);
  arithmetic built-ins `GE/GT/LE/LT` evaluated once their arguments are bound (used to threshold learned probabilities).
* **Unification** (`unify`, `unify_atoms`): most general unifier with substitution walking; `RequiresSpecialist(x,Cardiology)` ∪
  `RequiresSpecialist(P1,Cardiology)` gives `{x/P1}`; `R(x,x)` vs `R(A,B)` fails (`outputs/block2_reasoning_demo.txt`).
* **Deduction**: *forward chaining* to fixpoint (`saturate`) records for every derived fact the rule and premises, so
  `explain()` prints an inference tree (the proof of every derived fact).
  The derived set is recomputed from the base facts on every cycle, which gives automatic retraction (truth maintenance): when new vitals
  replace old ML/DL evidence, conclusions that no longer hold disappear (`retracted (no longer derivable): …` in the traces).
* **Resolution** (`resolution_prove`): the KB is converted to clauses (rule `A∧B→C` ⇒ `¬A∨¬B∨C`), the query is negated, and the
  empty clause is searched with set-of-support, unit preference, standardising apart, tautology/duplicate removal and arithmetic
  simplification. The trace lists every resolvent with its parents and unifier, e.g. for `RequiresICU(P1)?`:
  ```
  (1) DL_Risk(P1,Critical,0.95)   (2) CriticalRisk(v0) ∨ ¬DL_Risk(v0,Critical,v1) ∨ ¬GE(v1,0.8)   (3) ¬CriticalRisk(v0) ∨ RequiresICU(v0)
  (4) ¬RequiresICU(P1) [negated query]   (5) ¬CriticalRisk(P1) from (4),(3)   (6) ¬DL_Risk(P1,Critical,v0) ∨ ¬GE(v0,0.8) from (5),(2)
  (7) □ from (6),(1) {v0/0.95}
  ```
  If the query does not follow (e.g. `RequiresICU(P2)`) the engine reports saturation without □ instead of a bare `False`.
  A test checks that resolution agrees with forward chaining on every derived fact and rejects the non-derivable ones.
* **Rules (31)** group into: clinical-style knowledge (`ChestPain ∧ LowBloodPressure → HighRisk`, `HighRisk → RequiresUrgentEvaluation`);
  **learning integration** (`DL_Risk(x,Critical,p) ∧ GE(p,0.8) → CriticalRisk(x)`, `ML_Risk(x,High,p) ∧ GE(p,0.6) → MLHighRisk(x)`, and a
  corroboration rule `HighRisk ∧ MLHighRisk ∧ VeryLowOxygen → CriticalRisk`); **requirements for Search** (`CriticalRisk → RequiresICU →
  RequiresNurse, RequiresDoctor`, `HighRisk → RequiresEmergencyBed`, `LowRisk → RequiresExamRoom`, priorities); **staffing**
  (`HasSymptom ∧ SpecialistFor → RequiresSpecialist → Qualified(d,x)`, generalist `CoverAvailable`).
  Confidence thresholds (0.8 critical, 0.6 high, 0.5 low/medium) are the knob that controls how much the symbolic layer trusts the learners.
* **Limitations**: no negation-as-failure, no functions, resolution is complete here only because the KB is Horn and function-free;
  closed-world assumptions are made explicitly in perception (e.g. `GeneralComplaint(x)` is asserted when no specialist symptom exists).

## 3. Block 3 — Machine Learning and Deep Learning (`data_gen.py`, `ml_model.py`, `dl_model.py`)
*What can the agent learn, and how does it enter reasoning?*

### 3.1 Data (synthetic — an explicit limitation)
No real, redistributable dataset provides vitals + symptoms + 4-level risk + short time series. Two datasets are therefore simulated
(8 000 patients each, seeds fixed). Vitals are drawn from a mixture of stable / unwell / seriously-ill patients; the risk label is the level
of a **NEWS2-inspired early-warning score** (+ symptom and age terms) **plus Gaussian label noise** (σ = 1.3) standing for unobserved
factors. For sequences, the label is the level of *current score + 1.5 × score increase over the 5 readings*, i.e. a patient who is
getting worse quickly is riskier than one who is stable at the same values. Consequently the models learn a **simulated** risk
function; reported scores measure how well they recover it, **not** clinical validity.

| Dataset | Low | Medium | High | Critical |
|---|---|---|---|---|
| Static (structured) | 5 012 | 1 471 | 1 257 | 260 (3 %) |
| Sequences | 4 455 | 1 274 | 1 215 | 1 056 |

### 3.2 Machine Learning — structured state → risk
Features: age, HR, SBP, SpO2, temperature, RR + 5 symptom flags. Stratified 80/20 split; model **selection by 5-fold CV macro-F1 on the
training part only**, test set used once. Class imbalance is handled with `class_weight="balanced"`.

| Model | CV macro-F1 | Test accuracy | Test macro-F1 | Under-triage* |
|---|---|---|---|---|
| Decision tree | 0.633 | 0.779 | 0.624 | 6.6 % |
| **Random forest (selected)** | **0.743** | 0.837 | 0.731 | 5.0 % |
| Logistic regression | 0.715 | 0.819 | 0.725 | 3.9 % |
| k-NN (k=15) | 0.653 | 0.837 | 0.695 | 10.4 % |
| SVM (RBF) | 0.705 | 0.826 | 0.718 | 4.4 % |

\*share of test patients predicted *lower* than their true level (the dangerous error). Random forest was chosen because the score has
interactions and thresholds (trees capture them), it beat the others in CV, and it gives probabilities and feature importances
(`outputs/ml_feature_importance.png`: SpO2, RR, SBP, HR, temperature dominate, matching the generator). Per-class recall of the selected
model: Low 0.88, Medium 0.80, High 0.79, **Critical 0.48** (precision 0.66): the rare, noisy critical class is the weak point, which is a
reason for the rules and the DL model to add evidence. Confidence is informative: predictions with p ≥ 0.9 are right 99.7 % of the time,
those with p in [0.5, 0.7) only 64 %.
Confusion matrices: `outputs/confusion_matrices.png`.

### 3.3 Deep Learning — vital-sign sequence → trajectory-aware risk
A **GRU** (hidden 48, 9 652 parameters) reads the last 5 readings of HR, SBP, SpO2, RR, temperature (normalised) and the patient's age,
trained with class-weighted cross-entropy, Adam, early stopping on a validation split (best epoch 28; curve: `outputs/gru_training_curve.png`).

| Model on the same 1 600 test sequences | Accuracy | Macro-F1 | Recall High | Recall Critical | Under-triage |
|---|---|---|---|---|---|
| RF on the **last reading only** (what the ML component sees) | 0.704 | 0.585 | 0.27 | 0.64 | 11.7 % |
| RF on the flattened 5 readings | 0.803 | 0.752 | 0.68 | 0.79 | 7.4 % |
| **GRU** | 0.801 | **0.753** | 0.76 | 0.80 | **6.4 %** |

Reading: the snapshot misses the trajectory (macro-F1 0.585) — **temporal information is what the DL component adds**. A flattened-input
random forest recovers almost the same accuracy on 5 readings, so on this small, synthetic, fixed-length problem the GRU is *not* superior to a
well-fed tabular model; its practical advantages are a compact summary of variable-length histories and better recall of the High class.
We keep it because the project asks for sequence analysis, and say so rather than claim a win.

**Roles.** ML = evidence from the *current* structured state (also available for patients without history); DL = evidence from the *evolution*
(only when ≥5 readings exist). The handout's P1 shows the complementarity: ML says **High (p=0.66)**, DL says **Critical (p=0.95)**
(test `test_dl_sees_trend_that_a_snapshot_cannot`: identical current vitals, different history ⇒ identical ML output, different DL output).

### 3.4 Integration and limitations
Predictions become facts `ML_Risk(P1,High,0.66)` and `DL_Risk(P1,Critical,0.95)` (probability rounded to 2 decimals) in the KB at each
deliberation; stale predictions are replaced whenever a patient's vitals change. Limitations: synthetic data and labels (circular validity),
no external validation, 5 symptom flags only, a fixed 5-step window, imbalance (rare critical class), probability calibration only checked
coarsely, single seed, no uncertainty quantification beyond softmax/forest probabilities, and models could amplify biases in real data.

## 4. Block 4 — Search for resource allocation (`search.py`)
*Which valid allocation should the agent choose?*

* **Input from Block 2**: for every revisable patient a `Need` — priority (Critical 8, High 4, Medium 2, Low 1; scaled by `1+severity`, severity =
  expected risk level from the ML/DL probabilities), bed class (ICU / ER / EXAM), doctor/nurse required, doctors that are `Qualified`, and
  generalists that can `CoverAvailable`.
* **State**: `(i, usage)` — patients taken in priority order, counts of consumed ICU beds, ER beds, exam rooms, doctors per specialty,
  nurses. **Actions**: `Allocate(patient, bed class, doctor specialty, nurse?)` (macro for `AssignDoctor` + `AssignNurse` + `Reserve*`) or
  `Defer(patient)`. **Transition**: increment counters, forbidden beyond capacity ⇒ no resource assigned twice. **Goal**: all patients
  decided. Resources of a class are interchangeable, so concrete ids are bound after the search (symmetry breaking keeps branching small).
  The ICU is a hard-reserved class (never used for a patient that does not require it).
* **Cost** (per patient, × weight): exact match 1; ER bed for a patient needing the ICU (**downgrade**) 10; **deferral** 20 (waiting);
  a bed one class above the need 3; specialist used for a General need +1; generalist covering a specialist need +4. It is a
  priority-weighted waiting/mismatch penalty, so the cheapest solution gives scarce resources to the sickest patients and wastes nothing.
  Unmet needs are *penalised, not forbidden*, so the agent always returns the best compromise when overloaded (cf. the dynamic scenarios).
* **Heuristic of A\***: `h = Σ over undecided patients of their cheapest option, ignoring conflicts` — admissible and consistent, hence A\* is
  optimal. A test compares UCS and A\* against exhaustive enumeration on 25 random problems (all equal) and checks `expanded(A*) ≤ expanded(UCS)`.
* **Experiment** (30 random overloaded hospitals per row; `scripts/benchmark_search.py`):

| patients | UCS expanded | A* expanded | UCS time (ms) | A* time (ms) | optimal cost (UCS=A*) | FCFS cost | FCFS excess |
|---|---|---|---|---|---|---|---|
| 3 | 4.1 | 3.7 | 0.01 | 0.01 | 72.6 | 79.6 | +9.5% |
| 4 | 7.0 | 6.6 | 0.01 | 0.01 | 113.0 | 167.0 | +47.8% |
| 5 | 9.5 | 8.8 | 0.01 | 0.01 | 187.7 | 270.8 | +44.2% |
| 6 | 12.6 | 11.6 | 0.02 | 0.02 | 251.7 | 357.3 | +42.0% |
| 7 | 19.3 | 18.1 | 0.03 | 0.02 | 339.8 | 433.4 | +27.5% |
| 8 | 27.9 | 26.7 | 0.04 | 0.04 | 428.0 | 549.0 | +28.3% |

  UCS and A\* always return the same optimal cost; A\* expands slightly fewer nodes. The gain is small because duplicate-state pruning and
  symmetry breaking already make the problem easy; it would grow with more patients and more conflict. The FCFS baseline (arrival order, no
  look-ahead, no priorities) pays 9–48 % more cost, which shows that the *search*, not only the rules, matters for quality.

## 5. Block 5 — Planning (`planner.py`)
*In which order should the chosen configuration be realised?*

* **Search vs Planning.** Search picks a *state* (who gets which resources); Planning finds an *action sequence* that turns the current state into it.
* **STRIPS schemas** with preconditions/effects and variables: `AssignDoctor(p,d)` (pre `PatientWaiting(p)`, `Available(d)`, `Qualified(d,p)`; add
  `DoctorAssigned(p,d)`; delete `Available(d)`), `AssignGeneralistCover`, `AssignNurse`, `ReserveICUBed(p,b)` (pre `CriticalRisk(p)` — a fact derived by Block 2
  — and `Available(b)`), `ReserveERBed`, `ReserveExamRoom`, `UrgentEvaluation` (pre `DoctorAssigned`, `RequiresUrgentEvaluation`), `RoutineEvaluation`,
  `NurseTriage`, `TransferPatient(p,b)` (pre `Reserved(p,b)`, `Evaluated(p)`), `StartMonitoring` (pre `InBed`, `HasMonitor`), `Reevaluate`.
  Schemas are grounded by unifying preconditions with the state (same matcher as Block 2); `Alloc*` facts restrict the domain to Search's result.
* **Algorithm**: forward A\* over the dynamic literals with the goal-count heuristic (admissible: each action achieves ≤ 1 goal literal);
  the plan is then list-scheduled so higher-priority patients' actions come first, and **independently validated** by simulating it on the
  facts (`validate_plan` reports the first violated precondition or unmet goal). Causal links (`step 5 needs steps 3, 4`) are printed.
* **Result** for P1 (ICU): `AssignDoctor(P1,D1) → AssignNurse(P1,N1) → ReserveICUBed(P1,ICU1) → UrgentEvaluation(P1,D1) → TransferPatient(P1,ICU1)
  → StartMonitoring(P1,ICU1) → Reevaluate(P1,D1)`, followed by the plans of P2 and P3. Tests assert the ordering constraints of the handout and that
  shuffled or truncated plans are rejected. The executor re-checks each action's preconditions against the live environment before applying it.

## 6. Block 6 — The integrated, adaptive agent (`agent.py`)
Cycle in `EmergencyAgent.deliberate`: rollback of uncommitted reservations → refresh ML/DL evidence (only for patients whose vitals changed) → rebuild
KB → forward chaining and explanations → extract `Need`s → search (UCS, A\*, FCFS shown, A\* used) → plan → validate. `run` then executes the plan
one action at a time; scheduled events change the environment; `react` detects the change (environment version differs; remaining plan checked
for validity), then the agent reconsiders everything. A patient who is already **in a bed is committed** (not preempted); patients with only a
reservation are re-decided, with evaluations already performed kept.

Five scenarios (full transcripts in `outputs/demo_*.txt`):

| Scenario | What happens | Agent behaviour |
|---|---|---|
| `end_to_end` (handout) | P1 chest pain/dyspnoea/low BP/SpO2 87 with worsening history; P2 fever; P3 abdominal pain; 2 doctors, 2 ER beds, 1 ICU bed | ML(P1)=High 0.66, DL(P1)=Critical 0.95 ⇒ `CriticalRisk`, `RequiresICU`, `RequiresUrgentEvaluation`; ML(P2)=Medium 0.79, ML(P3)=Low 1.00. Search: P1→ICU1+D1(cardiologist)+N1, P2→ER1+D2, P3→EX1+N2 (cost 19.47, UCS=A\*). 15-step validated plan, executed |
| `dynamic_icu_lost` | before P1's transfer **ICU1 fails and a second critical patient P4 arrives** | P1's reservation is lost; plan detected **INVALID** (`Reserved(P1,ICU1)` missing). Re-reasoning ⇒ two ICU needs, zero ICU beds. New allocation (cost 435.05 vs FCFS 482.12): P4→ER1+D1 and P1→ER2+D2 (generalist cover, no cardiologist left) both flagged *downgrade*, P2 deferred, P3 unchanged. New plan executed |
| `dynamic_new_critical` | P4 (ML Critical 0.92, DL Critical 1.00) arrives while P1 only holds the ICU reservation | Plan still executable but decision re-examined: ICU1 goes to the more severe P4, P1 is downgraded to ER1 with generalist cover, P2 deferred (cost 291.17 vs FCFS 339.22) |
| `dynamic_deterioration` | new readings of P2 (tachycardia, hypotension, SpO2 86) | ML Medium→Critical (0.50), DL High→Critical (1.00): outdated evidence and `HighRisk(P2)`, `RequiresEmergencyBed(P2)` retracted; `RequiresICU(P2)` derived; ICU1 moves to P2, P1 is downgraded (cost 175.78) |
| `dynamic_icu_restored` | ICU1 is out of service at planning time, comes back before P1 is transferred | first plan puts P1 in ER1 (downgrade, cost 162.38); after the repair the agent re-plans and upgrades P1 to ICU1 (cost 19.47) |

Observations: (i) the decision is never taken by one component — in the minimal KB of the Block-2 showcase, withdrawing the DL fact makes `RequiresICU(P1)` non-derivable (step 4). In the full agent the corroboration rule R11 (`HighRisk ∧ MLHighRisk ∧ VeryLowOxygen`) would also reach `CriticalRisk(P1)`, so for the handout's P1 the DL evidence is redundant rather than unique; `dynamic_deterioration` (P2 has no symptoms, so only the learners can escalate it) is the case where learned evidence alone changes the decision;
(ii) when the hospital is overloaded the agent degrades gracefully and *says* what was downgraded/deferred; (iii) the same code path handles all events.

## 7. Verification
`python -m pytest -q tests` → 24 tests: unification cases; deduction/arithmetic gating/retraction/variable queries; resolution = forward chaining; UCS and A\* optimal vs brute force;
no resource used twice; plan ordering and validator; ML/DL behaviour (including the trend-vs-snapshot test); the five scenarios end to end (re-plan counts, invalid-plan
detection, no precondition failure at execution, no double booking at the end).

## 8. Limitations and possible extensions
* Synthetic data/labels and illustrative medical rules; no clinical validity. A real project would use a credentialed dataset (e.g. MIMIC) and clinician-written rules.
* A patient already in a bed is never preempted or re-escalated (e.g. a patient in an ER bed who deteriorates while the ICU is full).
* Search is single-shot per decision (no time dimension, durations or doctor workloads); costs are hand-set and not tuned on data.
* Resolution handles Horn clauses without negation; no probabilistic reasoning over the learned confidences beyond thresholds.
* The DL model is not better than a tabular baseline on this data; fixed 5-step window; one training seed.
* No GUI; the REPL/JSON interface covers the "structured interface" requirement.

## 9. Audit against the handout and simplification
The project was audited block by block against the handout (`GL4_Integrated_AI_Agent_Emergency_Management_Project.pdf`) and then simplified without changing any decision.

| Handout requirement | Where | Status |
|---|---|---|
| B1 entities/state/objectives, structured interface, state updates | `environment.py`, `cli.py`, `scenarios/` | met (JSON + CLI + REPL; add patient, break resource, new vitals) |
| B2 rules, deduction, unification, resolution with trace, ML/DL facts feed the rules | `logic.py`, `rules.py` | met |
| B3 dataset, preprocessing, ≥1 ML model, metrics, limitations; DL on sequences; ML vs DL roles | `data_gen.py`, `ml_model.py`, `dl_model.py` | met (5 ML models, GRU, baselines) |
| B4 state-space formulation, ≥2 strategies (UCS, A\*), heuristic, comparison | `search.py`, `scripts/benchmark_search.py` | met; goal test is relaxed on purpose (unmet needs are costed, not forbidden) so an overloaded hospital still gets a best compromise |
| B5 preconditions/effects, ordered valid plan, Search ≠ Planning | `planner.py` | met (independent validator) |
| B6 integrated loop, ≥1 complete and ≥1 dynamic scenario, replanning | `agent.py` | met (1 complete + 4 dynamic) |
| Not a medical tool | README, REPORT, CLI banner | met (simulation banner printed by every command) |

Simplifications made. I checked that behaviour did not change: same allocations, costs and plans in all five scenarios, same benchmark costs, same dataset hashes, same GRU result on retraining, 24 tests passing.
* Removed the backward-chaining (SLD) prover. Forward chaining already covers deduction and resolution covers formal inference with a trace, and the handout doesn't ask for a third engine.
* Flattened the resolution loop. Nested loops with chained `break`s became one generator of resolvents plus a short main loop, and two copies of the renaming code became one.
* Search: each option now carries its resource requirements, so `applicable` is a plain capacity check. The generalist-cover flag is stored instead of re-derived, and the A* loop keeps a linked path instead of parent tuples.
* Agent: `deliberate` is split into evidence, `_update_kb`, search, plan and `_report_changes`. `react` and `_react` are merged, and `run` has one event branch instead of two.
* ML/DL: `train()` no longer writes files and returns `(model, report)`; the scripts do the saving. `RiskML.load()` and `RiskDL.load()` replace the optional-bundle constructors. The per-model metric files were duplicates of `outputs/model_evaluation.json` and are deleted.
* Data generation: the clipping rules are written once (`BOUNDS`) and the random stream is unchanged.
* Dead code removed: `to_dict`, `copy`, `committed`, `subst_term`, unused parameters and imports, and the `runpy` train command. The benchmark no longer imports from the test suite, and `Environment.with_capacity` replaces three hand-written hospitals.
* Reproducibility fix: the planner iterated a `frozenset`, so its "states expanded" count changed with `PYTHONHASHSEED`. Facts are now ordered. The plans themselves were never affected.
* Package size went from 2,142 to 1,992 lines. Retraining on a different scikit-learn build gave a random-forest test accuracy of 0.835 instead of the committed model's 0.837 (the GRU was identical). The reported figures are those of the committed model files.

## 10. Mapping to the handout
Block 1 §1 · Block 2 §2 (+ `outputs/block2_reasoning_demo.txt`) · Block 3 §3 (+ figures) · Block 4 §4 · Block 5 §5 · Block 6 §6 · complete scenario: `end_to_end` ·
dynamic scenarios: four, each with invalidation/adaptation · ML vs DL roles explained in §3.3 · evaluation metrics, limitations: §3 and §8.
