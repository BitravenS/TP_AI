# Lab N°1 — Machine Learning: Report
**GL4 — INSAT · Iris dataset · KNN vs Logistic Regression**

Deliverable notebook: [`Lab_1.ipynb`](Lab_1.ipynb) (fully executed). Deeper explanations: [`Lab_1_Concepts_and_Solutions.md`](Lab_1_Concepts_and_Solutions.md).

## 1. Objective and setup
Apply the supervised-learning workflow (inspect → prepare → split → train → evaluate → compare) with Pandas, NumPy, SciPy, Matplotlib and scikit-learn 1.9.
Setup: `random_state = 42`, 80/20 stratified split (120 train / 30 test, 40/10 per species), `Id` never used as a feature.

> **Data note.** The supplied dataset is the gist <https://gist.github.com/netj/8836201> (saved unchanged as `iris_gist_source.csv`). `make_iris_csv.py` only renames its columns/labels to the layout the handout expects (`Id, SepalLengthCm, …, Species`, `Iris-setosa`, …) and adds the `Id` counter; the 150 measurements are untouched.

## 2. Part 1 — Data exploration (Ex. 1–3)
| Item | Result |
|---|---|
| Shape | 150 × 6 |
| Numerical columns | `Id`, `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm` |
| Categorical column | `Species` |
| Missing values | **None** (0 NaN in every column) |
| Class balance | 50 / 50 / 50 |

Mean per species:

| Species | SepalL | SepalW | PetalL | PetalW |
|---|---|---|---|---|
| setosa | 5.006 | 3.428 | 1.462 | 0.246 |
| versicolor | 5.936 | 2.770 | 4.260 | 1.326 |
| virginica | 6.588 | 2.974 | 5.552 | 2.026 |

![boxplots](figures/boxplots.png)

**Q8.** Petal length/width are the most discriminative features (class means far apart, small within-class spread); setosa is fully separated (petal length ≤ 1.9 cm vs ≥ 3.0 cm). Sepal width is the weakest feature (large overlap).
Ex. 3: `Id` dropped on a copy; `.loc[0, "SepalLengthCm":"PetalWidthCm"]` = 5.1, 3.5, 1.4, 0.2; the 5×5 identity matrix converted to CSR stores 5 non-zeros instead of 25 values.

## 3. Part 2 — KNN (Ex. 4–6)
**Ex. 5 (k = 5):** test accuracy **1.0000 (30/30)**; confusion matrix diagonal `[[10,0,0],[0,10,0],[0,0,10]]`.

![knn5](figures/knn5_confusion.png)

**Ex. 6 — effect of k (1…20):**

| k | 1 | 2 | 3 | 4 | 5 | 6–8 | 9 | 10 | 11–19 | 20 |
|---|---|---|---|---|---|---|---|---|---|---|
| acc | .9667 | .9333 | 1.0 | 1.0 | 1.0 | .9667 | 1.0 | 1.0 | .9667 | .9333 |

![k](figures/knn_accuracy_vs_k.png)

Best accuracy **1.0000** for k ∈ {3, 4, 5, 9, 10} (tie; smallest, k = 3, retained). Small k → noisy/overfit boundary, large k → over-smoothed boundary; accuracy stays within 0.933–1.0 (≤ 2 test points).

## 4. Part 3 — Logistic Regression (Ex. 7–8)
![scatter](figures/scatter_sepal_petal.png)

**Q30.** Sepal length vs petal width isolates setosa but versicolor and virginica overlap (sepal length 6–7 cm, petal width 1.5–1.8 cm): the two features are **not sufficient** for a clean three-class separation.

**Ex. 8:** same split, `LogisticRegression(max_iter=1000)`: accuracy **0.9667 (29/30)**; matrix `[[10,0,0],[0,9,1],[0,0,10]]` — one versicolor predicted as virginica.

![lr](figures/logreg_confusion.png)

## 5. Part 4 — Comparison (Ex. 9)
| Model | Test accuracy |
|---|---|
| KNN (k = 5) | 1.0000 |
| Best KNN (k = 3) | 1.0000 |
| Logistic Regression | 0.9667 |

![cmp](figures/confusion_comparison.png)

- **Q37:** KNN (both versions) is best on this split — by one observation.
- **Q38:** Setosa is easiest (never confused). The only error overall (LogReg) is versicolor → virginica, so versicolor/virginica is the hard pair.
- **Robustness check (extra):** over 100 random stratified 80/20 splits, mean accuracy is 0.968 ± 0.023 (KNN k=5) vs 0.966 ± 0.029 (LogReg); 5-fold CV gives 0.967 ± 0.030 for both. The models are statistically indistinguishable on Iris; the 3.3-point gap is split noise.

## 6. Conclusion (Q39)
- **Data preparation** matters: check NaNs/types, drop the identifier, separate X from y, encode labels, fixed-seed split, train on training data only.
- **KNN** is simple and effective but depends on k and on feature scale; **k** trades variance (small) against bias (large).
- **Logistic Regression** is a linear, probabilistic, interpretable model with comparable accuracy.
- With 30 test samples a single prediction is 3.3 points: single-split rankings must not be over-interpreted. Selecting k on the test set (Ex. 6) is mildly optimistic; cross-validation is the cleaner protocol.

## 7. Files
`Lab_1.ipynb` · `iris.csv` · `iris_gist_source.csv` · `make_iris_csv.py` · `build_notebook.py` + `interp.json` (regenerate the notebook) · `figures/` · this report · `Lab_1_Concepts_and_Solutions.md`.
