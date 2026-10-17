# Lab 1 — Concepts, Approaches and Detailed Solutions

Companion to [`Lab_1_Report.md`](Lab_1_Report.md). Numbers quoted come from the executed notebook (`random_state=42`).

## 0. The supervised-learning workflow
1. **Inspect** the data (size, types, missing values).
2. **Prepare** it: choose features **X**, target **y**, encode labels.
3. **Split** into train (fit the model) and test (final unbiased evaluation).
4. **Fit** a model on train only; **predict** on test; **evaluate**.
5. **Compare** models on the *same* split.

Rule: the test set must never influence training or model choices, otherwise the reported accuracy is optimistic (**data leakage**).

## 1. Part 1 — Exploring the data
### Loading and inspection (Q1–Q4)
- `pd.read_csv` → DataFrame. `df.shape` = (150, 6); `df.dtypes` shows 5 numeric columns and `Species` as text (categorical).
- `Id` is numeric but *not a measurement*: it is a row counter. If used as a feature, a model could exploit it spuriously (rows are sorted by species, so Id perfectly predicts class on this file — pure artefact that would not generalise). Hence it is dropped.
- `df.isna().sum()` counts NaNs per column; here 0 everywhere. The approach: always report this explicitly, since the remedy (impute/drop) depends on it.

### Descriptive statistics (Q5–Q8)
- `describe()` gives count, mean, std, min, quartiles, max. `groupby("Species")` repeats the computation per class, which is where class-separating information appears.
- **How to read it:** a feature is discriminative when the *between-class* gap in means is large compared to *within-class* std. Petal length: means 1.46 / 4.26 / 5.55 with std ≈ 0.17–0.55 → strong. Sepal width: means 3.43 / 2.77 / 2.97 with std ≈ 0.3–0.4 → weak. Box plots show the same visually; setosa's petal boxes do not touch the others.

### Manipulation (Q9–Q12)
- `df.copy()` creates an independent object, so dropping `Id` does not change `df` (a plain assignment `df2 = df` would be an alias).
- `.loc` is label-based and inclusive: `df_clean.loc[0, "SepalLengthCm":"PetalWidthCm"]`. (Contrast with `.iloc`, position-based, end-exclusive.) "First four cells" is ambiguous; we interpret it as row 0 × the first four columns.
- **Sparse matrices:** `np.eye(5)` is dense (25 floats). CSR (*Compressed Sparse Row*) stores only non-zeros in three arrays: `data=[1,1,1,1,1]`, `indices` (column of each value) `=[0,1,2,3,4]`, and `indptr` (where each row starts in `data`) `=[0,1,2,3,4,5]`. For large mostly-zero data (text bag-of-words) this saves memory and time.

## 2. Part 2 — K-Nearest Neighbours
### Preparation (Q13–Q17)
- **X** = 4 measurement columns (2-D, 150×4); **y** = Species (1-D). Mixing them up (or leaving the target inside X) is the most common beginner bug.
- Label encoding `{setosa:0, versicolor:1, virginica:2}` via `map`. scikit-learn would accept strings, but the lab asks for integers; they are nominal codes, not magnitudes (class 2 is not "twice" class 1).
- `train_test_split(test_size=0.2, random_state=42)` → 120 / 30. A fixed `random_state` fixes the shuffle so results are reproducible. We additionally used `stratify=y` so each set keeps the 1:1:1 class ratio (40 train / 10 test per species). Without it a random 30-sample test set could easily contain e.g. 7/12/11 and make accuracy noisier. This is an addition to the handout and is stated openly.

### The algorithm
KNN stores the training set. To predict a point it computes Euclidean distances to all training points, takes the **k** closest, and returns the majority class. There is no real training phase (a "lazy" learner); cost is paid at prediction time. Distance-based ⇒ **feature scale matters**; Iris features are all in cm with similar ranges so no scaling is needed here, but with mixed units you would standardise (`StandardScaler`, fitted on train only).

### Evaluation (Q18–Q22)
- Accuracy = correct / total = 30/30 = 1.0.
- **Confusion matrix** C[i,j] = number of true-class-i samples predicted as class j. Diagonal = correct; off-diagonal tells *which* classes get confused, something accuracy hides. Ours is diagonal (10,10,10).
- Why 100% should be treated with care: 30 samples → one mistake = 3.3 points; the classes are easy; a different seed gives 0.93–1.0 (see §5).

### Effect of k (Q23–Q27)
Loop k=1…20, fit/score on the same split, store in a dict, plot.
- **k=1**: decision follows single points → low bias, high variance (overfitting). Accuracy 0.967.
- **k=3–5, 9–10**: smoothed enough to ignore isolated noisy points: 1.000.
- **k=20**: neighbourhood (20 of 120 points, ~half of two classes) spans the class boundary → higher bias (underfitting): 0.933.
- Even k allows ties in voting (scikit-learn breaks them by order), so odd k is customary for two competing classes.
- The max is a **tie** (k ∈ {3,4,5,9,10}). `max()` alone would hide that; we list all ties and keep the smallest k, but any is defensible. Honest caveat: choosing k by test accuracy lets the test set influence the model, so the 1.0 is slightly optimistic. Proper protocol: choose k with cross-validation on the training set and touch the test set once.

## 3. Part 3 — Logistic Regression
### Visual exploration (Q28–Q30)
Scatter of SepalLength (x) vs PetalWidth (y), colours *and* markers per species (readable also in grayscale). Setosa forms an isolated cluster; versicolor and virginica form two adjacent clouds that overlap around sepal 6–7 cm / petal width 1.5–1.8. Two features are therefore not enough for perfect 3-class separation; petal length would help most (see box plots).

### The model (Q31–Q35)
- Multiclass Logistic Regression computes a linear score per class, z_c = w_c·x + b_c, turns them into probabilities with **softmax**, p_c = e^{z_c}/Σe^{z_j}, and predicts argmax. Parameters are learned by minimising the (L2-regularised) cross-entropy loss. Decision boundaries are linear (hyperplanes).
- `max_iter=1000`: the default 100 iterations of the lbfgs optimiser can trigger a convergence warning on unscaled data. Scaling features would be an alternative.
- Same split as KNN: guaranteed by reusing `X_train/X_test` (and asserted in the notebook that re-splitting with the same seed gives identical data). Comparing models on different splits would mix model difference with split luck.
- Result: 29/30 = 0.9667, one versicolor predicted virginica — the two classes whose clouds touch.

## 4. Part 4 — Comparison
- Table: KNN k=5: 1.000; best KNN (k=3): 1.000; LogReg: 0.967 → KNN wins by **one sample**.
- Per-class recall (diagonal / row sum): LogReg versicolor 0.90, all others 1.00. Setosa is easiest; versicolor/virginica is the hard pair — consistent with the scatter plot and the statistics of Part 1.
- **Is KNN really better?** The extra check: 100 random splits → KNN 0.968 ± 0.023 vs LogReg 0.966 ± 0.029; 5-fold CV: both 0.967 ± 0.030. A 0.002 gap with std ≈ 0.025 is noise. Correct conclusion: *on Iris, both models perform equally well*; the split-specific ranking is not evidence of superiority.

## 5. Comparing the models conceptually
| | KNN | Logistic Regression |
|---|---|---|
| Type | non-parametric, instance based | parametric, linear |
| Training | none (stores data) | optimisation |
| Prediction cost | high (distances to all points) | very low |
| Boundary | flexible, non-linear | linear |
| Hyper-parameter | k (and distance, scaling) | regularisation C |
| Outputs | vote fractions | calibrated-ish probabilities, coefficients interpretable |
| Sensitive to scale | yes | mildly (optimisation) |

## 6. Methodological checklist (handout §4) and how it was met
- Fixed `random_state` → `RANDOM_STATE = 42` in the split. ✔
- `Id` not a feature → X built from the 4 measurement columns only. ✔
- Training data only for fitting → `.fit(X_train, y_train)` everywhere; test only in `.predict`/metrics. ✔ (with the caveat on selecting k)
- Same split for both models → asserted. ✔
- X vs y clearly separated. ✔
- Plots, confusion matrices and interpretations present, not accuracy alone. ✔

## 7. Reproduce
```bash
pip install pandas numpy scipy matplotlib scikit-learn nbformat nbconvert ipykernel
python make_iris_csv.py                       # creates iris.csv
python build_notebook.py x                    # builds Lab_1.ipynb (x = include interp.json texts)
jupyter nbconvert --to notebook --execute --inplace Lab_1.ipynb
```
