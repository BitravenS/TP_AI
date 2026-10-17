"""Generate Lab_1.ipynb (code + explanations). Interpretations that quote numbers live in INTERP."""
import json, sys
import nbformat as nbf

INTERP = json.load(open("interp.json")) if len(sys.argv) > 1 else {}
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
def interp(key, default="*(interpretation added after running)*"):
    md(INTERP.get(key, default))

md("""
# Lab N°1 — Machine Learning (GL4, INSAT)
**Supervised learning workflow on the Iris dataset: KNN vs Logistic Regression**

Notebook organised according to the exercises of the handout (questions numbered 1–39).
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

RANDOM_STATE = 42   # fixed seed -> reproducible split (same split for KNN and LogReg)
pd.set_option("display.width", 120)
""")

md("# Part 1 — Exploring and Preparing the Iris Dataset\n## Exercise 1 — Loading and inspecting the dataset")
md("**Q1.** Load `iris.csv` into a DataFrame.")
code("""
df = pd.read_csv("iris.csv")
""")
md("**Q2.** Shape, column names / dtypes, first three rows.")
code("""
print("Shape:", df.shape)
print("\\nColumn names:", list(df.columns))
print("\\nData types:\\n", df.dtypes)
df.head(3)
""")
md("**Q3.** Number of observations; numerical vs categorical columns.")
code("""
print("Number of observations:", len(df))
num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = df.select_dtypes(exclude="number").columns.tolist()
print("Numerical columns :", num_cols, " (Id is only an identifier, not a feature)")
print("Categorical columns:", cat_cols)
""")
md("**Q4.** Missing values / NaN check.")
code("""
print(df.isna().sum())
print("\\nTotal missing values:", int(df.isna().sum().sum()))
print("Dataset contains missing values:", bool(df.isna().any().any()))
print("Duplicated rows (ignoring Id):", int(df.drop(columns="Id").duplicated().sum()))
""")
interp("ex1")

md("## Exercise 2 — Descriptive statistics and class distribution")
md("**Q5.** Descriptive statistics of the four features.")
code("""
features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
df[features].describe()
""")
md("**Q6.** Observations per species.")
code("""
df["Species"].value_counts()
""")
md("**Q7.** Descriptive statistics per species.")
code("""
df.groupby("Species")[features].describe().T
""")
code("""
# Compact view of the means/std, easier to read for Q8
df.groupby("Species")[features].agg(["mean", "std"]).round(3)
""")
code("""
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, f in zip(axes, features):
    df.boxplot(column=f, by="Species", ax=ax, grid=False)
    ax.set_title(f); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=20)
plt.suptitle("Feature distribution per species"); plt.tight_layout(); plt.show()
""")
md("**Q8.** Which features distinguish the species?")
interp("q8")

md("## Exercise 3 — DataFrame and numerical data manipulation")
md("**Q9.** Copy the DataFrame and drop `Id`.")
code("""
df_clean = df.copy()
if "Id" in df_clean.columns:
    df_clean = df_clean.drop(columns="Id")
print(df_clean.columns.tolist(), df_clean.shape)
print("df still has Id (copy is independent):", "Id" in df.columns)
""")
md("**Q10.** First four cells using row and column labels (`.loc`).")
code("""
# 'first four cells' = the first row, first four columns of the cleaned frame
# (label-based access: row label 0, column labels from SepalLengthCm to Species)
print(df_clean.loc[0, ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]])
# Equivalent slice form (loc slices are inclusive on both ends):
df_clean.loc[0, "SepalLengthCm":"PetalWidthCm"]
""")
md("**Q11–12.** 5×5 identity matrix → SciPy CSR sparse matrix.")
code("""
eye = np.eye(5)
eye_csr = sparse.csr_matrix(eye)
print("Dense matrix:\\n", eye)
print("\\nCSR representation:\\n", eye_csr)
print("\\nCSR internals -> data:", eye_csr.data, "| indices:", eye_csr.indices, "| indptr:", eye_csr.indptr)
print("Stored values:", eye_csr.nnz, "instead of", eye.size)
""")
interp("ex3")

md("# Part 2 — K-Nearest Neighbors Classification\n## Exercise 4 — Preparing training and test data")
code("""
X = df_clean[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]   # Q13 (no Id!)
y_raw = df_clean["Species"]                                                         # Q14
label_map = {"Iris-setosa": 0, "Iris-versicolor": 1, "Iris-virginica": 2}           # Q15
class_names = list(label_map)
y = y_raw.map(label_map)
assert y.notna().all()
print(y.value_counts().sort_index())
""")
code("""
# Q16-17: 80/20 split, fixed random_state. stratify=y keeps the 40/40/40 class balance
# in both sets (not required by the handout, but it removes a source of variance).
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
for name, a in [("X_train", X_train), ("X_test", X_test), ("y_train", y_train), ("y_test", y_test)]:
    print(f"{name}: {a.shape}")
print("\\nClass counts train:", y_train.value_counts().sort_index().tolist(),
      "| test:", y_test.value_counts().sort_index().tolist())
""")

md("## Exercise 5 — Building and evaluating a KNN classifier")
code("""
knn5 = KNeighborsClassifier(n_neighbors=5)    # Q18
knn5.fit(X_train, y_train)                    # Q19
y_pred_knn5 = knn5.predict(X_test)            # Q20
acc_knn5 = accuracy_score(y_test, y_pred_knn5)  # Q21
print(f"KNN (k=5) test accuracy: {acc_knn5:.4f}  ({int(round(acc_knn5*len(y_test)))}/{len(y_test)} correct)")
""")
code("""
# Q22: confusion matrix
cm_knn5 = confusion_matrix(y_test, y_pred_knn5)
print(cm_knn5)
ConfusionMatrixDisplay(cm_knn5, display_labels=class_names).plot(cmap="Blues", xticks_rotation=20)
plt.title("KNN (k=5) — confusion matrix"); plt.show()
""")
interp("ex5")

md("## Exercise 6 — Effect of k")
code("""
# Q23-24
ks = range(1, 21)
acc_by_k = {}
for k in ks:
    m = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    acc_by_k[k] = accuracy_score(y_test, m.predict(X_test))
pd.Series(acc_by_k, name="test_accuracy").rename_axis("k").to_frame().T.round(4)
""")
code("""
# Q25: plot
plt.figure(figsize=(7, 4))
plt.plot(list(acc_by_k), list(acc_by_k.values()), marker="o")
plt.xticks(list(ks)); plt.xlabel("k (number of neighbours)"); plt.ylabel("Test accuracy")
plt.title("KNN: test accuracy vs k"); plt.grid(alpha=.3); plt.show()
""")
code("""
# Q26: best k. max() on ties would silently pick the first; list all ties explicitly.
best_acc = max(acc_by_k.values())
best_ks = [k for k, a in acc_by_k.items() if a == best_acc]
best_k = best_ks[0]   # smallest k among ties (simplest/most flexible; see discussion)
print(f"Highest test accuracy: {best_acc:.4f}, reached for k in {best_ks}")
print("Chosen best k (smallest among ties):", best_k)
""")
md("**Q27.** Why does k change performance?")
interp("q27")

md("# Part 3 — Logistic Regression Classification\n## Exercise 7 — Visual exploration")
code("""
# Q28-29
colors = {"Iris-setosa": "tab:blue", "Iris-versicolor": "tab:orange", "Iris-virginica": "tab:green"}
markers = {"Iris-setosa": "o", "Iris-versicolor": "s", "Iris-virginica": "^"}
plt.figure(figsize=(7, 5))
for sp in class_names:
    s = df_clean[df_clean.Species == sp]
    plt.scatter(s.SepalLengthCm, s.PetalWidthCm, c=colors[sp], marker=markers[sp], label=sp, alpha=.8, edgecolor="k")
plt.xlabel("SepalLengthCm"); plt.ylabel("PetalWidthCm"); plt.legend(); plt.grid(alpha=.3)
plt.title("Sepal length vs petal width"); plt.show()
""")
md("**Q30.** Are these two features enough?")
interp("q30")

md("## Exercise 8 — Logistic Regression model")
code("""
# Q31: same X, y and the very same split as for KNN (re-using X_train... guarantees it);
# re-running train_test_split with the same random_state/stratify would give an identical split.
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
assert X_tr2.equals(X_train) and y_te2.equals(y_test)
print("Identical split to the KNN experiment: True")
""")
code("""
logreg = LogisticRegression(max_iter=1000)       # Q32 (max_iter raised to avoid convergence warning)
logreg.fit(X_train, y_train)
y_pred_lr = logreg.predict(X_test)               # Q33
acc_lr = accuracy_score(y_test, y_pred_lr)       # Q34
cm_lr = confusion_matrix(y_test, y_pred_lr)
print(cm_lr)
ConfusionMatrixDisplay(cm_lr, display_labels=class_names).plot(cmap="Greens", xticks_rotation=20)
plt.title("Logistic Regression — confusion matrix"); plt.show()
print(f"Logistic Regression test accuracy (Q35): {acc_lr:.4f}")
""")
interp("ex8")

md("# Part 4 — Comparing the two classifiers\n## Exercise 9")
code("""
# Q36
best_knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_train, y_train)
y_pred_best = best_knn.predict(X_test)
cm_best = confusion_matrix(y_test, y_pred_best)
comparison = pd.DataFrame({
    "Model": ["KNN (k=5)", f"Best KNN (k={best_k})", "Logistic Regression"],
    "Test accuracy": [acc_knn5, accuracy_score(y_test, y_pred_best), acc_lr],
}).set_index("Model")
comparison.round(4)
""")
code("""
# Q37
top = comparison["Test accuracy"].max()
print("Highest accuracy:", round(top, 4), "->", list(comparison.index[comparison["Test accuracy"] == top]))
""")
code("""
# Q38: side-by-side confusion matrices + per-class recall
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, cm, t in [(axes[0], cm_best, f"Best KNN (k={best_k})"), (axes[1], cm_lr, "Logistic Regression")]:
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=20)
    ax.set_title(t)
plt.tight_layout(); plt.show()
recall = pd.DataFrame({"Best KNN": cm_best.diagonal() / cm_best.sum(1),
                       "LogReg": cm_lr.diagonal() / cm_lr.sum(1)}, index=class_names)
recall.round(3)
""")
interp("q37_38")
md("**Q39. Conclusion**")
interp("q39")

md("""
## Robustness check (beyond the handout)
Accuracy on 30 test points moves in steps of 3.33 %, so differences of one flip are not
significant. We repeat the comparison over many random splits and 5-fold cross-validation.
""")
code("""
from sklearn.model_selection import cross_val_score, StratifiedKFold
rows = []
for seed in range(100):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    rows.append({
        "KNN k=5": accuracy_score(yb, KNeighborsClassifier(5).fit(Xa, ya).predict(Xb)),
        "LogReg": accuracy_score(yb, LogisticRegression(max_iter=1000).fit(Xa, ya).predict(Xb)),
    })
rep = pd.DataFrame(rows)
print("Mean / std test accuracy over 100 random 80/20 splits:")
print(rep.agg(["mean", "std", "min", "max"]).round(4))
skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
for name, m in [("KNN k=5", KNeighborsClassifier(5)), ("LogReg", LogisticRegression(max_iter=1000))]:
    s = cross_val_score(m, X, y, cv=skf)
    print(f"5-fold CV {name}: {s.mean():.4f} ± {s.std():.4f}")
""")
nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "Lab_1.ipynb")
