import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("# Lab N°1: Machine Learning (GL4, INSAT)\nKNN and Logistic Regression on the Iris dataset")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
""")

md("## Part 1: Exploring and preparing the dataset\n### Exercise 1")
code("""
df = pd.read_csv("iris.csv")
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print(df.dtypes)
df.head(3)
""")
code("""
print("Observations:", len(df))
print("Numerical:", df.select_dtypes(include="number").columns.tolist())
print("Categorical:", df.select_dtypes(exclude="number").columns.tolist())
print(df.isna().sum())
print("Total missing:", int(df.isna().sum().sum()))
""")
md("150 rows, 6 columns, no missing values. `Id` is only a row counter, `Species` is the only categorical column.")

md("### Exercise 2")
code("""
features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
df[features].describe()
""")
code("""
df["Species"].value_counts()
""")
code("""
df.groupby("Species")[features].describe().T
""")
code("""
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, f in zip(axes, features):
    df.boxplot(column=f, by="Species", ax=ax, grid=False)
    ax.set_title(f)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
plt.suptitle("")
plt.tight_layout()
plt.show()
""")
md("Petal length and petal width separate the species best. Setosa does not overlap with the other two. Sepal width is the weakest feature.")

md("### Exercise 3")
code("""
df_clean = df.copy()
df_clean = df_clean.drop(columns="Id", errors="ignore")
print(df_clean.columns.tolist(), df_clean.shape)
""")
code("""
df_clean.loc[0, "SepalLengthCm":"PetalWidthCm"]
""")
code("""
eye = np.eye(5)
eye_csr = sparse.csr_matrix(eye)
print(eye)
print(eye_csr)
""")

md("## Part 2: K-Nearest Neighbors\n### Exercise 4")
code("""
X = df_clean[features]
y = df_clean["Species"].map({"Iris-setosa": 0, "Iris-versicolor": 1, "Iris-virginica": 2})
class_names = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=67, stratify=y)
for name, a in [("X_train", X_train), ("X_test", X_test), ("y_train", y_train), ("y_test", y_test)]:
    print(name, a.shape)
""")

md("### Exercise 5")
code("""
knn5 = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)
y_pred_knn5 = knn5.predict(X_test)
acc_knn5 = accuracy_score(y_test, y_pred_knn5)
cm_knn5 = confusion_matrix(y_test, y_pred_knn5)
print("Accuracy:", round(acc_knn5, 4))
ConfusionMatrixDisplay(cm_knn5, display_labels=class_names).plot(cmap="Blues", xticks_rotation=20)
plt.show()
""")
md("28 out of 30 correct. One versicolor was predicted as virginica and one virginica as versicolor. With only 30 test points, one mistake costs 3.3 points.")

md("### Exercise 6")
code("""
ks = range(1, 21)
acc_by_k = {}
for k in ks:
    m = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    acc_by_k[k] = accuracy_score(y_test, m.predict(X_test))
pd.Series(acc_by_k, name="accuracy").rename_axis("k").to_frame().T.round(4)
""")
code("""
plt.figure(figsize=(7, 4))
plt.plot(list(acc_by_k), list(acc_by_k.values()), marker="o")
plt.xticks(list(ks))
plt.xlabel("k")
plt.ylabel("Test accuracy")
plt.grid(alpha=.3)
plt.show()
""")
code("""
best_acc = max(acc_by_k.values())
best_ks = [k for k, a in acc_by_k.items() if a == best_acc]
best_k = best_ks[0]
print("Best accuracy:", best_acc, "for k in", best_ks)
""")
md("Accuracy goes from 0.90 (k from 1 to 4) to 0.967, and many values of k tie for the best score, so the exact choice is not meaningful on 30 test points. Very small k follows noise.")

md("## Part 3: Logistic Regression\n### Exercise 7")
code("""
colors = {"Iris-setosa": "tab:blue", "Iris-versicolor": "tab:orange", "Iris-virginica": "tab:green"}
markers = {"Iris-setosa": "o", "Iris-versicolor": "s", "Iris-virginica": "^"}
plt.figure(figsize=(7, 5))
for sp in class_names:
    s = df_clean[df_clean.Species == sp]
    plt.scatter(s.SepalLengthCm, s.PetalWidthCm, c=colors[sp], marker=markers[sp], label=sp, alpha=.8, edgecolor="k")
plt.xlabel("SepalLengthCm")
plt.ylabel("PetalWidthCm")
plt.legend()
plt.grid(alpha=.3)
plt.show()
""")
md("Setosa is isolated. Versicolor and virginica overlap around sepal length 6 to 7 cm, so these two features alone are not enough.")

md("### Exercise 8")
code("""
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X, y, test_size=0.2, random_state=67, stratify=y)
assert X_tr2.equals(X_train) and y_te2.equals(y_test)
logreg = LogisticRegression(max_iter=1000).fit(X_train, y_train)
y_pred_lr = logreg.predict(X_test)
acc_lr = accuracy_score(y_test, y_pred_lr)
cm_lr = confusion_matrix(y_test, y_pred_lr)
print("Accuracy:", round(acc_lr, 4))
ConfusionMatrixDisplay(cm_lr, display_labels=class_names).plot(cmap="Greens", xticks_rotation=20)
plt.show()
""")
md("28 out of 30 correct, with the same two mistakes as KNN with k=5.")

md("## Part 4: Comparison\n### Exercise 9")
code("""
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
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, cm, t in [(axes[0], cm_best, f"Best KNN (k={best_k})"), (axes[1], cm_lr, "Logistic Regression")]:
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=20)
    ax.set_title(t)
plt.tight_layout()
plt.show()
pd.DataFrame({"Best KNN": cm_best.diagonal() / cm_best.sum(1), "LogReg": cm_lr.diagonal() / cm_lr.sum(1)}, index=class_names).round(3)
""")
md("KNN with k=5 and Logistic Regression tie. The best k (picked on the test set) is one flower better. Setosa is the easiest species and all errors are between versicolor and virginica.")

md("## Many random splits")
code("""
rows = []
for seed in range(100):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    rows.append({
        "KNN k=5": accuracy_score(yb, KNeighborsClassifier(5).fit(Xa, ya).predict(Xb)),
        "LogReg": accuracy_score(yb, LogisticRegression(max_iter=1000).fit(Xa, ya).predict(Xb)),
    })
rep = pd.DataFrame(rows)
print(rep.agg(["mean", "std", "min", "max"]).round(4))
diff = rep["KNN k=5"] - rep["LogReg"]
print("KNN better:", int((diff > 0).sum()), "| tie:", int((diff == 0).sum()), "| LogReg better:", int((diff < 0).sum()))
print("Mean difference:", round(diff.mean(), 4))
""")
code("""
plt.figure(figsize=(5, 4))
plt.boxplot([rep["KNN k=5"], rep["LogReg"]], tick_labels=["KNN k=5", "LogReg"])
plt.ylabel("Test accuracy over 100 splits")
plt.grid(alpha=.3)
plt.show()
""")
code("""
skf = StratifiedKFold(5, shuffle=True, random_state=67)
for name, m in [("KNN k=5", KNeighborsClassifier(5)), ("LogReg", LogisticRegression(max_iter=1000))]:
    s = cross_val_score(m, X, y, cv=skf)
    print(name, round(s.mean(), 4), "+/-", round(s.std(), 4))
""")
md("""
**Conclusion.** Over 100 random splits the two models are practically equal (the mean accuracies differ by well under one point and the spread is larger than that gap). Differences seen on a single split come from the split, not from the model. With 150 samples and well separated classes, both methods reach about 95 to 97 percent.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "Lab_1.ipynb")
