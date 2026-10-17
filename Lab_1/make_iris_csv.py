"""Build iris.csv in the Kaggle/UCI layout expected by the lab (Id + 4 features + Species).

The lab handout requires iris.csv but no copy is shipped with it, so it is
generated from the copy of the dataset bundled with scikit-learn.
"""
import pandas as pd
from sklearn.datasets import load_iris

raw = load_iris(as_frame=True)
df = raw.data.copy()
df.columns = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
df["Species"] = raw.target.map({0: "Iris-setosa", 1: "Iris-versicolor", 2: "Iris-virginica"})
df.insert(0, "Id", range(1, len(df) + 1))
df.to_csv("iris.csv", index=False)
print(df.shape)
