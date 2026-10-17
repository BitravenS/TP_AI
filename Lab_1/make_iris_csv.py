"""Build iris.csv in the layout required by the lab handout from the supplied dataset.

Source: https://gist.github.com/netj/8836201 (saved as iris_gist_source.csv).
The gist uses `sepal.length, ..., variety` with labels Setosa/Versicolor/Virginica and no
identifier; the handout expects Id, SepalLengthCm, SepalWidthCm, PetalLengthCm,
PetalWidthCm, Species with labels Iris-setosa/... so the file is renamed accordingly.
Values are not modified.
"""
import pandas as pd

src = pd.read_csv("iris_gist_source.csv")
df = src.rename(columns={
    "sepal.length": "SepalLengthCm", "sepal.width": "SepalWidthCm",
    "petal.length": "PetalLengthCm", "petal.width": "PetalWidthCm", "variety": "Species"})
df["Species"] = "Iris-" + df["Species"].str.lower()
df.insert(0, "Id", range(1, len(df) + 1))
df.to_csv("iris.csv", index=False)
print(df.shape, df.Species.value_counts().to_dict())
