from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).parent / "data"

df = pd.read_csv(DATA_DIR / "sign_mnist_train.csv")
print(df.shape)
print("classes:", df["label"].nunique())

fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for ax, (_, row) in zip(axes.flat, df.head(10).iterrows()):
    ax.imshow(row.drop("label").values.reshape(28, 28), cmap="gray")
    ax.set_title(f"label {int(row['label'])}")
    ax.axis("off")
plt.show()