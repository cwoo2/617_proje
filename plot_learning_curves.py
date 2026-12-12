"""Plot learning curves from results/{library,custom}_seed0.csv -> results/learning_curves.png"""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(name):
    rows = list(csv.DictReader(open(f"results/{name}_seed0.csv")))
    return (
        [int(r["epoch"]) for r in rows],
        [float(r["train_acc"]) * 100 for r in rows],
        [float(r["test_acc"]) * 100 for r in rows],
        [float(r["train_loss"]) for r in rows],
    )


fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for name, style in [("library", "-"), ("custom", "--")]:
    ep, tr, te, loss = load(name)
    axes[0].plot(ep, te, style, label=f"{name} test")
    axes[0].plot(ep, tr, style, alpha=0.35, label=f"{name} train")
    axes[1].plot(ep, loss, style, label=name)

axes[0].set_xlabel("epoch")
axes[0].set_ylabel("accuracy (%)")
axes[0].set_title("Accuracy (200 epochs, seed 0)")
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("train loss")
axes[1].set_title("Training loss")
axes[1].legend()
axes[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig("results/learning_curves.png", dpi=200)
print("wrote results/learning_curves.png")
