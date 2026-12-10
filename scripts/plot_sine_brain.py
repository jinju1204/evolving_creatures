import torch
import matplotlib.pyplot as plt

SEEDS = [0, 1, 2]
COLORS = {"sine": "#2a6fdb", "brain": "#e0542e"}
LABELS = {"sine": "Fixed rhythm (sine)", "brain": "Evolved brain (GRU)"}

plt.figure(figsize=(7, 4.5))
for name in ["sine", "brain"]:
    runs = torch.tensor([torch.load(f"results/runs/{name}_{s}_scores.pt") for s in SEEDS])   # (3, 30)
    mean = runs.mean(dim=0)
    gens = range(len(mean))
    plt.fill_between(gens, runs.min(dim=0).values, runs.max(dim=0).values,
                     color=COLORS[name], alpha=0.15)
    plt.plot(gens, mean, color=COLORS[name], linewidth=2, label=LABELS[name])

plt.xlabel("Generation")
plt.ylabel("Best distance in 10 s (m)")
plt.title("Flat ground: fixed rhythm vs evolved brain (3 runs each)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/compare_sine_brain.png", dpi=150)
print("saved: results/figures/compare_sine_brain.png")