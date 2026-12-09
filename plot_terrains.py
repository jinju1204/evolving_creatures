# 지형 4종에서 사인파 vs 뇌 세대별 최고 점수 비교 그림
# 진한 선 = 3회 평균, 띠 = 최소~최대
# 사용법: python plot_terrains.py  → results/figures/compare_terrains.png
import torch
import matplotlib.pyplot as plt

TERRAINS = ["flat", "stairs", "waves", "tunnel"]
TITLES = {"flat": "Flat", "stairs": "Stairs", "waves": "Waves", "tunnel": "Tunnel"}
COLORS = {"sine": "tab:blue", "brain": "tab:orange"}
LABELS = {"sine": "Sine muscles", "brain": "GRU brain"}

fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)

for ax, name in zip(axes, TERRAINS):
    for kind in ["sine", "brain"]:
        runs = torch.tensor([torch.load(f"results/runs/{name}_{kind}_{s}_scores.pt") for s in range(3)])
        gens = range(runs.shape[1])
        ax.plot(gens, runs.mean(dim=0), color=COLORS[kind], label=LABELS[kind])
        ax.fill_between(gens, runs.min(dim=0).values, runs.max(dim=0).values, color=COLORS[kind], alpha=0.2)
    ax.set_title(TITLES[name])
    ax.set_xlabel("Generation")
    ax.grid(True)

axes[0].set_ylabel("Best distance (m)")
axes[0].legend()
plt.tight_layout()
plt.savefig("results/figures/compare_terrains.png", dpi=150)
print("saved: results/figures/compare_terrains.png")
