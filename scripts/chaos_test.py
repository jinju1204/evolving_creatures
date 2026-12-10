import torch
from evocreatures.genome import Genome, decode_gene
from evocreatures.evolve import simulate
from evocreatures.terrain import Flat

torch.manual_seed(0)
d = torch.load("results/runs/clock_flat_brain_1_best.pt")

for std in [0, 1e-6, 1e-5, 1e-4, 1e-3]:
    dists = []
    for _ in range(5):
        g = dict(d)
        g["brain"] = d["brain"] + torch.randn_like(d["brain"]) * std
        body, brain = decode_gene(Genome(**g))
        dists.append(simulate(body, Flat, brain))
    print(f"잡음 표준편차 {std:g}: " + ", ".join(f"{x:.2f}" for x in dists))
