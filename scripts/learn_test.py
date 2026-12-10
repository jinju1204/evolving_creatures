import torch
from evocreatures.genome import Genome, decode_gene
from evocreatures.evolve import simulate, live_and_learn
from evocreatures.terrain import Flat

if __name__ == "__main__":
    for lr in [0, 1e-5, 1e-4, 1e-3]:
        d = torch.load("results/runs/clock_flat_brain_1_best.pt")
        body, brain = decode_gene(Genome(**d))

        before = simulate(body, Flat, brain)
        dists = live_and_learn(body, brain, Flat, lr=lr)
        after = simulate(body, Flat, brain)

        print(f"lr {lr:g}: 학습 전 {before:.2f} m / 학습하며 산 10초 {sum(dists):.2f} m / 학습 후 새로 10초 {after:.2f} m")
        print("  창마다 이동 거리:", [round(x, 2) for x in dists])
