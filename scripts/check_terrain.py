import torch
from torch.nn.utils import parameters_to_vector
from evocreatures.genome import Genome, decode_gene
from evocreatures.brain import Brain
from evocreatures.evolve import simulate
from evocreatures.terrain import TERRAINS

d = torch.load("results/genomes/best_sine.pt")
if "brain" not in d:
    d["brain"] = parameters_to_vector(Brain().parameters()).detach()

for name, terrain in TERRAINS.items():
    body, _ = decode_gene(Genome(**d))
    print(f"{name:7s} 이동 거리: {simulate(body, terrain):.2f}")
