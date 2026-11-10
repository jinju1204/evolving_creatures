import torch
from physics import Body, step, DT
from genome import random_gene, decode_gene, reproduce
import math
import statistics
import random
import matplotlib.pyplot as plt
from multiprocessing import Pool
torch.set_num_threads(1)  

EVAL_TIME = 10
POP_SIZE = 50
MAX_GEN = 30
ELITE_SIZE = 10
MAX_DIST = 100

def simulate(body):

    loc = body.points
    start = loc[:,0].sum()/len(loc)
    vel = torch.zeros_like(body.points)

    with torch.no_grad():
        for k in range(int(EVAL_TIME/DT)):
            t = k*DT
            vel, loc = step(body, vel, loc, t)

    end = loc[:,0].sum()/len(loc)

    return (end-start).item()


def evaluate(genome):

    body = decode_gene(genome)
    if body is None: return -100

    result = simulate(body)
    if not abs(result) <= MAX_DIST: return -100

    return result

def evolve():

    population = [random_gene() for _ in range(POP_SIZE)]
    scores = []

    with Pool() as pool:
        for gen in range(MAX_GEN):
            evaluation = pool.map(evaluate, population)
            print("세대:",gen,"최고 점수:",max(evaluation),"중앙값:",statistics.median(evaluation))
            scores.append(max(evaluation))
            pair = sorted(zip(population,evaluation), key = lambda x: x[1], reverse=True)

            if gen == MAX_GEN-1: break

            elites = [genome for genome,score in pair[:ELITE_SIZE]]
            children = [reproduce(random.choice(elites)) for _ in range(POP_SIZE-ELITE_SIZE)]

            population = elites + children

    return scores, [genome for genome,score in pair]

if __name__ == "__main__":

    scores, ranked = evolve()
    torch.save(vars(ranked[0]), "best.pt")

    plt.plot(scores, marker="o")
    plt.xlabel("Generation")
    plt.ylabel("Best distance (m)")
    plt.title("Body evolution on flat ground")
    plt.grid(True)
    plt.savefig("evolution.png", dpi=150)
    print("saved: best.pt, evolution.png")