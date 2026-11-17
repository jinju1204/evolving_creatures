import torch
from physics import Body, step, DT, sin_signal
from genome import random_gene, decode_gene, reproduce
import math
import statistics
import random
import matplotlib.pyplot as plt
from multiprocessing import Pool
from brain import Brain, HIDDEN_SIZE, sense_body
torch.set_num_threads(1)  

EVAL_TIME = 10
POP_SIZE = 50
MAX_GEN = 30
ELITE_SIZE = 10
MAX_DIST = 100
THINK_INTERVAL = 10

def simulate(body,brain=None):

    loc = body.points
    start = loc[:,0].mean()
    vel = torch.zeros_like(body.points)
    h = torch.zeros(HIDDEN_SIZE)

    with torch.no_grad():
        for k in range(int(EVAL_TIME/DT)):

            if brain is None:
                signal = sin_signal(body,k*DT)
            elif k % THINK_INTERVAL == 0:
                sense = sense_body(body,loc,vel)
                h, output = brain(sense,h)
                signal = output[body.edges_mask].reshape(-1,1)

            vel,loc = step(body,vel,loc,signal)

    end = loc[:,0].mean()

    return (end-start).item()

            


def evaluate(genome):

    body,brain = decode_gene(genome)
    if body is None: return -100

    result = simulate(body,brain)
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
    torch.save(vars(ranked[0]), "best_brain.pt")

    plt.plot(scores, marker="o")
    plt.xlabel("Generation")
    plt.ylabel("Best distance (m)")
    plt.title("Body + brain evolution on flat ground")
    plt.grid(True)
    plt.savefig("evolution_brain.png", dpi=150)
    print("saved: best_brain.pt, evolution_brain.png")