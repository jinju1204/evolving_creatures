import torch
from .physics import Body, step, DT, sin_signal
from .genome import Genome,random_gene, decode_gene, reproduce
import math
import statistics
import random
import matplotlib.pyplot as plt
from multiprocessing import Pool
from functools import partial
from .brain import Brain, HIDDEN_SIZE, sense_body
from .terrain import Flat

torch.set_num_threads(1)  

EVAL_TIME = 10
POP_SIZE = 50
MAX_GEN = 30
ELITE_SIZE = 10
MAX_DIST = 100
THINK_INTERVAL = 10
WINDOW = 300
LR = 1e-3
CLIP = 1.0

def simulate(body,terrain,brain = None):

    loc = body.points
    start = loc[:,0].mean()
    vel = torch.zeros_like(body.points)
    h = torch.zeros(HIDDEN_SIZE)

    with torch.no_grad():
        for k in range(int(EVAL_TIME/DT)):

            if brain is None:
                signal = sin_signal(body,k*DT)
            elif k % THINK_INTERVAL == 0:
                sense = sense_body(body,loc,vel,terrain,k*DT)
                h, output = brain(sense,h)
                signal = output[body.edges_mask].reshape(-1,1)

            vel,loc = step(body,vel,loc,signal,terrain)

    end = loc[:,0].mean()

    return (end-start).item()

            


def evaluate(genome,use_brain,terrain):

    body,brain = decode_gene(genome)
    if body is None: return -100
    if use_brain:
        result = simulate(body,terrain,brain)
    else:
        result = simulate(body,terrain)
    if not abs(result) <= MAX_DIST: return -100

    return result

def evolve(use_brain,terrain):

    population = [random_gene() for _ in range(POP_SIZE)]
    scores = []

    with Pool() as pool:
        for gen in range(MAX_GEN):
            evaluation = pool.map(partial(evaluate,use_brain=use_brain,terrain=terrain), population)
            print("세대:",gen,"최고 점수:",max(evaluation),"중앙값:",statistics.median(evaluation))
            scores.append(max(evaluation))
            pair = sorted(zip(population,evaluation), key = lambda x: x[1], reverse=True)

            if gen == MAX_GEN-1: break

            elites = [genome for genome,score in pair[:ELITE_SIZE]]
            children = [reproduce(random.choice(elites)) for _ in range(POP_SIZE-ELITE_SIZE)]

            population = elites + children

    return scores, [genome for genome,score in pair]

def live_and_learn(body,brain,terrain,lr,window=WINDOW):

    optimizer = torch.optim.Adam(brain.parameters(),lr=lr)

    loc = body.points
    vel = torch.zeros_like(loc)
    h = torch.zeros(HIDDEN_SIZE)
    signal = None
    k = 0
    n_windows = int(EVAL_TIME/DT) // window
    result = []

    for _ in range(n_windows):
        start = loc[:,0].mean()

        for _ in range(window):
            if k % THINK_INTERVAL == 0:
                sense = sense_body(body,loc,vel,terrain,k*DT)
                h,output = brain(sense,h)
                signal = output[body.edges_mask].reshape(-1,1)
            vel, loc = step(body,vel,loc,signal,terrain)
            k+=1

        loss = -(loc[:,0].mean() - start)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(),CLIP)
        optimizer.step()

        loc = loc.detach()
        vel = vel.detach()
        h = h.detach()
        signal = signal.detach()

        result.append(-loss.item())

    return result
