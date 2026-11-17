import torch
from evolve import THINK_INTERVAL
from brain import Brain,sense_body,HIDDEN_SIZE
from physics import step
from genome import decode_gene

def rollout(body, brain, n_steps):

    loc = body.points
    start = loc[:,0].mean()
    vel = torch.zeros_like(loc)
    h = torch.zeros(HIDDEN_SIZE)

    for k in range(n_steps):
        if k%THINK_INTERVAL == 0:
            sense = sense_body(body,loc,vel)
            h, output = brain(sense,h)
            signal = output[body.edges_mask].reshape(-1,1)
        vel,loc =step(body,vel,loc,signal)

    end = loc[:,0].mean()

    return end-start


if __name__ == "__main__":
    from genome import Genome, decode_gene
    from torch.nn.utils import parameters_to_vector

    d = torch.load("results/genomes/best_sine.pt")
    d["brain"] = parameters_to_vector(Brain().parameters()).detach()   
    body, _ = decode_gene(Genome(**d))                              c

    for n_steps in [60, 300, 600, 1800]:       # 0.1초, 0.5초, 1초, 3초
        brain = Brain()
        dist = rollout(body, brain, n_steps)
        loss = -dist
        loss.backward()

        grad_norm = sum(p.grad.norm() ** 2 for p in brain.parameters()) ** 0.5
        print(n_steps, dist.item(), grad_norm.item())