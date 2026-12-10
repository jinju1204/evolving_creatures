from .physics import Body,PI,MAX_POINTS,PAIRS
from dataclasses import dataclass
import torch
import queue
from torch.nn.utils import parameters_to_vector,vector_to_parameters
from .brain import Brain

EDGE_PROB = 0.3
MUSC_PROB = 0.5
POINT_STD = 0.1
FLIP_PROB = 0.035
PHASE_STD = 0.3
BRAIN_STD = 0.2

@dataclass
class Genome:

    points: torch.Tensor #(MAX_POINTS,2)
    is_edge: torch.Tensor #(len(PAIRS),)
    is_muscle: torch.Tensor #(len(PAIRS),)
    phases: torch.Tensor #(len(PARIS),)
    brain: torch.Tensor #(8796,)


def random_gene():

    points = torch.rand(MAX_POINTS,2) * 2
    is_edge = torch.rand(len(PAIRS)) < EDGE_PROB
    is_muscle = torch.rand(len(PAIRS)) < MUSC_PROB
    phases = torch.rand(len(PAIRS))*2*PI
    brain = parameters_to_vector(Brain().parameters()).detach()

    return Genome(points,is_edge,is_muscle,phases,brain)


def largest_component(edges):

    adj_mat=[[] for _ in range(MAX_POINTS)]

    for u,v in edges.tolist():
        adj_mat[u].append(v)
        adj_mat[v].append(u)
 
    visited = [False]*MAX_POINTS
    result = []
    max_size = 0

    for k in range(MAX_POINTS):

        if visited[k] : continue 
        visited[k] = True

        q = queue.Queue()
        components = [k]
        q.put(k)
        

        while not q.empty():

            curr = q.get()

            for neighbor in adj_mat[curr]:

                if visited[neighbor]: continue
                visited[neighbor] = True

                components.append(neighbor)
                q.put(neighbor)

        if len(components) > max_size:

            max_size = len(components)
            result = components
    
    return torch.tensor(result)


def decode_gene(genome):

    points = genome.points
    is_edge = genome.is_edge
    is_muscle = genome.is_muscle
    phases = genome.phases

    lengths = (points[PAIRS[:,0]]-points[PAIRS[:,1]]).norm(dim=1)
    is_edge = is_edge & (lengths > 0.1)

    lc = largest_component(PAIRS[is_edge])
    if len(lc) == 1: return None, None

    in_lc = is_edge & torch.isin(PAIRS,lc).all(dim=1)
    edges = PAIRS[in_lc]
    is_muscle = is_muscle[in_lc]
    phases = phases[in_lc]

    change_index = torch.full((MAX_POINTS,),-1)
    change_index[lc] = torch.arange(len(lc))
    edges = change_index[edges]

    points = points[lc]
    points = points -points.min(dim=0).values

    brain = Brain()
    vector_to_parameters(genome.brain,brain.parameters())
    
    return Body(points,edges,is_muscle,phases,lc,in_lc), brain


def reproduce(genome):
    points = genome.points
    is_edge = genome.is_edge
    is_muscle = genome.is_muscle
    phases = genome.phases
    brain = genome.brain

    points = (points + (torch.randn_like(points) * POINT_STD)).clamp(0,2)

    is_edge = is_edge ^ (torch.rand(len(PAIRS)) < FLIP_PROB)
    is_muscle = is_muscle ^ (torch.rand(len(PAIRS)) < FLIP_PROB)

    phases = phases + torch.randn_like(phases) * PHASE_STD

    brain = brain + torch.randn_like(brain) * BRAIN_STD

    return Genome(points,is_edge,is_muscle,phases,brain)

