from dataclasses import dataclass
from typing import Callable
import torch
import math

PI = math.pi
EPS = 1e-3

@dataclass
class Terrain:
    floor : Callable
    ceiling : Callable

def slope(func,x):
    return (func(x+EPS) - func(x-EPS))/(2*EPS)

def tan_to_cos(t):
    return torch.sqrt(1/(1+t**2))

def contact(terrain, loc):

    x_loc = loc[:,0:1]
    y_loc = loc[:,1:2]
    floor = terrain.floor
    ceiling = terrain.ceiling

    ground_contact = (y_loc < floor(x_loc)).float()
    ceiling_contact = (y_loc > ceiling(x_loc)).float()

    return ground_contact, ceiling_contact

def plain(x):
    return torch.zeros_like(x)

def waves(x):
    x = torch.relu(x-3)
    return torch.sin((PI/5)*x)

H =0.25
P = 1
W = 0.05

def stairs(x):
    x = torch.relu(x-3)
    step = x//(P+W)
    t = torch.clamp((x- (P+W)*step),P,P+W)
    return (step + (t - P)/W) * H

def no_ceiling(x):
    return torch.full_like(x,1e6)

def low_ceiling(x):
    t = torch.clamp((x-3)/6,0,1)
    return torch.full_like(x,3) - t * 2.3

Flat = Terrain(plain,no_ceiling)

TERRAINS = {
    "flat":   Terrain(plain, no_ceiling),
    "stairs": Terrain(stairs, no_ceiling),
    "waves":  Terrain(waves, no_ceiling),
    "tunnel": Terrain(plain, low_ceiling),
}
