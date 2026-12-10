import torch
import torch.nn as nn
from .physics import MAX_POINTS, PAIRS
from .terrain import contact
from .physics import MUSCLE_FREQ,PI
import math


FEATURES = 7 # rel_dx,rel_dy,vx,vy,y,floor_cont,ceil_cont
INPUT_SIZE = MAX_POINTS * FEATURES + 2 
HIDDEN_SIZE = 32
OUTPUT_SIZE = len(PAIRS)

class MyGRU(nn.Module):

    def __init__(self):
        super().__init__()

        self.layer_ir = nn.Linear(INPUT_SIZE,HIDDEN_SIZE)
        self.layer_hr = nn.Linear(HIDDEN_SIZE,HIDDEN_SIZE)

        self.layer_iz = nn.Linear(INPUT_SIZE,HIDDEN_SIZE)
        self.layer_hz = nn.Linear(HIDDEN_SIZE,HIDDEN_SIZE)

        self.layer_in = nn.Linear(INPUT_SIZE,HIDDEN_SIZE)
        self.layer_hn = nn.Linear(HIDDEN_SIZE,HIDDEN_SIZE)

    def forward(self,x,h):
        r = torch.sigmoid(self.layer_ir(x) + self.layer_hr(h))
        z = torch.sigmoid(self.layer_iz(x) + self.layer_hz (h))

        n = torch.tanh(self.layer_in(x) + r *(self.layer_hn(h)))

        h = (1-z) * n + z * h

        return h


        
class Brain(nn.Module):

    def __init__(self):
        super().__init__()

        self.cell = MyGRU()
        self.layer = nn.Linear(HIDDEN_SIZE,OUTPUT_SIZE)

    def forward(self,sense,memory):
        new_memory = self.cell(sense,memory)
        output = torch.tanh(self.layer(new_memory))

        return new_memory, output


def sense_body(body,loc,vel,terrain,t):

    center = loc.sum(dim=0)/len(loc)
    rel_dx = loc[:,0:1] - center[0]
    rel_dy = loc[:,1:2] - center[1]
    vx = vel[:,0:1]
    vy = vel[:,1:2]
    y = loc[:,1:2]
    floor_cont, ceiling_cont = contact(terrain,loc)

    features = torch.concat([rel_dx,rel_dy,vx,vy,y,floor_cont,ceiling_cont],dim=1)

    result = torch.zeros((MAX_POINTS,FEATURES))
    result[body.points_idx] = features

    phase = 2*PI*MUSCLE_FREQ*t
    clock = torch.tensor([math.sin(phase),math.cos(phase)])

    return torch.concat([result.flatten(),clock])