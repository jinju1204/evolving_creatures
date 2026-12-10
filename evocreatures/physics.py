import torch
import math
from .terrain import Terrain,EPS,slope,tan_to_cos,contact

#constants
DT= 1/600
G= -9.8
M= 1.0
SPRING_RATE = 500
SPRING_DAMP = 5
GROUND_RATE = 5000
GROUND_DAMP = 50
F=20.0
PI = math.pi
MUSCLE_AMP = 0.3
MUSCLE_FREQ = 2.0
MAX_POINTS = 8
PAIRS = torch.combinations(torch.arange(MAX_POINTS),2)

class Body:

    def __init__(self,points,edges,is_muscle,phases,points_idx,edges_mask): # N: number of points, S: number of edges(springs)
        self.points = torch.as_tensor(points, dtype=torch.float32) #(N,2)
        self.edges = torch.as_tensor(edges,dtype=torch.long) #(S,2)
        self.is_muscle = torch.as_tensor(is_muscle,dtype=torch.float32).reshape(-1,1) #(S,1)
        self.phases=torch.as_tensor(phases,dtype=torch.float32).reshape(-1,1) #(S,1)


        self.starts = self.edges[:,0] #(S,)
        self.ends = self.edges[:,1] #(S,)

        self.init_len = (self.points[self.ends]-self.points[self.starts]).norm(dim=1,keepdim=True) #(S,2).norm(dim=1,keepdim) -> (S,1)

        self.points_idx = torch.as_tensor(points_idx,dtype=torch.long)
        self.edges_mask =torch.as_tensor(edges_mask,dtype=torch.bool)
    

def spring_force(body,vel,loc,signal):

    starts = body.starts #(S,)
    ends = body.ends #(S,)
    rest_len = rest_length(body,signal)

    springs = loc[ends]-loc[starts] #(S,2)
    curr_len = (loc[ends]-loc[starts]).norm(dim=1,keepdim=True) #(S,1)
    directions = springs/curr_len #(S,2)

    dl = curr_len - rest_len #(S,1)
    dv = ((vel[ends]-vel[starts]) * (directions)).sum(dim=1, keepdim=True) # ((S,2) * (S,2)).sum(dim=1,keepdim=True) -> (S*2).sum("") -> (S,1)

    f = SPRING_RATE * dl + SPRING_DAMP * dv #(S,1)

    forces = torch.zeros_like(loc)

    forces = forces.index_add(0,ends,-f*directions)
    forces = forces.index_add(0,starts,f*directions)

    return forces


def ground_force(body,vel,loc,terrain):

    x_loc = loc[:,0:1] #(N,1)
    y_loc = loc[:,1:2] #(N,1)
    floor_slope = slope(terrain.floor,x_loc)
    ceiling_slope = slope(terrain.ceiling,x_loc)
    floor_h = terrain.floor(x_loc)
    ceiling_h = terrain.ceiling(x_loc)
    floor_contact, ceiling_contact = contact(terrain,loc)

    floor_dir = torch.concat([-floor_slope,torch.ones_like(x_loc)],dim=1) #(N,2)
    floor_dir = floor_dir / floor_dir.norm(dim=1,keepdim=True) #(N,2)
    floor_depth = torch.relu((floor_h-y_loc) * tan_to_cos(floor_slope))
    floor_speed = (vel * floor_dir).sum(dim=1,keepdim=True) 
    floor_force = torch.relu(GROUND_RATE * floor_depth  - GROUND_DAMP * floor_speed * floor_contact) * floor_dir

    ceiling_dir = torch.concat([ceiling_slope,-torch.ones_like(x_loc)],dim=1)
    ceiling_dir = ceiling_dir / ceiling_dir.norm(dim=1,keepdim=True)
    ceiling_depth = torch.relu((y_loc-ceiling_h) * tan_to_cos(ceiling_slope))
    ceiling_speed = (ceiling_dir * vel).sum(dim=1,keepdim=True) 
    ceiling_force = torch.relu(GROUND_RATE * ceiling_depth - GROUND_DAMP * ceiling_speed * ceiling_contact) * ceiling_dir

    floor_tan = torch.concat([floor_dir[:,1:2],-floor_dir[:,0:1]],dim=1)
    ceiling_tan = torch.concat([-ceiling_dir[:,1:2],ceiling_dir[:,0:1]],dim=1)
    
    friction = -F * ((floor_tan * vel).sum(dim=1,keepdim=True) * floor_contact * floor_tan + (ceiling_tan * vel).sum(dim=1,keepdim=True) * ceiling_contact * ceiling_tan)


    return floor_force + ceiling_force + friction

def gravity_force(body):

    gravity = torch.zeros_like(body.points) + torch.tensor([0.0,M*G])

    return gravity

def net_forces(body,vel,loc,signal,terrain):

    s_f = spring_force(body,vel,loc,signal)
    gd_f = ground_force(body,vel,loc,terrain)
    gv_f = gravity_force(body)

    return s_f + gd_f + gv_f

def step(body,vel,loc,signal,terrain):
    vel = vel + net_forces(body,vel,loc,signal,terrain)/M * DT
    loc = loc + vel * DT

    return vel, loc

def rest_length(body,signal): #signal: (S,)
    init_len = body.init_len #(S,1)
    phases = body.phases #(S,1)
    is_muscle = body.is_muscle #(S,1)

    rest_len = init_len * (torch.ones_like(signal) + is_muscle * MUSCLE_AMP * signal)

    return rest_len

def sin_signal(body,t):
    return torch.sin(body.phases + 2 * PI * MUSCLE_FREQ * t)
