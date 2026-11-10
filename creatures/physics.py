import torch
import math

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

class Body:

    def __init__(self,points,edges,is_muscle,phases): # N: number of points, S: number of edges(springs)
        self.points = torch.as_tensor(points, dtype=torch.float32) #(N,2)
        self.edges = torch.as_tensor(edges,dtype=torch.long) #(S,2)
        self.is_muscle = torch.as_tensor(is_muscle,dtype= torch.float32).reshape(-1,1) #(S,1)
        self.phases=torch.as_tensor(phases,dtype=torch.float32).reshape(-1,1) #(S,1)


        self.starts = self.edges[:,0] #(S,)
        self.ends = self.edges[:,1] #(S,)

        self.init_len = (self.points[self.ends]-self.points[self.starts]).norm(dim=1,keepdim=True) #(S,2).norm(dim=1,keepdim) -> (S,1)


def spring_force(body,vel,loc,t):

    starts = body.starts #(S,)
    ends = body.ends #(S,)
    rest_len = rest_length(body,t)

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

def ground_force(body,vel,loc):

    y_loc = loc[:,1:2] #(N,1)
    x_vel = vel[:,0:1] #(N,1)
    y_vel = vel[:,1:2] #(N,1)

    depth = torch.relu(-y_loc) #(N,1)
    contact = (depth>0).float()

    y_force = torch.relu(GROUND_RATE*depth - GROUND_DAMP * y_vel * contact)
    x_force = -x_vel * F * contact
    
    force = torch.concat([x_force,y_force],dim=1) #torch.concat([(N,1),(N,1)],dim=1) -> (N,2)

    return force


def gravity_force(body):

    gravity = torch.zeros_like(body.points) + torch.tensor([0.0,M*G])

    return gravity

def net_forces(body,vel,loc,t):

    s_f = spring_force(body,vel,loc,t)
    gd_f = ground_force(body,vel,loc)
    gv_f = gravity_force(body)

    return s_f + gd_f + gv_f

def step(body,vel,loc,t):
    vel = vel + net_forces(body,vel,loc,t)/M * DT
    loc = loc + vel * DT

    return vel, loc

def rest_length(body,t):
    init_len = body.init_len #(S,1)
    phases = body.phases #(S,1)
    is_muscle = body.is_muscle #(S,1)

    rest_len = init_len * (torch.ones_like(phases) + MUSCLE_AMP * is_muscle * torch.sin(phases + 2*PI*MUSCLE_FREQ*t))

    return rest_len