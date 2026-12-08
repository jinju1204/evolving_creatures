# 평지에서 2단계 1등(best_sine)이 29.07을 재현하는지 확인
import torch
from torch.nn.utils import parameters_to_vector
from genome import Genome, decode_gene
from brain import Brain
from terrain import Flat
from evolve import simulate

d = torch.load("results/genomes/best_sine.pt")
if "brain" not in d:  # 2단계 때 저장한 거라 brain 키가 없음 (사인파 모드라 안 씀)
    d["brain"] = parameters_to_vector(Brain().parameters()).detach()

body, _ = decode_gene(Genome(**d))
print("이동 거리:", simulate(body, Flat), "(기대값 29.07)")
