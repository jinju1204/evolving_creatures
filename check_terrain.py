# 진화 돌리기 전 안전 확인: 2단계 1등(best_sine)을 지형 위에서 한 번씩 돌려봄
# 사용법: python check_terrain.py            (모든 지형)
import torch
from torch.nn.utils import parameters_to_vector
from genome import Genome, decode_gene
from brain import Brain
from evolve import simulate
from run_terrain import TERRAINS

d = torch.load("results/genomes/best_sine.pt")
if "brain" not in d:  # 2단계 때 저장한 거라 brain 키가 없음 (사인파 모드라 안 씀)
    d["brain"] = parameters_to_vector(Brain().parameters()).detach()

for name, terrain in TERRAINS.items():
    body, _ = decode_gene(Genome(**d))
    print(f"{name:7s} 이동 거리: {simulate(body, terrain):.2f}")
