# 지형별로 사인파 vs 뇌(GRU) 진화 비교 (각 seed 0~2, 50마리 x 30세대)
# 사용법:
#   python run_terrain.py stairs waves tunnel flat                      (사인파 + 뇌)
#   python run_terrain.py --tag clock --brain-only stairs waves tunnel flat
#     → 뇌만 돌리고 파일 이름 앞에 clock_ 을 붙임 (예: clock_stairs_brain_0_scores.pt)
import os
import sys
import time
import random
import torch
from terrain import Terrain, plain, stairs, waves, no_ceiling, low_ceiling
from evolve import evolve

TERRAINS = {
    "flat":   Terrain(plain, no_ceiling),
    "stairs": Terrain(stairs, no_ceiling),
    "waves":  Terrain(waves, no_ceiling),
    "tunnel": Terrain(plain, low_ceiling),
}

if __name__ == "__main__":
    args = sys.argv[1:]
    tag = ""
    if "--tag" in args:
        i = args.index("--tag")
        tag = args[i + 1] + "_"
        del args[i:i + 2]
    kinds = [False, True]
    if "--brain-only" in args:
        args.remove("--brain-only")
        kinds = [True]

    os.makedirs("results/runs", exist_ok=True)

    for name in args:
        terrain = TERRAINS[name]
        for use_brain in kinds:
            for seed in range(3):
                run = f"{tag}{name}_{'brain' if use_brain else 'sine'}_{seed}"
                if os.path.exists(f"results/runs/{run}_scores.pt"):
                    print("이미 있음, 건너뜀:", run)   # 중간에 끊겨도 다시 돌리면 이어서 함
                    continue

                t0 = time.time()
                torch.manual_seed(seed)
                random.seed(seed)
                scores, ranked = evolve(use_brain, terrain)
                torch.save(scores, f"results/runs/{run}_scores.pt")
                torch.save(vars(ranked[0]), f"results/runs/{run}_best.pt")
                print(f"done: {run} ({(time.time() - t0) / 60:.1f}분)")
