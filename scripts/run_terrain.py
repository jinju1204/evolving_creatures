import os
import sys
import time
import random
import torch
from evocreatures.terrain import TERRAINS
from evocreatures.evolve import evolve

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
                    print("이미 있음, 건너뜀:", run)
                    continue

                t0 = time.time()
                torch.manual_seed(seed)
                random.seed(seed)
                scores, ranked = evolve(use_brain, terrain)
                torch.save(scores, f"results/runs/{run}_scores.pt")
                torch.save(vars(ranked[0]), f"results/runs/{run}_best.pt")
                print(f"done: {run} ({(time.time() - t0) / 60:.1f}분)")
