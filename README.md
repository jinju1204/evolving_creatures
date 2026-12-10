# evo-creatures: 2D soft-bodied creatures whose bodies and brains co-evolve with their environment

**English** | [한국어](docs/README.ko.md)

Can evolution and learning alone, with no designer, produce bodies and movements adapted to different terrains?

<!-- TODO: hero GIF (put it in docs/media/ and uncomment the line below) -->
<!-- ![Creature evolved on flat ground](docs/media/flat_best.gif) -->

## Motivation

Living things end up with bodies (beak shapes, for example) and efficient brains that suit their environment, without anyone designing them, through evolution and individual learning alone. In this project I never design a body or a gait. I only provide **an environment and a score ("go as far right as possible in 10 seconds")**, and check whether evolution and learning discover different bodies and movements for different terrains. (So far the scores per terrain are compared; the side-by-side comparison of evolved body shapes is still in progress.)

## Method

**Physics (`physics.py`, `terrain.py`)**: written from scratch in PyTorch tensors, so the whole simulation is differentiable almost everywhere (contact is an on/off switch, so not at the moment of touching).
- Point masses and springs (Hooke's law + damping), semi-implicit Euler integration (Δt = 1/600 s)
- Terrain is a floor height function floor(x) and a ceiling height function ceiling(x). Contact is a penalty force along the terrain normal plus viscous tangential friction (proportional to tangential velocity, independent of the normal force)
- Some springs are muscles whose rest length can change by up to ±30%

**Body genome (`genome.py`)**: positions of up to 8 points, whether each of the 28 point pairs is connected, and whether each connection is a muscle. Only the largest connected component becomes the body.

**Two ways to drive the muscles**
- Sine: a 2 Hz (frequency chosen by me) sine wave per muscle with an evolved phase (no senses, used as the baseline)
- Brain (`brain.py`): a hand-written GRU. Per point it senses [relative x, y, velocity x, y, height, floor contact, ceiling contact] (optionally plus a clock, see below) → GRU(32) → Linear → tanh, giving one signal per muscle. The ~9,800 brain weights (9,756) are part of the genome and evolve together with the body

**Evolution settings**

| Item | Value |
|---|---|
| Population | 50 |
| Generations | 30 |
| Elitism | Top 10 kept; the other 40 are mutated copies of elites |
| Fitness | Distance the center of mass moves right in 10 s |
| Repeats | 3 runs per condition (seeds 0, 1, 2) |

**Four terrains**: flat / stairs / waves (sinusoidal) / low-ceiling tunnel (all start at x = 3 m)

## Results

### 1. Body evolution on flat ground (sine muscles)
Generation 0: 12.4 m → generation 9: 29.1 m.

![Evolution on flat ground](results/figures/evolution.png)

### 2. Body + brain evolution (flat)
Generation 0: 0.87 m → generation 19: 30.8 m. Random brains barely use their muscles, so they start far below the sine creatures, but evolution alone brings them to the same level.

![Sine vs brain](results/figures/compare_sine_brain.png)

### 3. By terrain: sine vs brain vs brain + clock input

Best distance at generation 30, mean of 3 runs [min ~ max] (m)

| Terrain | Sine | Brain | Brain + clock |
|---|---|---|---|
| Flat | 31.2 [30.0 ~ 32.8] | 28.8 [24.9 ~ 32.7] | 31.1 [29.6 ~ 34.1] |
| Waves | 13.5 [11.1 ~ 16.6] | 17.4 [6.6 ~ 26.1] | 17.1 [10.8 ~ 22.5] |
| Tunnel | 23.5 [22.6 ~ 24.8] | 12.0 [9.5 ~ 13.3] | 16.3 [13.5 ~ 22.0] |
| Stairs | unreliable (see below) | | |

Caveat: "best" is the maximum over a single deterministic 10 s evaluation per individual, so it can include luck (see finding 6), and n = 3 runs. Only in the tunnel do the sine and brain ranges not overlap; the other differences are not significant. Re-evaluating the saved bests with noise is the next step.

![By terrain](results/figures/compare_terrains.png)

## Findings

**1. The opposite of my hypothesis: "a brain should help where the terrain changes"**
Sine and brain creatures did equally well on flat ground, so I expected brains, which can react to their senses, to pull ahead on changing terrain. Instead, brains reached only about half the sine distance in the tunnel and were ahead on average only on waves (ranges overlap). Candidate causes from the data:
- **Starting point**: random brains output muscle signals near 0, so generation 0 reaches 1–5 m (sine: 4–17 m)
- **Search space**: the sine creature's muscle genes are 28 phases; the brain has ~9,800 weights. With the same 50 × 30 budget, brain runs stall easily (e.g. flat brain seed 0 kept the same best score from generation 9 to 29)
- **Mutation size**: the brain mutation std (0.2) is 2–3× the std of the initial weights (~0.076 input layer, ~0.10 hidden), so a single mutation can wreck a good brain
- **No vision**: the brain senses only its own body and cannot see the terrain ahead

**2. Clock input experiment**
Hypothesizing that the bottleneck was having to generate a rhythm from scratch, I added sin(2πft) and cos(2πft) as inputs. Scores rose on average on flat and tunnel (tunnel 12.0 → 16.3; on flat 28.8 → 31.1 the ranges overlap), but **generation 0 did not improve.** Working it through again, the likely bottleneck is **amplitude** rather than rhythm (not yet tested): after passing through small random initial weights, the clock signal changes muscle length by only 1–2%.

**3. Evolution found a loophole in my physics engine (stairs)**
On stairs, one brain + clock creature reached 70 m, twice the best on flat ground. The replay showed it launching upward at every stair corner. The cause is how I compute penetration depth: `vertical depth × cosθ`. The risers are about 79° (cosθ ≈ 0.19), so a point buried deep in a riser feels only a small force; the moment it passes the top corner the slope becomes 0 and the depth at the same position jumps about 5×, producing a large upward force. This is a first-hand case of the phenomenon in Lehman et al.: digital evolution finds bugs in the simulator. All stairs results are therefore excluded. The other terrains also have small kinks where they start (x = 3 m, and x = 9 m for the tunnel), but they are much smaller than the stair corners.

**4. Behavior tuned to the evaluation window**
The best flat-ground brain moves hard only until the 10 s evaluation ends, then marches in place. Evolution optimized only "far within 10 s", so the behavior is not maintained beyond the evaluation window, where it was never selected for (observed in one individual). Sine creatures do not show this.

**5. Backpropagation through the whole physics (preparing stage 5)**
Gradient norm of distance with respect to the brain weights: 0.1 s → 0.00006 / 0.5 s → 1.3 / 1 s → 5.3 / 3 s → 9,446. Gradients do flow through the entire simulation, but explode beyond about 1 s (measured on one random brain and one body). So lifetime learning uses truncated BPTT over 0.5 s windows with gradient clipping.

**6. Lifetime learning attempt and extreme sensitivity (first stage-5 experiment)**
I let an evolved brain (29.76 m on flat ground) update its own weights by backpropagation every 0.5 s while it lives. At every learning rate, learning made the gait worse.

| Learning rate | 10 s while learning | Fresh 10 s after learning |
|---|---|---|
| 0 (control) | 29.76 | 29.76 |
| 1e-5 | 14.70 | 16.85 |
| 1e-4 | 15.45 | −4.34 |
| 1e-3 | 2.77 | 18.53 |

To find out why, I skipped learning and just added **random noise** to the weights (`scripts/chaos_test.py`, 5 trials each).

| Noise std | Distance (m) |
|---|---|
| 0 | 29.76 (all 5) |
| 1e-6 | −0.4, 10.5, −3.2, 16.7, 6.7 |
| 1e-5 | −19.0, 14.6, −0.5, 14.4, 8.4 |
| 1e-4 | 8.5, −13.3, −1.0, 15.4, 4.7 |

Changing the weights by one part in a million scatters the result from 30 m to anywhere between −3 and 17 m. The rollout is **extremely sensitive to tiny perturbations**. I have not yet distinguished whether this is true chaos or the on/off contact switch (contact is 0/1 in the friction and in the brain's input), and whether a short-window gradient is uninformative is also untested (that needs a control with a random-direction update of the same size, since Adam moves each weight by about lr per step regardless of the gradient; compare Metz et al. 2021). This may also explain earlier observations: the 30 m found by evolution may be a "lucky trajectory" rather than a robust gait, which would explain why children score far below the best (low median) and why brain evolution stalls. (Tested on one brain individual only; sine creatures not checked yet.)

Next steps: re-evaluate the saved bests of all 27 runs 10–20 times each with noise, then evaluate each creature during evolution as the average over several noisy rollouts, so that robust gaits are selected. That may also make gradients informative again.

## Roadmap

- [x] Stage 1: physics engine (points, springs, contact, pygame viewer)
- [x] Stage 2: body evolution on flat ground (sine muscles)
- [x] Stage 3: GRU brain, co-evolved with the body
- [ ] Stage 4: four terrains (terrains and comparison done / still to do: fix stair corners, terrain-ahead input, compare evolved body shapes across terrains)
- [ ] Stage 5: lifetime learning (the creature updates its brain through the differentiable physics while it lives) → first attempt fails; the rollout turns out to be extremely sensitive to tiny weight changes. Next: robust evaluation, then "evolution only" vs "evolution + learning"

## Project layout

```
evo-creatures/
├─ evocreatures/          the simulation itself
│  ├─ physics.py          points, springs, muscles, contact forces, one integration step
│  ├─ terrain.py          terrain functions (flat, stairs, waves, tunnel), contact detection
│  ├─ genome.py           body + brain genome: random creation, decoding into a body, mutation
│  ├─ brain.py            hand-written GRU brain and its senses
│  └─ evolve.py           10 s simulation, genetic algorithm, lifetime learning (live_and_learn)
├─ scripts/               experiments and tools that use the simulation
│  ├─ run_terrain.py      sine vs brain evolution per terrain
│  ├─ check_terrain.py    quick sanity check of every terrain before a long run
│  ├─ learn_test.py       lifetime learning at several learning rates
│  ├─ chaos_test.py       tiny noise on evolved weights (sensitivity test)
│  ├─ plot_terrains.py, plot_sine_brain.py   figures
│  └─ view_terrain.py     pygame viewer for evolved creatures
├─ results/               scores and best genomes of every run, figures
└─ docs/                  lab notes, Korean README
```

## How to run

```bash
pip install -r requirements.txt

# Run every command from the top folder of the repository
# Evolution per terrain (3 sine runs + 3 brain runs)
python -m scripts.run_terrain flat waves tunnel

# Figures
python -m scripts.plot_terrains

# Watch an evolved creature (R: restart)
python -m scripts.view_terrain results/runs/clock_flat_brain_0_best.pt flat
```

Stage 2 and 3 results (`results/genomes/`, `results/runs/{sine,brain}_*`) were produced before the brain's inputs changed. That code is in the git history (commit `93f967e`).

Detailed lab notes (Korean): [docs/experiment-log.md](docs/experiment-log.md)

## References

- Karl Sims, "Evolving Virtual Creatures", SIGGRAPH 1994
- Joel Lehman et al., "The Surprising Creativity of Digital Evolution", Artificial Life 2020
- Chrisantha Fernando et al., "Meta-Learning by the Baldwin Effect", GECCO 2018
- Luke Metz et al., "Gradients are Not All You Need", arXiv 2021
