import sys
import pygame
import torch
from evocreatures.physics import step, DT, sin_signal
from evocreatures.genome import Genome, decode_gene
from evocreatures.brain import sense_body, HIDDEN_SIZE
from evocreatures.evolve import THINK_INTERVAL
from evocreatures.terrain import TERRAINS

PATH = sys.argv[1]
TERRAIN = TERRAINS[sys.argv[2]]
USE_BRAIN = "brain" in PATH

W, H = 1000, 600
SCALE = 80
BASE_Y = H - 100
STEPS_PER_FRAME = round((1 / 60) / DT)

GRAY = (170, 170, 170)
RED = (220, 40, 40)
BLUE = (40, 90, 220)
SPRING = (60, 60, 60)


def lerp(c1, c2, a):
    return tuple(int(x + (y - x) * a) for x, y in zip(c1, c2))


def muscle_color(s):
    s = max(-1.0, min(1.0, s))
    return lerp(GRAY, RED, -s) if s < 0 else lerp(GRAY, BLUE, s)


def reset():
    body, brain = decode_gene(Genome(**torch.load(PATH)))
    loc = body.points.clone()
    vel = torch.zeros_like(loc)
    h = torch.zeros(HIDDEN_SIZE)
    signal = torch.zeros(len(body.edges), 1)
    return body, brain, loc, vel, h, signal, 0


def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"{PATH}   R: restart")
    font = pygame.font.SysFont(None, 28)
    clock = pygame.time.Clock()

    body, brain, loc, vel, h, signal, k = reset()
    start_x = loc[:, 0].mean().item()
    max_speed = 0.0

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                body, brain, loc, vel, h, signal, k = reset()
                max_speed = 0.0

        with torch.no_grad():
            for _ in range(STEPS_PER_FRAME):
                if not USE_BRAIN:
                    signal = sin_signal(body, k * DT)
                elif k % THINK_INTERVAL == 0:
                    h, out = brain(sense_body(body, loc, vel, TERRAIN, k * DT), h)
                    signal = out[body.edges_mask].reshape(-1, 1)
                vel, loc = step(body, vel, loc, signal, TERRAIN)
                k += 1
        max_speed = max(max_speed, vel.norm(dim=1).max().item())

        com = loc.mean(dim=0)
        cam_x = com[0].item() - W / (2 * SCALE)
        cam_y = com[1].item()

        def to_screen(x, y):
            return int((x - cam_x) * SCALE), int(BASE_Y - (y - cam_y + 1.0) * SCALE)

        screen.fill((245, 245, 245))

        xs = torch.linspace(cam_x - 1, cam_x + W / SCALE + 1, 400).reshape(-1, 1)
        floor = TERRAIN.floor(xs).flatten().tolist()
        ceil = TERRAIN.ceiling(xs).flatten().tolist()
        xl = xs.flatten().tolist()
        pygame.draw.lines(screen, (80, 80, 80), False, [to_screen(x, y) for x, y in zip(xl, floor)], 3)
        if min(ceil) < 1e5:
            pygame.draw.lines(screen, (80, 80, 80), False, [to_screen(x, y) for x, y in zip(xl, ceil)], 3)

        flags = body.is_muscle.flatten().tolist()
        sig = signal.flatten().tolist()
        for (i, j), f, s in zip(body.edges.tolist(), flags, sig):
            a, b = to_screen(*loc[i].tolist()), to_screen(*loc[j].tolist())
            if f > 0:
                pygame.draw.line(screen, muscle_color(s), a, b, 6)
            else:
                pygame.draw.line(screen, SPRING, a, b, 3)
        for p in loc:
            pygame.draw.circle(screen, (30, 30, 30), to_screen(*p.tolist()), 6)

        t = k * DT
        info = f"t = {t:.1f}s   distance = {com[0].item() - start_x:.2f} m   max point speed = {max_speed:.1f} m/s"
        screen.blit(font.render(info, True, (30, 30, 30)), (10, 10))
        if t > 10:
            screen.blit(font.render("(after 10 s: outside evaluation)", True, (150, 30, 30)), (10, 40))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
