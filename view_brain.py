import pygame
import torch
from physics import step, DT
from genome import Genome, decode_gene
from brain import sense_body, HIDDEN_SIZE
from evolve import THINK_INTERVAL

PATH = "results/genomes/best_brain.pt"

W, H = 900, 500
SCALE = 100
GROUND_Y = H - 80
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
    pygame.display.set_caption("R: restart   red = contract, blue = extend")
    font = pygame.font.SysFont(None, 28)
    clock = pygame.time.Clock()

    body, brain, loc, vel, h, signal, k = reset()
    start_x = loc[:, 0].mean().item()

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                body, brain, loc, vel, h, signal, k = reset()

        with torch.no_grad():
            for _ in range(STEPS_PER_FRAME):
                if k % THINK_INTERVAL == 0:
                    h, out = brain(sense_body(body, loc, vel), h)
                    signal = out[body.edges_mask].reshape(-1, 1)
                vel, loc = step(body, vel, loc, signal)
                k += 1

        com_x = loc[:, 0].mean().item()
        cam_x = com_x - W / (2 * SCALE)

        def to_screen(p):
            x, y = p.tolist()
            return int((x - cam_x) * SCALE), int(GROUND_Y - y * SCALE)

        screen.fill((245, 245, 245))
        pygame.draw.line(screen, (80, 80, 80), (0, GROUND_Y), (W, GROUND_Y), 2)
        for m in range(int(cam_x) - 1, int(cam_x) + 11):
            sx = int((m - cam_x) * SCALE)
            pygame.draw.line(screen, (80, 80, 80), (sx, GROUND_Y), (sx, GROUND_Y + 10), 2)
            screen.blit(font.render(str(m), True, (120, 120, 120)), (sx + 4, GROUND_Y + 12))

        flags = body.is_muscle.flatten().tolist()
        sig = signal.flatten().tolist()
        for (i, j), f, s in zip(body.edges.tolist(), flags, sig):
            if f > 0:
                pygame.draw.line(screen, muscle_color(s), to_screen(loc[i]), to_screen(loc[j]), 6)
            else:
                pygame.draw.line(screen, SPRING, to_screen(loc[i]), to_screen(loc[j]), 3)
        for p in loc:
            pygame.draw.circle(screen, (30, 30, 30), to_screen(p), 6)

        t = k * DT
        info = f"t = {t:.1f}s   distance = {com_x - start_x:.2f} m"
        screen.blit(font.render(info, True, (30, 30, 30)), (10, 10))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()