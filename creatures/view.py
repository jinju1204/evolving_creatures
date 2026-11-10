import pygame
import torch
from physics import step, DT
from genome import Genome, decode_gene

W, H = 900, 500
SCALE = 100
GROUND_Y = H - 80
STEPS_PER_FRAME = round((1 / 60) / DT)


def reset():
    body = decode_gene(Genome(**torch.load("best.pt")))
    loc = body.points.clone()
    return body, torch.zeros_like(loc), loc, 0.0


def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("R: restart")
    font = pygame.font.SysFont(None, 28)
    clock = pygame.time.Clock()
    body, vel, loc, t = reset()
    start_x = loc[:, 0].mean().item()

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                body, vel, loc, t = reset()

        with torch.no_grad():
            for _ in range(STEPS_PER_FRAME):
                vel, loc = step(body, vel, loc, t)
                t += DT

        com_x = loc[:, 0].mean().item()
        cam_x = com_x - W / (2 * SCALE)              # 무게중심이 화면 가운데 오게

        def to_screen(p):
            x, y = p.tolist()
            return int((x - cam_x) * SCALE), int(GROUND_Y - y * SCALE)

        screen.fill((245, 245, 245))
        pygame.draw.line(screen, (80, 80, 80), (0, GROUND_Y), (W, GROUND_Y), 2)
        for m in range(int(cam_x) - 1, int(cam_x) + 11):      # 1m마다 눈금
            sx = int((m - cam_x) * SCALE)
            pygame.draw.line(screen, (80, 80, 80), (sx, GROUND_Y), (sx, GROUND_Y + 10), 2)
            screen.blit(font.render(str(m), True, (120, 120, 120)), (sx + 4, GROUND_Y + 12))

        flags = body.is_muscle.flatten().tolist()
        for (i, j), f in zip(body.edges.tolist(), flags):
            color = (220, 60, 60) if f > 0 else (40, 90, 200)
            pygame.draw.line(screen, color, to_screen(loc[i]), to_screen(loc[j]), 4)
        for p in loc:
            pygame.draw.circle(screen, (30, 30, 30), to_screen(p), 6)

        info = f"t = {t:.1f}s   distance = {com_x - start_x:.2f} m"
        screen.blit(font.render(info, True, (30, 30, 30)), (10, 10))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()