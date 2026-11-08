import pygame
import torch
from physics import Body, step, DT

# 테스트용 몸: 아무렇게나 바꿔도 돌아가야 함
POINTS = [[0.0, 3.0], [1.0, 3.0], [1.0, 4.0], [0.0, 4.0]]
EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]
INIT_VEL = [2.0, 0.0]

W, H = 900, 500
SCALE = 100
GROUND_Y = H - 80
STEPS_PER_FRAME = round((1 / 60) / DT)


def to_screen(p):
    x, y = p.tolist()
    return int(100 + x * SCALE), int(GROUND_Y - y * SCALE)


def reset():
    body = Body(POINTS, EDGES)
    loc = body.points.clone()
    vel = torch.tensor(INIT_VEL).repeat(len(POINTS), 1)
    return body, vel, loc


def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("R: reset")
    clock = pygame.time.Clock()
    body, vel, loc = reset()

    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                body, vel, loc = reset()

        with torch.no_grad():
            for _ in range(STEPS_PER_FRAME):
                vel, loc = step(body, vel, loc)

        screen.fill((245, 245, 245))
        pygame.draw.line(screen, (80, 80, 80), (0, GROUND_Y), (W, GROUND_Y), 2)
        for i, j in body.edges.tolist():
            pygame.draw.line(screen, (40, 90, 200), to_screen(loc[i]), to_screen(loc[j]), 3)
        for p in loc:
            pygame.draw.circle(screen, (220, 60, 60), to_screen(p), 6)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()