"""Playable interactive entry point to test mechanics, rewards, and AI sensors."""

import sys
import pygame

from config import FPS
from env import PrisonEnv
from renderer import PrisonRenderer


def main():
    env = PrisonEnv(num_prisoners=1, enable_visual_fx=True)
    renderer = PrisonRenderer(env)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    renderer.show_rays = not renderer.show_rays
                elif event.key == pygame.K_n:
                    # Cycle: Auto -> Force Night -> Force Day -> Auto
                    if env.force_night is None:
                        env.force_night = True
                    elif env.force_night is True:
                        env.force_night = False
                    else:
                        env.force_night = None
                elif event.key == pygame.K_BACKSPACE:
                    env.reset()

        keys = pygame.key.get_pressed()
        dx = float(keys[pygame.K_d] or keys[pygame.K_RIGHT]) - float(keys[pygame.K_a] or keys[pygame.K_LEFT])
        dy = float(keys[pygame.K_s] or keys[pygame.K_DOWN]) - float(keys[pygame.K_w] or keys[pygame.K_UP])

        if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]:
            speed_mode = 0  # sneak
        elif keys[pygame.K_SPACE]:
            speed_mode = 2  # sprint
        else:
            speed_mode = 1  # walk

        action = {
            "dx": dx,
            "dy": dy,
            "speed_mode": speed_mode,
            "interact": bool(keys[pygame.K_e]),
            "throw_stone": bool(keys[pygame.K_q]),
        }

        _, _, done, _ = env.step([action])
        mode_tag = "РЕЖИМ: ТЕСТ ИГРОКА"
        if env.force_night is True:
            mode_tag += " [НОЧЬ]"
        elif env.force_night is False:
            mode_tag += " [ДЕНЬ]"

        renderer.render(active_pid=0, fps_cap=FPS, extra_banner=mode_tag)

        if done:
            # Pause briefly so player sees ESCAPED / CAUGHT popup, then auto-reset
            pygame.time.wait(1100)
            env.reset()

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
