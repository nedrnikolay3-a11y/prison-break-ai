"""Pygame renderer with wall-clipped vision cones, lighting, AI rays, and HUD."""

import math
from typing import List, Tuple
import pygame

from config import (
    CAMERA_FOV_DEG,
    CAMERA_VIEW_DIST,
    COLORS,
    CRACKED_WALL_MAX_HP,
    GUARD_FOV_DEG,
    GUARD_RADIUS,
    GUARD_VIEW_DIST_BLACKOUT,
    GUARD_VIEW_DIST_DAY,
    GUARD_VIEW_DIST_NIGHT,
    HUD_WIDTH,
    MAP_HEIGHT,
    MAP_WIDTH,
    PRISONER_MAX_STAMINA,
    PRISONER_RADIUS,
    SCREEN_HEIGHT,
    SCREEN_WIDTH,
    TILE_SIZE,
    WORK_SHIFT_MAX,
)
from env import PrisonEnv, tile_center


class PrisonRenderer:
    def __init__(self, env: PrisonEnv):
        self.env = env
        pygame.init()
        pygame.display.set_caption("Побег из тюрьмы ИИ — Симуляция")
        self.display = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)
        # Render at the designed 1280x720 canvas, then scale it to the window/fullscreen.
        self.screen = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.fullscreen = False
        self.clock = pygame.time.Clock()

        self.font_lg = pygame.font.SysFont("consolas", 20, bold=True)
        self.font_md = pygame.font.SysFont("consolas", 15, bold=True)
        self.font_sm = pygame.font.SysFont("consolas", 13)
        self.font_xs = pygame.font.SysFont("consolas", 11)

        self.fx_surface = pygame.Surface((MAP_WIDTH, MAP_HEIGHT), pygame.SRCALPHA)
        self.dark_surface = pygame.Surface((MAP_WIDTH, MAP_HEIGHT), pygame.SRCALPHA)

        self.show_rays = True
        self.show_guard_rays = False
        self.show_brain = True

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.display = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.display = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)

    def _compute_fov_polygon(self, ox: float, oy: float, angle: float, fov_deg: float, max_dist: float, num_slices: int = 18) -> List[Tuple[float, float]]:
        half = math.radians(fov_deg * 0.5)
        pts = [(ox, oy)]
        pmap = self.env.pmap
        for i in range(num_slices + 1):
            a = angle - half + (2.0 * half * i) / num_slices
            ca, sa = math.cos(a), math.sin(a)
            d = 8.0
            hit_x, hit_y = ox + ca * max_dist, oy + sa * max_dist
            while d <= max_dist:
                px, py = ox + ca * d, oy + sa * d
                c, r = int(px // TILE_SIZE), int(py // TILE_SIZE)
                if pmap.is_opaque(c, r):
                    hit_x, hit_y = px, py
                    break
                d += 8.0
            pts.append((hit_x, hit_y))
        return pts

    def render(
        self,
        active_pid: int = 0,
        fps_cap: int = 60,
        extra_banner: str = "",
        brain_viz=None,
        training_stats=None,
        controls_lines=None,
    ):
        self.screen.fill(COLORS["bg"])
        self.fx_surface.fill((0, 0, 0, 0))

        self._draw_map()
        self._draw_items()
        self._draw_cameras()
        self._draw_guards()
        self._draw_lighting()
        self._draw_ripples()
        if self.show_guard_rays:
            self._draw_guard_rays()
        self._draw_prisoners(active_pid)
        self._draw_stones_and_text()
        if self.show_brain and brain_viz is not None:
            self._draw_brain_overlay(brain_viz)
        self._draw_hud(active_pid, extra_banner, training_stats=training_stats, controls_lines=controls_lines)

        win_w, win_h = self.display.get_size()
        scale = min(win_w / SCREEN_WIDTH, win_h / SCREEN_HEIGHT)
        draw_w, draw_h = max(1, int(SCREEN_WIDTH * scale)), max(1, int(SCREEN_HEIGHT * scale))
        scaled = pygame.transform.smoothscale(self.screen, (draw_w, draw_h))
        self.display.fill(COLORS["bg"])
        self.display.blit(scaled, ((win_w - draw_w) // 2, (win_h - draw_h) // 2))
        pygame.display.flip()
        if fps_cap > 0:
            self.clock.tick(fps_cap)

    def _draw_map(self):
        pmap = self.env.pmap
        ts = TILE_SIZE
        for r in range(pmap.rows):
            for c in range(pmap.cols):
                x, y = c * ts, r * ts
                ch = pmap.grid[r][c]
                rect = pygame.Rect(x, y, ts, ts)

                # Base floor
                base = COLORS["floor"] if (r + c) % 2 == 0 else COLORS["floor_alt"]
                if ch in ("C", "B"):
                    base = COLORS["cell_floor"]
                elif ch in ("W", "M"):
                    base = COLORS["workshop_floor"]
                elif ch in ("R", "Z"):
                    base = COLORS["restricted_floor"]
                elif ch == "O":
                    base = COLORS["outside_floor"]
                elif ch == "S":
                    base = COLORS["shadow_zone"]

                pygame.draw.rect(self.screen, base, rect)
                if ch == "R":
                    pygame.draw.line(self.screen, COLORS["restricted_stripe"], (x + 2, y + ts - 2), (x + ts - 2, y + 2), 1)
                elif ch == "Z":
                    pygame.draw.rect(self.screen, (45, 48, 58), (x + 2, y + 2, 5, 5))
                    pygame.draw.rect(self.screen, (45, 48, 58), (x + ts - 7, y + ts - 7, 5, 5))
                    if not self.env.is_blackout:
                        pulse = 185 + int(70 * math.sin(self.env.step_count * 0.25))
                        pygame.draw.line(self.screen, (255, 50, pulse // 3), (x + 4, y + ts // 2), (x + ts - 4, y + ts // 2), 3)
                        pygame.draw.line(self.screen, (255, 160, 175), (x + 4, y + ts // 2), (x + ts - 4, y + ts // 2), 1)

                if ch == "#":
                    pygame.draw.rect(self.screen, COLORS["wall"], rect)
                    pygame.draw.rect(self.screen, COLORS["wall_top"], (x + 2, y + 2, ts - 4, ts - 6), 1)
                elif ch == "B":
                    pygame.draw.rect(self.screen, COLORS["bed"], (x + 5, y + 7, ts - 10, ts - 14), border_radius=4)
                    pygame.draw.rect(self.screen, (215, 225, 240), (x + 7, y + 9, 8, ts - 18), border_radius=2)
                elif ch == "M":
                    pygame.draw.rect(self.screen, COLORS["workbench"], (x + 4, y + 6, ts - 8, ts - 12), border_radius=3)
                    pygame.draw.rect(self.screen, (220, 180, 100), (x + 9, y + 11, ts - 18, ts - 22), 1)
                elif ch == "S":
                    pygame.draw.rect(self.screen, (12, 14, 20), (x + 3, y + 3, ts - 6, ts - 6), 1)
                elif ch == "L":
                    pygame.draw.rect(self.screen, COLORS["locker"], (x + 5, y + 4, ts - 10, ts - 8), border_radius=3)
                    pygame.draw.line(self.screen, (35, 44, 60), (x + 10, y + 11), (x + ts - 10, y + 11), 2)
                    pygame.draw.line(self.screen, (35, 44, 60), (x + 10, y + 16), (x + ts - 10, y + 16), 2)
                elif ch == "P":
                    col = COLORS["switch_off"] if self.env.is_blackout else COLORS["switch_on"]
                    pygame.draw.rect(self.screen, (45, 50, 62), (x + 7, y + 7, ts - 14, ts - 14), border_radius=4)
                    pygame.draw.circle(self.screen, col, (x + ts // 2, y + ts // 2), 6)
                elif ch == "X":
                    hp = pmap.cracked_walls.get((c, r), 0.0)
                    if hp > 0.0:
                        pygame.draw.rect(self.screen, COLORS["cracked_wall"], rect)
                        # Crack lines
                        pygame.draw.line(self.screen, (55, 32, 22), (x + 6, y + 4), (x + 18, y + 18), 2)
                        pygame.draw.line(self.screen, (55, 32, 22), (x + 18, y + 18), (x + 29, y + 28), 2)
                        pygame.draw.line(self.screen, (55, 32, 22), (x + 26, y + 6), (x + 15, y + 22), 2)
                        if hp < CRACKED_WALL_MAX_HP:
                            pct = hp / CRACKED_WALL_MAX_HP
                            pygame.draw.rect(self.screen, (25, 25, 25), (x + 3, y + ts - 7, ts - 6, 4))
                            pygame.draw.rect(self.screen, (255, 160, 60), (x + 3, y + ts - 7, int((ts - 6) * pct), 4))
                elif ch == "D":
                    unlocked = pmap.doors.get((c, r), False)
                    if not unlocked:
                        pygame.draw.rect(self.screen, COLORS["door_locked"], (x + 4, y + 2, ts - 8, ts - 4), border_radius=2)
                        pygame.draw.circle(self.screen, (255, 220, 120), (x + ts // 2, y + ts // 2), 4)
                    else:
                        pygame.draw.rect(self.screen, COLORS["door_open"], (x + 4, y + 2, ts - 8, 6))
                elif ch == "V":
                    prog = pmap.vents.get((c, r), 0.0)
                    if prog < 100.0:
                        pygame.draw.rect(self.screen, COLORS["vent"], (x + 4, y + 4, ts - 8, ts - 8), border_radius=2)
                        for gy in range(y + 9, y + ts - 7, 6):
                            pygame.draw.line(self.screen, (30, 45, 58), (x + 7, gy), (x + ts - 7, gy), 2)
                        if prog > 0.0:
                            pct = prog / 100.0
                            pygame.draw.rect(self.screen, (25, 25, 25), (x + 3, y + ts - 7, ts - 6, 4))
                            pygame.draw.rect(self.screen, (110, 235, 150), (x + 3, y + ts - 7, int((ts - 6) * pct), 4))
                    else:
                        pygame.draw.rect(self.screen, (38, 85, 65), (x + 6, y + 6, ts - 12, ts - 12), 2)
                elif ch == "O":
                    pygame.draw.rect(self.screen, (34, 78, 52), rect, 1)

        # Подписи ключевых зон на карте
        labels = [
            (2.5 * ts, 1.3 * ts, "КАМЕРА"),
            (8.5 * ts, 1.3 * ts, "СКЛАД"),
            (14.5 * ts, 1.3 * ts, "СВЕТ"),
            (5.0 * ts, 11.3 * ts, "ЦЕХ"),
            (20.0 * ts, 1.3 * ts, "ОХРАНА"),
            (25.0 * ts, 2.4 * ts, "ВЫХОД"),
            (25.0 * ts, 9.4 * ts, "ВЫХОД"),
            (25.0 * ts, 14.4 * ts, "ВЫХОД"),
        ]
        for lx, ly, text in labels:
            surf = self.font_xs.render(text, True, (180, 195, 210))
            self.screen.blit(surf, (lx - surf.get_width() // 2, ly - surf.get_height() // 2))

    def _draw_items(self):
        palette = {
            "pickaxe": ((230, 165, 65), "P"),
            "keycard": ((80, 215, 255), "K"),
            "screwdriver": ((160, 235, 130), "S"),
            "stone": ((185, 190, 200), "o"),
        }
        for it in self.env.items:
            if it.collected:
                continue
            col, ch = palette.get(it.item_type, ((255, 255, 255), "?"))
            ix, iy = int(it.x), int(it.y)
            pygame.draw.circle(self.screen, (20, 24, 32), (ix, iy), 10)
            pygame.draw.circle(self.screen, col, (ix, iy), 8, 2)
            lbl = self.font_xs.render(ch, True, col)
            self.screen.blit(lbl, (ix - lbl.get_width() // 2, iy - lbl.get_height() // 2))

    def _draw_cameras(self):
        for cam in self.env.cameras:
            cx, cy = int(cam.x), int(cam.y)
            if not self.env.is_blackout:
                poly = self._compute_fov_polygon(cam.x, cam.y, cam.angle, CAMERA_FOV_DEG, CAMERA_VIEW_DIST, 14)
                col = (255, 70, 70, 68) if cam.alert_timer > 0 else (255, 220, 95, 40)
                pygame.draw.polygon(self.fx_surface, col, poly)
            pygame.draw.circle(self.screen, (210, 215, 225), (cx, cy), 6)
            lx = cx + int(math.cos(cam.angle) * 9)
            ly = cy + int(math.sin(cam.angle) * 9)
            dot_col = (255, 60, 60) if cam.alert_timer > 0 else ((90, 95, 105) if self.env.is_blackout else (90, 240, 120))
            pygame.draw.circle(self.screen, dot_col, (lx, ly), 3)

    def _draw_guards(self):
        if self.env.is_blackout:
            view_dist = GUARD_VIEW_DIST_BLACKOUT
        elif self.env.is_night:
            view_dist = GUARD_VIEW_DIST_NIGHT
        else:
            view_dist = GUARD_VIEW_DIST_DAY

        for g in self.env.guards:
            poly = self._compute_fov_polygon(g.x, g.y, g.angle, GUARD_FOV_DEG, view_dist, 18)
            if g.state == "CHASE":
                cone_col = (255, 75, 75, 72)
                body_col = COLORS["guard_alert"]
            elif g.state in ("SUSPICIOUS", "RESET_POWER"):
                cone_col = (255, 205, 65, 62)
                body_col = COLORS["guard_suspicious"]
            else:
                cone_col = (180, 220, 255, 48)
                body_col = COLORS["guard"]

            pygame.draw.polygon(self.fx_surface, cone_col, poly)

            gx, gy = int(g.x), int(g.y)
            pygame.draw.circle(self.screen, body_col, (gx, gy), int(GUARD_RADIUS))
            pygame.draw.circle(self.screen, (225, 238, 255), (gx, gy), int(GUARD_RADIUS), 2)
            # Facing indicator
            fx = gx + int(math.cos(g.angle) * GUARD_RADIUS)
            fy = gy + int(math.sin(g.angle) * GUARD_RADIUS)
            pygame.draw.line(self.screen, (255, 255, 255), (gx, gy), (fx, fy), 2)

            # Suspicion badge (?, !)
            if g.state == "CHASE":
                badge = self.font_md.render("!", True, (255, 75, 75))
                self.screen.blit(badge, (gx - badge.get_width() // 2, gy - 30))
            elif g.state in ("SUSPICIOUS", "RESET_POWER"):
                badge = self.font_md.render("?", True, (255, 215, 60))
                self.screen.blit(badge, (gx - badge.get_width() // 2, gy - 30))

    def _draw_lighting(self):
        # Blit vision cones first
        self.screen.blit(self.fx_surface, (0, 0))

        # Night / Blackout ambient darkness
        if self.env.is_blackout or self.env.is_night:
            alpha = 155 if self.env.is_blackout else 105
            self.dark_surface.fill((6, 9, 18, alpha))

            # Punch soft visibility circles around prisoners & active guards
            for p in self.env.prisoners:
                if p.alive:
                    pygame.draw.circle(self.dark_surface, (0, 0, 0, 18), (int(p.x), int(p.y)), 54)
            for g in self.env.guards:
                pygame.draw.circle(self.dark_surface, (0, 0, 0, 25), (int(g.x), int(g.y)), 44)

            self.screen.blit(self.dark_surface, (0, 0))

    def _draw_ripples(self):
        for r in self.env.ripples:
            surf = pygame.Surface((int(r.current_radius * 2 + 4), int(r.current_radius * 2 + 4)), pygame.SRCALPHA)
            c = int(r.current_radius + 2)
            col = (*r.color, int(r.alpha))
            pygame.draw.circle(surf, col, (c, c), int(r.current_radius), 2)
            self.screen.blit(surf, (int(r.x - c), int(r.y - c)))

    def _draw_prisoners(self, active_pid: int):
        ray_colors = {
            0.0: (70, 85, 105),     # clear
            0.25: (125, 140, 165),  # wall
            0.5: (255, 80, 80),     # guard!
            0.75: (250, 210, 80),   # item / switch / barrier
            1.0: (90, 245, 145),    # freedom!
        }
        for p in self.env.prisoners:
            if not p.alive:
                pygame.draw.line(self.screen, (220, 65, 65), (p.x - 8, p.y - 8), (p.x + 8, p.y + 8), 3)
                pygame.draw.line(self.screen, (220, 65, 65), (p.x + 8, p.y - 8), (p.x - 8, p.y + 8), 3)
                continue

            # Draw AI raycasts if enabled
            if self.show_rays and p.pid == active_pid and not p.escaped:
                for ex, ey, _, htype in p.rays:
                    rc = ray_colors.get(htype, (120, 120, 120))
                    pygame.draw.line(self.screen, rc, (int(p.x), int(p.y)), (int(ex), int(ey)), 1)
                    if htype > 0.0:
                        pygame.draw.circle(self.screen, rc, (int(ex), int(ey)), 3)

            px, py = int(p.x), int(p.y)
            col = COLORS["prisoner_hidden"] if p.hidden else COLORS["prisoner"]
            if p.escaped:
                col = (90, 240, 145)
            pygame.draw.circle(self.screen, col, (px, py), int(PRISONER_RADIUS))
            illegal, _ = self.env.get_prisoner_legal_status(p)
            ring = (255, 85, 85) if illegal else ((255, 255, 255) if p.pid == active_pid else (35, 35, 45))
            pygame.draw.circle(self.screen, ring, (px, py), int(PRISONER_RADIUS), 2)

            # Facing dot
            fx = px + int(math.cos(p.angle) * (PRISONER_RADIUS - 2))
            fy = py + int(math.sin(p.angle) * (PRISONER_RADIUS - 2))
            pygame.draw.circle(self.screen, (255, 255, 255), (fx, fy), 2)

    def _draw_stones_and_text(self):
        for st in self.env.flying_stones:
            # Bright glowing trail behind thrown stone so viewers clearly see it
            for t in range(1, 5):
                tx = int(st.x - st.vx * t * 0.9)
                ty = int(st.y - st.vy * t * 0.9)
                pygame.draw.circle(self.screen, (80, 175, 235), (tx, ty), max(1, 5 - t))
            pygame.draw.circle(self.screen, (255, 255, 255), (int(st.x), int(st.y)), 6)
            pygame.draw.circle(self.screen, (110, 225, 255), (int(st.x), int(st.y)), 4)

        for ft in self.env.floating_texts:
            surf = self.font_sm.render(ft.text, True, ft.color)
            self.screen.blit(surf, (int(ft.x - surf.get_width() // 2), int(ft.y)))

    def _draw_guard_rays(self):
        ray_colors = {
            0.0: (55, 75, 110),
            0.25: (95, 130, 185),
            0.5: (255, 150, 50),   # spotted wanted prisoner!
            0.75: (190, 140, 255), # door/wall/switch
            1.0: (90, 210, 255),   # partner guard
        }
        for g in self.env.guards:
            for ex, ey, _, htype in g.rays:
                rc = ray_colors.get(htype, (100, 130, 180))
                pygame.draw.line(self.screen, rc, (int(g.x), int(g.y)), (int(ex), int(ey)), 1)
                if htype > 0.0:
                    pygame.draw.circle(self.screen, rc, (int(ex), int(ey)), 3)

    def _draw_brain_overlay(self, brain_viz):
        """Draw live neural network activations in a compact translucent card."""
        bw, bh = 232, 156
        bx, by = 10, MAP_HEIGHT - bh - 10
        card = pygame.Surface((bw, bh), pygame.SRCALPHA)
        card.fill((14, 17, 24, 205))
        pygame.draw.rect(card, (65, 80, 108, 220), (0, 0, bw, bh), 1, border_radius=6)

        title = self.font_xs.render("МОЗГ ИИ (нейроны)", True, (195, 215, 245))
        card.blit(title, (8, 5))

        inputs = brain_viz["inputs"]
        hidden = brain_viz["hidden"]
        outputs = brain_viz["outputs"]
        w1 = brain_viz["w1"]
        w2 = brain_viz["w2"]

        # Sample up to 14 key inputs for clean visualization
        in_idx = [0, 2, 4, 6, 8, 10, 24, 25, 30, 31, 32, 36, 37, 39]
        in_idx = [i for i in in_idx if i < len(inputs)]
        in_pts = [(22, 26 + int(i * (bh - 36) / max(1, len(in_idx) - 1))) for i in range(len(in_idx))]

        h_count = min(12, len(hidden))
        h_pts = [(104, 28 + int(i * (bh - 40) / max(1, h_count - 1))) for i in range(h_count)]

        out_labels = ["Шаг X", "Шаг Y", "Скор.", "Действ.", "Камень"]
        out_pts = [(172, 34 + int(i * (bh - 52) / max(1, len(outputs) - 1))) for i in range(len(outputs))]

        # Connections (subset for clarity)
        for ii, idx_in in enumerate(in_idx):
            val = float(inputs[idx_in])
            for hi in range(h_count):
                w = float(w1[idx_in, hi])
                if abs(w) > 0.28:
                    strength = min(1.0, abs(w * val))
                    col = (80, 210, 145, int(40 + 130 * strength)) if w * val >= 0 else (235, 95, 95, int(40 + 130 * strength))
                    pygame.draw.line(card, col, in_pts[ii], h_pts[hi], 1)

        for hi in range(h_count):
            hv = float(hidden[hi])
            for oi in range(len(outputs)):
                w = float(w2[hi, oi])
                if abs(w) > 0.2:
                    strength = min(1.0, abs(w * hv))
                    col = (95, 225, 255, int(45 + 160 * strength)) if w * hv >= 0 else (245, 105, 105, int(45 + 160 * strength))
                    pygame.draw.line(card, col, h_pts[hi], out_pts[oi], 1)

        def act_color(v: float):
            v = max(-1.0, min(1.0, float(v)))
            if v >= 0:
                return (int(55 + 65 * v), int(90 + 155 * v), int(90 + 110 * v))
            return (int(90 + 160 * (-v)), int(60), int(65))

        for ii, idx_in in enumerate(in_idx):
            pygame.draw.circle(card, act_color(inputs[idx_in]), in_pts[ii], 3)
        for hi in range(h_count):
            pygame.draw.circle(card, act_color(hidden[hi]), h_pts[hi], 4)
        for oi in range(len(outputs)):
            pygame.draw.circle(card, act_color(outputs[oi]), out_pts[oi], 5)
            lbl = self.font_xs.render(out_labels[oi] if oi < len(out_labels) else f"O{oi}", True, (215, 225, 238))
            card.blit(lbl, (out_pts[oi][0] + 9, out_pts[oi][1] - 6))

        self.screen.blit(card, (bx, by))

    def _draw_hud(self, active_pid: int, extra_banner: str, training_stats=None, controls_lines=None):
        hx = MAP_WIDTH
        pygame.draw.rect(self.screen, COLORS["hud_bg"], (hx, 0, HUD_WIDTH, SCREEN_HEIGHT))
        pygame.draw.line(self.screen, COLORS["hud_border"], (hx, 0), (hx, SCREEN_HEIGHT), 2)

        x = hx + 14
        y = 14

        # Title
        title = self.font_lg.render("ПОБЕГ ИЗ ТЮРЬМЫ ИИ", True, COLORS["text"])
        self.screen.blit(title, (x, y))
        y += 28

        if extra_banner:
            b = self.font_sm.render(extra_banner, True, (110, 225, 255))
            self.screen.blit(b, (x, y))
            y += 20

        # Time / Phase box
        if self.env.is_blackout:
            phase_txt = f"БЛЭКАУТ ({self.env.blackout_timer // 60 + 1}с)"
            phase_col = (255, 95, 95)
        elif self.env.is_night:
            phase_txt = "НОЧЬ   (Стелс!)"
            phase_col = (145, 170, 255)
        else:
            phase_txt = "ДЕНЬ   (Работа!)"
            phase_col = (255, 200, 85)

        self.screen.blit(self.font_md.render(phase_txt, True, phase_col), (x, y))
        y += 20

        # Cycle progress bar
        prog = self.env.day_progress()
        pygame.draw.rect(self.screen, (40, 46, 60), (x, y, HUD_WIDTH - 28, 7), border_radius=3)
        pygame.draw.rect(self.screen, phase_col, (x, y, int((HUD_WIDTH - 28) * prog), 7), border_radius=3)
        y += 18

        p = self.env.prisoners[active_pid]

        # Status + Legal Status + Stamina
        state_str = "СБЕЖАЛ!" if p.escaped else ("ПОЙМАН" if not p.alive else ("СПРЯТАН" if p.hidden else ("СПРИНТ" if p.sprinting else ("КРАДЁТСЯ" if p.sneaking else "ИДЁТ"))))
        self.screen.blit(self.font_sm.render(f"Зек #{p.pid}: {state_str}", True, COLORS["text"]), (x, y))
        y += 17
        illegal, reason = self.env.get_prisoner_legal_status(p)
        reason_ru = {
            "CRIME!": "ТРЕВОГА",
            "RESTRICTED": "ОХР. ЗОНА",
            "CONTRABAND": "КОНТРАБАНДА",
            "CELL LOITER": "В КАМЕРЕ",
            "CURFEW": "ОТБОЙ",
            "TRUANT": "ПРОГУЛ",
            "WORKING": "В ЦЕХУ",
            "SAFE": "НОРМА",
        }.get(reason, reason)
        leg_txt = f"РОЗЫСК ({reason_ru})" if illegal else ("АЛИБИ ЕСТЬ" if p.has_alibi else "НОРМА (В цех!)")
        leg_col = (255, 100, 100) if illegal else (110, 235, 145)
        self.screen.blit(self.font_sm.render(leg_txt, True, leg_col), (x, y))
        y += 17
        # Stamina + Work shift progress bar
        w_pct = p.work_progress / WORK_SHIFT_MAX
        st_pct = p.stamina / PRISONER_MAX_STAMINA
        pygame.draw.rect(self.screen, (40, 46, 60), (x, y, HUD_WIDTH - 28, 6), border_radius=3)
        pygame.draw.rect(self.screen, (85, 215, 145), (x, y, int((HUD_WIDTH - 28) * st_pct), 6), border_radius=3)
        y += 9
        pygame.draw.rect(self.screen, (40, 46, 60), (x, y, HUD_WIDTH - 28, 5), border_radius=2)
        pygame.draw.rect(self.screen, (240, 180, 65), (x, y, int((HUD_WIDTH - 28) * w_pct), 5), border_radius=2)
        y += 13

        # Inventory
        self.screen.blit(self.font_md.render("ИНВЕНТАРЬ", True, COLORS["text_dim"]), (x, y))
        y += 18
        inv_items = [
            ("Кирка (Стена X)", p.has_pickaxe, (230, 165, 65)),
            ("Ключ-карта (Дверь D)", p.has_keycard, (80, 215, 255)),
            ("Отмычка (Вент. V)", p.has_screwdriver, (160, 235, 130)),
            (f"Камни-приманки: {p.stones}", p.stones > 0, (185, 190, 200)),
        ]
        for label, has_it, col in inv_items:
            draw_col = col if has_it else (75, 82, 95)
            prefix = "[+]" if has_it else "[ ]"
            self.screen.blit(self.font_sm.render(f"{prefix} {label}", True, draw_col), (x, y))
            y += 17

        y += 10
        pygame.draw.line(self.screen, COLORS["hud_border"], (x, y), (hx + HUD_WIDTH - 14, y), 1)
        y += 10

        # Live Reward Score & Breakdown (or Training History Chart!)
        score_col = (110, 240, 145) if p.total_reward >= 0 else (255, 115, 115)
        self.screen.blit(self.font_lg.render(f"СЧЁТ: {p.total_reward:+.1f}", True, score_col), (x, y))
        y += 23

        if training_stats is not None:
            g0_score = self.env.guards[0].total_reward if self.env.guards else 0.0
            g_col = (100, 185, 255) if g0_score >= 0 else (255, 130, 130)
            self.screen.blit(self.font_sm.render(f"КОП #0: {g0_score:+.1f}", True, g_col), (x, y))
            y += 18

            p_hist = training_stats.get("p_best", [])
            g_hist = training_stats.get("g_best", [])
            esc_tot = training_stats.get("total_escapes", 0)
            arr_tot = training_stats.get("total_arrests", 0)
            self.screen.blit(self.font_xs.render(f"Побеги: {esc_tot} | Аресты: {arr_tot}", True, COLORS["text"]), (x, y))
            y += 16

            # Mini evolution chart
            cw, ch = HUD_WIDTH - 28, 72
            pygame.draw.rect(self.screen, (15, 18, 25), (x, y, cw, ch), border_radius=4)
            pygame.draw.rect(self.screen, COLORS["hud_border"], (x, y, cw, ch), 1, border_radius=4)
            all_vals = p_hist + g_hist
            if len(p_hist) >= 2 and all_vals:
                vmin = min(all_vals)
                vmax = max(all_vals)
                span = max(10.0, vmax - vmin)

                def plot_line(vals, col):
                    pts = []
                    for i, v in enumerate(vals[-60:]):
                        px_i = x + 4 + int((cw - 8) * i / max(1, len(vals[-60:]) - 1))
                        py_i = y + ch - 5 - int((ch - 10) * (v - vmin) / span)
                        pts.append((px_i, py_i))
                    if len(pts) >= 2:
                        pygame.draw.lines(self.screen, col, False, pts, 2)

                plot_line(p_hist, (255, 155, 65))
                plot_line(g_hist, (85, 175, 255))
            else:
                self.screen.blit(self.font_xs.render("График со 2-го пок...", True, COLORS["text_dim"]), (x + 8, y + 28))
            y += ch + 6
        else:
            self.screen.blit(self.font_xs.render("Детализация очков:", True, COLORS["text_dim"]), (x, y))
            y += 15

            bd_ru = {
                "explore_tile": "разведка",
                "workshop_tile": "тайл_цеха",
                "workshop_approach": "к_цеху",
                "reach_workshop": "цех",
                "workbench_contact": "верстак",
                "work_progress": "работа",
                "work_shift_done": "смена_ок",
                "work_shift_first": "1-я_смена",
                "work_shift_second": "2-я_смена", 
                "pickup_tool": "предмет",
                "flip_switch": "блэкаут",
                "throw_stone_lure": "отвлечение",
                "dig_progress": "подкоп",
                "vent_progress": "взлом_люка",
                "unlock_door": "дверь_недоступна",
                "escape_vent": "побег_люк_1500",
                "escape_wall": "побег_стена_1500",
                "hide_from_beam": "стелс",
                "escape": "побег_1000",
                "all_escaped_bonus": "все_сбежали_10000",
                "step_penalty": "время",
                "stuck_penalty": "тупик",
                "cell_camp_penalty": "в_камере",
                "truant_penalty": "прогул",
                "guard_beat": "удар_копа",
                "laser_hit": "лазер",
                "spotted_tick": "замечен",
                "caught": "арест",
            }
            sorted_bd = sorted(p.reward_breakdown.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
            for k, v in sorted_bd:
                c = (130, 225, 155) if v >= 0 else (245, 125, 125)
                label_k = bd_ru.get(k, k)
                self.screen.blit(self.font_xs.render(f" {label_k:<15} {v:+7.1f}", True, c), (x, y))
                y += 14

        # Controls at bottom
        cy = SCREEN_HEIGHT - 165
        pygame.draw.line(self.screen, COLORS["hud_border"], (x, cy - 8), (hx + HUD_WIDTH - 14, cy - 8), 1)
        controls = controls_lines or [
            "УПРАВЛЕНИЕ (Тест):",
            " WASD / Стрелки : Ходьба",
            " Shift : Красться (тихо)",
            " Space : Бег (шумно)",
            " E : Цех / Копать / Свет",
            " Q : Кинуть камень",
            " R : Лучи зрения ИИ",
            " N : День / Ночь",
            " Backspace : Сброс",
        ]
        for i, line in enumerate(controls):
            col = COLORS["text_dim"] if i == 0 else COLORS["text"]
            self.screen.blit(self.font_xs.render(line, True, col), (x, cy + i * 16))
