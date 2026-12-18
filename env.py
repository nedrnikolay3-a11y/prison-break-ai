"""Core Prison Break simulation environment (headless-ready for RL & human play)."""

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from config import (
    BLACKOUT_DURATION_STEPS,
    CAMERA_FOV_DEG,
    CAMERA_SWEEP_SPEED,
    CAMERA_VIEW_DIST,
    CELL_GRACE_TICKS,
    DAY_LENGTH_STEPS,
    DIG_DAMAGE_PER_ACTION,
    EPISODE_MAX_STEPS,
    GRID_COLS,
    GRID_ROWS,
    GUARD_FOV_DEG,
    GUARD_INVESTIGATE_TIME,
    GUARD_RADIUS,
    GUARD_REWARDS,
    GUARD_SPEED_CHASE,
    GUARD_SPEED_INVESTIGATE,
    GUARD_SPEED_PATROL,
    GUARD_SUSPICION_DECAY,
    GUARD_SUSPICION_GAIN,
    GUARD_VIEW_DIST_BLACKOUT,
    GUARD_VIEW_DIST_DAY,
    GUARD_VIEW_DIST_NIGHT,
    LASER_COOLDOWN_STEPS,
    MAP_HEIGHT,
    MAP_WIDTH,
    NOISE_DIG,
    NOISE_LASER,
    NOISE_SNEAK,
    NOISE_SPRINT,
    NOISE_STONE,
    NOISE_SWITCH,
    NOISE_WALK,
    NUM_RAYS,
    PRISONER_MAX_STAMINA,
    PRISONER_RADIUS,
    PRISONER_SPEED_SNEAK,
    PRISONER_SPEED_SPRINT,
    PRISONER_SPEED_WALK,
    RAY_MAX_DIST,
    REWARDS,
    STAMINA_DRAIN_SPRINT,
    STAMINA_REGEN,
    STONE_COOLDOWN_STEPS,
    SWITCH_COOLDOWN_STEPS,
    TILE_SIZE,
    TRUANT_GRACE_TICKS,
    VENT_OPEN_SPEED,
    WORK_SHIFT_MAX,
    WORK_SPEED,
)
from prison_map import CAMERA_SPECS, ITEM_SPAWNS, PATROL_ROUTES, PrisonMap


def normalize_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def angle_diff(a: float, b: float) -> float:
    return abs(normalize_angle(a - b))


def tile_center(col: int, row: int) -> Tuple[float, float]:
    return (col + 0.5) * TILE_SIZE, (row + 0.5) * TILE_SIZE


_RAY_DIRS: List[Tuple[float, float]] = [
    (math.cos((2.0 * math.pi * i) / NUM_RAYS), math.sin((2.0 * math.pi * i) / NUM_RAYS))
    for i in range(NUM_RAYS)
]


@dataclass
class Prisoner:
    pid: int
    x: float
    y: float
    angle: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    stamina: float = PRISONER_MAX_STAMINA
    sneaking: bool = False
    sprinting: bool = False
    hidden: bool = False
    alive: bool = True
    escaped: bool = False

    # Inventory
    has_pickaxe: bool = False
    has_keycard: bool = False
    has_screwdriver: bool = False
    stones: int = 0

    # Counters & cooldowns
    work_ticks: int = 0
    work_progress: float = 0.0
    work_shifts: int = 0
    last_work_shift_day: int = -1
    has_alibi: bool = False
    day_idle_ticks: int = 0
    stone_cooldown: int = 0
    crime_timer: int = 0
    cell_ticks: int = 0
    hit_cooldown: int = 0
    laser_cooldown: int = 0
    camera_spotted_timer: int = 0
    workshop_approach_reward: float = 0.0
    escape_approach_reward: float = 0.0
    escape_proximity_rewarded: set = field(default_factory=set)
    escape_route_progress_reward: float = 0.0
    escape_delay_reward: float = 0.0
    escape_target: Optional[Tuple[float, float, str]] = None
    reached_workshop: bool = False
    contacted_workbench: bool = False
    visited_tiles: set = field(default_factory=set)
    collected_item_ids: set = field(default_factory=set)
    escape_route: Optional[str] = None
    total_reward: float = 0.0
    reward_breakdown: Dict[str, float] = field(default_factory=dict)

    # Compact temporal memory for the next decision (not a recurrent hidden state).
    temporal_prev_workshop_distance: float = -1.0
    temporal_prev_escape_distance: float = -1.0
    temporal_prev_cell_distance: float = -1.0
    temporal_prev_guard_distance: float = -1.0
    temporal_last_action: Tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)

    # Cached raycast hits for AI input & visualization: (end_x, end_y, dist_norm, hit_code)
    rays: List[Tuple[float, float, float, float]] = field(default_factory=list)


@dataclass
class Guard:
    gid: int
    x: float
    y: float
    angle: float
    route: List[Tuple[int, int]]
    waypoint_idx: int = 0
    state: str = "PATROL"  # "PATROL", "SUSPICIOUS", "CHASE", "RESET_POWER"
    suspicion: float = 0.0  # 0..100
    target_pos: Optional[Tuple[float, float]] = None
    investigate_timer: int = 0
    target_prisoner_id: Optional[int] = None
    visited_tiles: set = field(default_factory=set)
    total_reward: float = 0.0
    reward_breakdown: Dict[str, float] = field(default_factory=dict)
    rays: List[Tuple[float, float, float, float]] = field(default_factory=list)
    last_alert_pos: Optional[Tuple[float, float]] = None
    last_alert_timer: int = 0
    spotted_rel: Tuple[float, float] = (0.0, 0.0)
    sees_wanted: bool = False


@dataclass
class SecurityCamera:
    cid: int
    x: float
    y: float
    base_angle: float
    sweep_range: float
    angle: float
    phase: float = 0.0
    alert_timer: int = 0


@dataclass
class WorldItem:
    x: float
    y: float
    item_type: str  # "pickaxe", "keycard", "screwdriver", "stone"
    collected: bool = False


@dataclass
class NoiseRipple:
    x: float
    y: float
    max_radius: float
    current_radius: float = 6.0
    alpha: float = 255.0
    color: Tuple[int, int, int] = (230, 230, 140)


@dataclass
class FlyingStone:
    owner_id: int
    x: float
    y: float
    vx: float
    vy: float
    steps_left: int


@dataclass
class FloatingText:
    x: float
    y: float
    text: str
    color: Tuple[int, int, int]
    ttl: int = 55


class PrisonEnv:
    """Interactive & RL-ready Prison Break simulation."""

    def __init__(self, num_prisoners: int = 1, enable_visual_fx: bool = True, shared_items: bool = True, security_enabled: bool = True):
        self.num_prisoners = num_prisoners
        self.enable_visual_fx = enable_visual_fx
        self.shared_items = shared_items
        self.security_enabled = security_enabled
        self.pmap = PrisonMap()

        self.step_count = 0
        self.blackout_timer = 0
        self.switch_cooldown = 0
        self.all_escaped_rewarded = False
        self.all_caught_rewarded = False
        self.route_escape_counts: Dict[str, int] = {"vent": 0, "wall": 0}
        self.force_night: Optional[bool] = None  # Debug toggle for testing

        self.prisoners: List[Prisoner] = []
        self.guards: List[Guard] = []
        self.cameras: List[SecurityCamera] = []
        self.items: List[WorldItem] = []
        self.ripples: List[NoiseRipple] = []
        self.flying_stones: List[FlyingStone] = []
        self.floating_texts: List[FloatingText] = []

        self._bfs_cache: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {}
        self.bait_metrics: Dict[str, object] = {}
        self.reset()

    def reset(self, randomize: bool = True) -> List[np.ndarray]:
        self.pmap.reset_dynamic()
        self.step_count = 0
        self.blackout_timer = 0
        self.switch_cooldown = 0
        self.all_escaped_rewarded = False
        self.all_caught_rewarded = False
        self.route_escape_counts = {"vent": 0, "wall": 0}
        self.bait_metrics = {
            "arrest_events": [],
            "bait_like_arrests": 0,
            "escapes_after_bait": 0,
            "bait_escape_delays": [],
        }
        self.force_night = None
        self._bfs_cache.clear()

        rng = np.random.default_rng()
        self.prisoners.clear()
        self.guards.clear()
        self.cameras.clear()
        spawns = self.pmap.prisoner_spawns or [(2, 2)]
        for i in range(self.num_prisoners):
            if randomize:
                sc, sr = spawns[int(rng.integers(0, len(spawns)))]
                ox = float(rng.uniform(-6.0, 6.0))
                oy = float(rng.uniform(-6.0, 6.0))
            else:
                sc, sr = spawns[i % len(spawns)]
                ox = ((i % 3) - 1) * 10.0 if self.num_prisoners > 1 else 0.0
                oy = ((i // 3) % 2) * 10.0 if self.num_prisoners > 1 else 0.0
            cx, cy = tile_center(sc, sr)
            p = Prisoner(pid=i, x=cx + ox, y=cy + oy)
            p.visited_tiles.add((int(p.x // TILE_SIZE), int(p.y // TILE_SIZE)))
            self.prisoners.append(p)

        self.guards.clear()
        if self.security_enabled:
            for idx, route in enumerate(PATROL_ROUTES):
                start_wp = int(rng.integers(0, min(4, len(route)))) if randomize else 0
                next_wp = (start_wp + 1) % len(route)
                gx, gy = tile_center(*route[start_wp])
                nx, ny = tile_center(*route[next_wp])
                ang = math.atan2(ny - gy, nx - gx)
                g = Guard(gid=idx, x=gx, y=gy, angle=ang, route=route, waypoint_idx=next_wp)
                g.visited_tiles.add(route[start_wp])
                self.guards.append(g)

        # Cameras remain present in the guardless phase; only patrol guards are removed.
        self.cameras.clear()
        for idx, spec in enumerate(CAMERA_SPECS):
            cx, cy = tile_center(spec.col, spec.row)
            self.cameras.append(
                SecurityCamera(
                    cid=idx,
                    x=cx,
                    y=cy,
                    base_angle=spec.base_angle,
                    sweep_range=spec.sweep_range,
                    angle=spec.base_angle,
                    phase=idx * 1.3,
                )
            )

        self.items.clear()
        for col, row, itype in ITEM_SPAWNS:
            ix, iy = tile_center(col, row)
            self.items.append(WorldItem(x=ix, y=iy, item_type=itype))

        self.ripples.clear()
        self.flying_stones.clear()
        self.floating_texts.clear()

        for p in self.prisoners:
            self._update_rays(p)
        for g in self.guards:
            self._update_guard_rays(g)

        return [self.get_observation(i) for i in range(self.num_prisoners)]

    @property
    def is_night(self) -> bool:
        if self.force_night is not None:
            return self.force_night
        cycle_pos = self.step_count % (2 * DAY_LENGTH_STEPS)
        return cycle_pos >= DAY_LENGTH_STEPS

    @property
    def is_blackout(self) -> bool:
        return self.blackout_timer > 0

    def day_progress(self) -> float:
        cycle_pos = self.step_count % (2 * DAY_LENGTH_STEPS)
        return (cycle_pos % DAY_LENGTH_STEPS) / float(DAY_LENGTH_STEPS)

    def get_prisoner_legal_status(self, p: Prisoner) -> Tuple[bool, str]:
        """Return (is_illegal, reason_label)."""
        if p.crime_timer > 0:
            return True, "CRIME!"
        col = int(p.x // TILE_SIZE)
        row = int(p.y // TILE_SIZE)
        tile = self.pmap.get_tile(col, row)
        if tile in ("R", "Z"):
            return True, "RESTRICTED"
        # Inside Workshop during Day is legal (even right after crafting a tool)
        if not self.is_night and tile in ("W", "M"):
            return False, "WORKING"
        if p.has_pickaxe or p.has_keycard or p.has_screwdriver:
            return True, "CONTRABAND"
        if tile in ("C", "B"):
            if p.cell_ticks > CELL_GRACE_TICKS:
                return True, "CELL LOITER"
            return False, "SAFE"
        if self.is_night:
            return True, "CURFEW"
        if not p.has_alibi and p.day_idle_ticks > TRUANT_GRACE_TICKS:
            return True, "TRUANT"
        return False, "SAFE"

    def _add_reward(self, p: Prisoner, key: str, custom_val: Optional[float] = None, popup: Optional[str] = None):
        val = REWARDS[key] if custom_val is None else custom_val
        p.total_reward += val
        p.reward_breakdown[key] = p.reward_breakdown.get(key, 0.0) + val
        if popup and self.enable_visual_fx:
            color = (110, 235, 140) if val > 0 else (255, 105, 105)
            self.floating_texts.append(FloatingText(x=p.x, y=p.y - 16, text=popup, color=color))

    def _add_guard_reward(self, g: Guard, key: str, custom_val: Optional[float] = None, popup: Optional[str] = None):
        val = GUARD_REWARDS[key] if custom_val is None else custom_val
        g.total_reward += val
        g.reward_breakdown[key] = g.reward_breakdown.get(key, 0.0) + val
        if popup and self.enable_visual_fx:
            color = (100, 195, 255) if val > 0 else (255, 110, 110)
            self.floating_texts.append(FloatingText(x=g.x, y=g.y - 18, text=popup, color=color))

    def _nearest_workbench_distance(self, x: float, y: float) -> float:
        """Distance to the nearest workbench for bounded reward shaping."""
        if not self.pmap.workbenches:
            return float("inf")
        return min(
            math.hypot(tile_center(wc, wr)[0] - x, tile_center(wc, wr)[1] - y)
            for wc, wr in self.pmap.workbenches
        )

    def _nearest_cell_distance(self, x: float, y: float) -> float:
        """Distance to the nearest cell tile for Night return-home shaping."""
        cells = [(c, r) for r, row in enumerate(self.pmap.grid) for c, ch in enumerate(row) if ch in ("C", "B")]
        if not cells:
            return float("inf")
        return min(math.hypot(tile_center(c, r)[0] - x, tile_center(c, r)[1] - y) for c, r in cells)

    def _nearest_escape_target(self, p: Prisoner) -> Optional[Tuple[float, float, str]]:
        """Return the closest exit that the prisoner can currently use."""
        targets: List[Tuple[float, float, str]] = []
        # Once the pickaxe is crafted, the Day 2 wall route takes priority;
        # otherwise the first-day screwdriver route targets the ventilation.
        if p.has_pickaxe:
            targets.extend((tile_center(c, r)[0], tile_center(c, r)[1], "wall") for c, r in self.pmap.cracked_walls)
        elif p.has_screwdriver:
            targets.extend((tile_center(c, r)[0], tile_center(c, r)[1], "vent") for c, r in self.pmap.vents)
        if not targets:
            return None
        return min(targets, key=lambda t: math.hypot(t[0] - p.x, t[1] - p.y))

    def _escape_target_distance(self, p: Prisoner) -> float:
        target = self._nearest_escape_target(p)
        if target is None:
            return float("inf")
        return math.hypot(target[0] - p.x, target[1] - p.y)

    def _emit_noise(self, x: float, y: float, radius: float, color=(240, 220, 120), owner_prisoner: Optional[Prisoner] = None) -> bool:
        if radius <= 0:
            return False
        if self.enable_visual_fx:
            self.ripples.append(NoiseRipple(x=x, y=y, max_radius=radius, color=color))

        alerted_any = False
        for g in self.guards:
            dist = math.hypot(g.x - x, g.y - y)
            if dist <= radius:
                g.last_alert_pos = (x, y)
                g.last_alert_timer = GUARD_INVESTIGATE_TIME
                if g.state != "CHASE":
                    if g.state == "PATROL":
                        alerted_any = True
                    g.state = "SUSPICIOUS"
                    g.target_pos = (x, y)
                    g.investigate_timer = GUARD_INVESTIGATE_TIME
                    g.suspicion = max(g.suspicion, 35.0)
        return alerted_any

    def _move_circle(self, x: float, y: float, dx: float, dy: float, radius: float, allow_outside: bool = True) -> Tuple[float, float]:
        """Move circle with smooth axis-separated sliding against solid tiles."""
        # Move X
        nx = max(radius, min(MAP_WIDTH - radius, x + dx))
        nx, y = self._resolve_tile_collisions(nx, y, radius, allow_outside=allow_outside)
        # Move Y
        ny = max(radius, min(MAP_HEIGHT - radius, y + dy))
        nx, ny = self._resolve_tile_collisions(nx, ny, radius, allow_outside=allow_outside)
        return nx, ny

    def _resolve_tile_collisions(self, x: float, y: float, radius: float, allow_outside: bool = True) -> Tuple[float, float]:
        min_c = max(0, int((x - radius) // TILE_SIZE) - 1)
        max_c = min(GRID_COLS - 1, int((x + radius) // TILE_SIZE) + 1)
        min_r = max(0, int((y - radius) // TILE_SIZE) - 1)
        max_r = min(GRID_ROWS - 1, int((y + radius) // TILE_SIZE) + 1)

        for r in range(min_r, max_r + 1):
            for c in range(min_c, max_c + 1):
                blocked = self.pmap.is_solid(c, r) or (not allow_outside and self.pmap.grid[r][c] == "O")
                if not blocked:
                    continue
                rx = c * TILE_SIZE
                ry = r * TILE_SIZE
                closest_x = max(rx, min(x, rx + TILE_SIZE))
                closest_y = max(ry, min(y, ry + TILE_SIZE))
                vx = x - closest_x
                vy = y - closest_y
                dist_sq = vx * vx + vy * vy
                if dist_sq < radius * radius:
                    dist = math.sqrt(dist_sq)
                    if dist > 1e-6:
                        overlap = radius - dist
                        x += (vx / dist) * overlap
                        y += (vy / dist) * overlap
                    else:
                        # Circle center inside tile fallback: push out toward tile center vector
                        cx, cy = tile_center(c, r)
                        px, py = x - cx, y - cy
                        if abs(px) > abs(py):
                            x += math.copysign(radius, px if px != 0 else 1.0)
                        else:
                            y += math.copysign(radius, py if py != 0 else 1.0)
        return x, y

    def has_line_of_sight(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Check if segment (x1,y1)->(x2,y2) is clear of opaque tiles."""
        dx = x2 - x1
        dy = y2 - y1
        dist = math.hypot(dx, dy)
        if dist < 1e-5:
            return True
        steps = int(dist / 6.0) + 1
        inv = 1.0 / steps
        for s in range(1, steps):
            t = s * inv
            px = x1 + dx * t
            py = y1 + dy * t
            c = int(px // TILE_SIZE)
            r = int(py // TILE_SIZE)
            if self.pmap.is_opaque(c, r):
                return False
        return True

    def _next_bfs_step(self, start_col: int, start_row: int, goal_col: int, goal_row: int) -> Tuple[int, int]:
        """Grid BFS next tile for smart guard navigation around walls."""
        if (start_col, start_row) == (goal_col, goal_row):
            return (goal_col, goal_row)
        key = (start_col, start_row, goal_col, goal_row)
        if key in self._bfs_cache:
            return self._bfs_cache[key]

        queue = deque([(goal_col, goal_row)])
        came_from: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(goal_col, goal_row): None}

        while queue:
            cur = queue.popleft()
            if cur == (start_col, start_row):
                break
            cc, cr = cur
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nc, nr = cc + dc, cr + dr
                if (nc, nr) not in came_from and not self.pmap.is_solid(nc, nr):
                    came_from[(nc, nr)] = cur
                    queue.append((nc, nr))

        nxt = came_from.get((start_col, start_row))
        if nxt is None:
            return (goal_col, goal_row)
        self._bfs_cache[key] = nxt
        return nxt

    def _update_rays(self, p: Prisoner):
        """Cast NUM_RAYS at fixed world angles using fast grid march + analytical entity hits."""
        p.rays.clear()
        px, py = p.x, p.y
        grid = self.pmap.grid
        is_solid = self.pmap.is_solid
        inv_ts = 1.0 / TILE_SIZE
        step_size = 9.0
        g_rad_sq = (GUARD_RADIUS + 4.0) ** 2
        it_rad_sq = 144.0
        active_items = [(it.x, it.y) for it in self.items if not it.collected]
        guard_pts = [(g.x, g.y) for g in self.guards]

        for ca, sa in _RAY_DIRS:
            hit_dist = RAY_MAX_DIST
            hit_type = 0.0  # 0=nothing, 0.25=wall, 0.5=guard, 0.75=item/interact, 1.0=outside

            d = step_size
            while d <= RAY_MAX_DIST:
                col = int((px + ca * d) * inv_ts)
                row = int((py + sa * d) * inv_ts)
                if not (0 <= row < GRID_ROWS and 0 <= col < GRID_COLS):
                    hit_dist, hit_type = d, 0.25
                    break
                ch = grid[row][col]
                if ch == "O":
                    hit_dist, hit_type = d, 1.0
                    break
                if is_solid(col, row):
                    hit_type = 0.75 if ch in ("X", "D", "V") else 0.25
                    hit_dist = d
                    break
                if ch in ("P", "M") or (ch == "Z" and not self.is_blackout):
                    hit_dist, hit_type = d, 0.75
                    break
                d += step_size

            # Analytical ray-circle check against guards & items closer than wall hit
            for gx, gy in guard_pts:
                vx, vy = gx - px, gy - py
                proj = vx * ca + vy * sa
                if 0.0 < proj < hit_dist:
                    if vx * vx + vy * vy - proj * proj <= g_rad_sq:
                        hit_dist, hit_type = proj, 0.5

            for ix, iy in active_items:
                vx, vy = ix - px, iy - py
                proj = vx * ca + vy * sa
                if 0.0 < proj < hit_dist:
                    if vx * vx + vy * vy - proj * proj <= it_rad_sq:
                        hit_dist, hit_type = proj, 0.75

            p.rays.append((px + ca * hit_dist, py + sa * hit_dist, hit_dist / RAY_MAX_DIST, hit_type))

    def get_observation(self, idx: int) -> np.ndarray:
        """Build normalized 1D observation vector for prisoner `idx`."""
        p = self.prisoners[idx]
        obs: List[float] = []

        # 12 rays x 2 values (distance, type) = 24 floats
        for _, _, dist_norm, hit_type in p.rays:
            obs.append(dist_norm)
            obs.append(hit_type)

        # Agent internal state (12 floats)
        obs.append(p.x / MAP_WIDTH)
        obs.append(p.y / MAP_HEIGHT)
        obs.append(math.cos(p.angle))
        obs.append(math.sin(p.angle))
        obs.append(p.stamina / PRISONER_MAX_STAMINA)
        obs.append(1.0 if p.hidden else 0.0)
        obs.append(1.0 if self.is_night else 0.0)
        obs.append(1.0 if self.is_blackout else 0.0)
        obs.append(1.0 if p.has_pickaxe else 0.0)
        obs.append(1.0 if p.has_keycard else 0.0)
        obs.append(1.0 if p.has_screwdriver else 0.0)
        obs.append(min(p.stones, 3) / 3.0)
        illegal, _ = self.get_prisoner_legal_status(p)
        obs.append(1.0 if illegal else 0.0)
        obs.append(p.work_progress / WORK_SHIFT_MAX)
        obs.append(1.0 if p.has_alibi else 0.0)

        # Team context: escaped-prisoner count and escaped fraction.
        escaped_count = sum(1 for teammate in self.prisoners if teammate.escaped)
        obs.append(min(escaped_count, 10) / 10.0)

        # Nearest guard relative vector + alert level (3 floats)
        nearest_guard_distance = 0.0
        if self.guards:
            ng = min(self.guards, key=lambda g: (g.x - p.x) ** 2 + (g.y - p.y) ** 2)
            nearest_guard_distance = math.hypot(ng.x - p.x, ng.y - p.y)
            obs.append((ng.x - p.x) / MAP_WIDTH)
            obs.append((ng.y - p.y) / MAP_HEIGHT)
            obs.append(ng.suspicion / 100.0)
        else:
            obs.extend([0.0, 0.0, 0.0])

        # Compact temporal memory: signed progress over the previous observation
        # interval, recent alert, and the last decoded action. All values are
        # bounded so the old MLP remains numerically well behaved after migration.
        workshop_distance = self._nearest_workbench_distance(p.x, p.y)
        escape_distance = self._escape_target_distance(p)
        cell_distance = self._nearest_cell_distance(p.x, p.y)
        interval = 30.0
        def progress(current: float, previous: float) -> float:
            if not math.isfinite(current) or previous < 0.0:
                return 0.0
            return max(-1.0, min(1.0, (previous - current) / (TILE_SIZE * interval)))
        obs.extend([
            progress(workshop_distance, p.temporal_prev_workshop_distance),
            progress(escape_distance, p.temporal_prev_escape_distance),
            progress(cell_distance, p.temporal_prev_cell_distance),
            progress(nearest_guard_distance, p.temporal_prev_guard_distance),
            min(p.camera_spotted_timer, 120) / 120.0,
            min(p.crime_timer, 120) / 120.0,
            min(p.cell_ticks, 120) / 120.0,
            *p.temporal_last_action,
        ])
        p.temporal_prev_workshop_distance = workshop_distance if math.isfinite(workshop_distance) else -1.0
        p.temporal_prev_escape_distance = escape_distance if math.isfinite(escape_distance) else -1.0
        p.temporal_prev_cell_distance = cell_distance if math.isfinite(cell_distance) else -1.0
        p.temporal_prev_guard_distance = nearest_guard_distance

        return np.array(obs, dtype=np.float32)

    def _update_guard_rays(self, g: Guard, wanted_pts: Optional[List[Tuple[float, float, bool]]] = None):
        """Cast NUM_RAYS at fixed world angles using fast grid march + analytical entity hits."""
        g.rays.clear()
        gx, gy = g.x, g.y
        grid = self.pmap.grid
        is_solid = self.pmap.is_solid
        inv_ts = 1.0 / TILE_SIZE
        step_size = 9.0
        p_rad_sq = (PRISONER_RADIUS + 4.0) ** 2
        g_rad_sq = (GUARD_RADIUS + 4.0) ** 2

        if wanted_pts is None:
            wanted_pts = [
                (p.x, p.y, p.hidden)
                for p in self.prisoners
                if p.alive and not p.escaped and self.get_prisoner_legal_status(p)[0]
            ]
        other_guards = [(og.x, og.y) for og in self.guards if og.gid != g.gid]

        for ca, sa in _RAY_DIRS:
            hit_dist = RAY_MAX_DIST
            hit_type = 0.0  # 0=clear, 0.25=wall, 0.5=wanted prisoner, 0.75=barrier/switch, 1.0=other guard

            d = step_size
            while d <= RAY_MAX_DIST:
                col = int((gx + ca * d) * inv_ts)
                row = int((gy + sa * d) * inv_ts)
                if not (0 <= row < GRID_ROWS and 0 <= col < GRID_COLS):
                    hit_dist, hit_type = d, 0.25
                    break
                ch = grid[row][col]
                if ch == "O" or is_solid(col, row):
                    hit_type = 0.75 if ch in ("X", "D", "V") else 0.25
                    hit_dist = d
                    break
                if ch == "P":
                    hit_dist, hit_type = d, 0.75
                    break
                d += step_size

            for px, py, p_hidden in wanted_pts:
                vx, vy = px - gx, py - gy
                proj = vx * ca + vy * sa
                max_d = 32.0 if p_hidden else hit_dist
                if 0.0 < proj < max_d:
                    if vx * vx + vy * vy - proj * proj <= p_rad_sq:
                        hit_dist, hit_type = proj, 0.5

            for ogx, ogy in other_guards:
                vx, vy = ogx - gx, ogy - gy
                proj = vx * ca + vy * sa
                if 0.0 < proj < hit_dist:
                    if vx * vx + vy * vy - proj * proj <= g_rad_sq:
                        hit_dist, hit_type = proj, 1.0

            g.rays.append((gx + ca * hit_dist, gy + sa * hit_dist, hit_dist / RAY_MAX_DIST, hit_type))

    def get_guard_observation(self, gid: int) -> np.ndarray:
        """Build normalized 1D observation vector (36 floats) for AI guard `gid`."""
        g = self.guards[gid]
        obs: List[float] = []

        # 12 rays x 2 = 24 floats
        for _, _, dist_norm, hit_type in g.rays:
            obs.append(dist_norm)
            obs.append(hit_type)

        # Internal + sensory state (12 floats)
        obs.append(g.x / MAP_WIDTH)
        obs.append(g.y / MAP_HEIGHT)
        obs.append(math.cos(g.angle))
        obs.append(math.sin(g.angle))
        obs.append(1.0 if self.is_night else 0.0)
        obs.append(1.0 if self.is_blackout else 0.0)

        if g.last_alert_pos is not None and g.last_alert_timer > 0:
            obs.append((g.last_alert_pos[0] - g.x) / MAP_WIDTH)
            obs.append((g.last_alert_pos[1] - g.y) / MAP_HEIGHT)
            obs.append(g.last_alert_timer / float(GUARD_INVESTIGATE_TIME))
        else:
            obs.extend([0.0, 0.0, 0.0])

        obs.append(1.0 if g.sees_wanted else 0.0)
        obs.append(g.spotted_rel[0])
        obs.append(g.spotted_rel[1])

        return np.array(obs, dtype=np.float32)

    def step(self, actions: List[Dict], guard_actions: Optional[List[Dict]] = None) -> Tuple[List[np.ndarray], List[float], bool, Dict]:
        """Advance simulation by 1 tick.

        Each action dict supports:
          dx: float [-1..1], dy: float [-1..1],
          speed_mode: int (0=sneak, 1=walk, 2=sprint),
          interact: bool, throw_stone: bool
        """
        self.step_count += 1
        if self.blackout_timer > 0:
            self.blackout_timer -= 1
            if self.blackout_timer == 0:
                self._bfs_cache.clear()
        if self.switch_cooldown > 0:
            self.switch_cooldown -= 1

        prev_rewards = [p.total_reward for p in self.prisoners]

        # 1. Update Prisoners
        for i, p in enumerate(self.prisoners):
            if not p.alive or p.escaped:
                continue

            act = actions[i] if i < len(actions) else {}
            self._step_prisoner(p, act)

        # 2. Update Flying Stones
        self._step_stones()

        # Cameras remain active in every curriculum phase; only patrol guards are gated.
        self._step_cameras()
        if self.security_enabled:
            self._step_guards(guard_actions)

        # 5. Update Visual Effects
        if self.enable_visual_fx:
            self._step_fx()

        # 6. Recompute AI raycasts
        wanted_pts = [
            (p.x, p.y, p.hidden)
            for p in self.prisoners
            if p.alive and not p.escaped and self.get_prisoner_legal_status(p)[0]
        ]
        for p in self.prisoners:
            if p.alive and not p.escaped:
                self._update_rays(p)
        for g in self.guards:
            self._update_guard_rays(g, wanted_pts)

        # Group outcome bonus is only meaningful for swarm episodes. In 1v2
        # training, a single arrest/escape must not count as a full-group result.
        if self.num_prisoners > 1:
            all_escaped = all(p.escaped for p in self.prisoners)
            all_caught = all(not p.alive for p in self.prisoners)
            if all_escaped and not getattr(self, "all_escaped_rewarded", False):
                self.all_escaped_rewarded = True
                for p in self.prisoners:
                    self._add_reward(p, "all_escaped_bonus", popup="+10000 ВСЕ СБЕЖАЛИ!")
                for g in self.guards:
                    self._add_guard_reward(g, "all_prisoners_escaped", popup="-10000 ВСЕ СБЕЖАЛИ!")
            if all_caught and not getattr(self, "all_caught_rewarded", False):
                self.all_caught_rewarded = True
                for g in self.guards:
                    self._add_guard_reward(g, "catch_all_bonus", popup="+10000 ВСЕ ПОЙМАНЫ!")

        # Resolve bait hypotheses after every step: an arrest with several
        # teammates still alive is a candidate, and subsequent escapes within
        # the same episode/window are recorded without affecting fitness.
        for event in self.bait_metrics["arrest_events"]:
            if event["resolved"]:
                continue
            elapsed = self.step_count - event["step"]
            if elapsed > 600 or all((not p.alive) or p.escaped for p in self.prisoners):
                event["resolved"] = True
                event["escapes_after"] = sum(1 for p in self.prisoners if p.escaped) - event["escaped_before"]
                if event["bait_like"] and event["escapes_after"] > 0:
                    self.bait_metrics["escapes_after_bait"] += event["escapes_after"]
                    self.bait_metrics["bait_escape_delays"].append(elapsed)

        step_rewards = [p.total_reward - prev_rewards[i] for i, p in enumerate(self.prisoners)]
        all_finished = all((not p.alive) or p.escaped for p in self.prisoners)
        done = all_finished or (self.step_count >= EPISODE_MAX_STEPS)

        obs = [self.get_observation(i) for i in range(self.num_prisoners)]
        info = {
            "step": self.step_count,
            "is_night": self.is_night,
            "is_blackout": self.is_blackout,
            "escaped_count": sum(1 for p in self.prisoners if p.escaped),
            "caught_count": sum(1 for p in self.prisoners if not p.alive),
            "bait_like_arrests": int(self.bait_metrics["bait_like_arrests"]),
            "escapes_after_bait": int(self.bait_metrics["escapes_after_bait"]),
        }
        return obs, step_rewards, done, info

    def _step_prisoner(self, p: Prisoner, act: Dict):
        self._add_reward(p, "step_penalty")

        if p.stone_cooldown > 0:
            p.stone_cooldown -= 1
        if p.crime_timer > 0:
            p.crime_timer -= 1
        if p.hit_cooldown > 0:
            p.hit_cooldown -= 1
        if p.laser_cooldown > 0:
            p.laser_cooldown -= 1
        if p.camera_spotted_timer > 0:
            p.camera_spotted_timer -= 1

        dx = float(act.get("dx", 0.0))
        dy = float(act.get("dy", 0.0))
        mag = math.hypot(dx, dy)
        if mag > 1.0:
            dx /= mag
            dy /= mag
            mag = 1.0

        mode = int(act.get("speed_mode", 1))
        p.sneaking = mode == 0
        want_sprint = mode == 2 and mag > 0.1
        p.temporal_last_action = (
            max(-1.0, min(1.0, dx)),
            max(-1.0, min(1.0, dy)),
            -1.0 if mode == 0 else (1.0 if mode == 2 else 0.0),
            1.0 if act.get("interact", False) else 0.0,
            1.0 if act.get("throw_stone", False) else 0.0,
        )

        if want_sprint and p.stamina > 2.0:
            speed = PRISONER_SPEED_SPRINT
            p.sprinting = True
            p.stamina = max(0.0, p.stamina - STAMINA_DRAIN_SPRINT)
        elif p.sneaking:
            speed = PRISONER_SPEED_SNEAK
            p.sprinting = False
            p.stamina = min(PRISONER_MAX_STAMINA, p.stamina + STAMINA_REGEN)
        else:
            speed = PRISONER_SPEED_WALK
            p.sprinting = False
            p.stamina = min(PRISONER_MAX_STAMINA, p.stamina + STAMINA_REGEN * 0.7)

        vx = dx * speed
        vy = dy * speed
        p.vx, p.vy = vx, vy
        if mag > 0.1:
            p.angle = math.atan2(vy, vx)

        prev_px, prev_py = p.x, p.y
        prev_workshop_dist = self._nearest_workbench_distance(p.x, p.y)
        prev_escape_target = self._nearest_escape_target(p)
        prev_escape_dist = self._escape_target_distance(p)
        prev_cell_dist = self._nearest_cell_distance(p.x, p.y)
        p.x, p.y = self._move_circle(p.x, p.y, vx, vy, PRISONER_RADIUS)

        # Check current tile
        col = int(p.x // TILE_SIZE)
        row = int(p.y // TILE_SIZE)
        tile = self.pmap.get_tile(col, row)

        # Swarm spacing: reward each prisoner for staying outside the body of
        # the nearest active teammate. This only applies to multi-prisoner
        # episodes and is capped per prisoner to avoid farming.
        if self.num_prisoners > 1:
            teammates = [q for q in self.prisoners if q.pid != p.pid and q.alive and not q.escaped]
            if teammates:
                nearest_teammate = min(teammates, key=lambda q: math.hypot(q.x - p.x, q.y - p.y))
                teammate_dist = math.hypot(nearest_teammate.x - p.x, nearest_teammate.y - p.y)
                separation_radius = PRISONER_RADIUS * 2.0
                if teammate_dist > separation_radius and p.reward_breakdown.get("swarm_separation_reward", 0.0) < REWARDS["swarm_separation_cap"]:
                    self._add_reward(p, "swarm_separation_reward")

        # Continuous danger shaping: the closer a prisoner is to a guard,
        # the larger the per-tick penalty. It is bounded and only applies
        # while security is active, so the guardless curriculum is unchanged.
        if self.security_enabled and self.guards:
            nearest_guard_dist = min(math.hypot(g.x - p.x, g.y - p.y) for g in self.guards)
            radius = REWARDS["guard_proximity_radius"]
            if nearest_guard_dist < radius:
                closeness = (radius - nearest_guard_dist) / radius
                penalty = REWARDS["guard_proximity_penalty_max"] * (closeness ** 2)
                self._add_reward(p, "guard_proximity_penalty", custom_val=penalty)

        # Bounded potential shaping: reward progress toward the workshop only
        # before reaching it and never reward standing still or looping.
        if not p.reached_workshop and not (p.has_screwdriver or p.has_pickaxe):
            new_workshop_dist = self._nearest_workbench_distance(p.x, p.y)
            progress = max(0.0, prev_workshop_dist - new_workshop_dist)
            if progress > 0.0 and p.workshop_approach_reward < 100.0:
                shaped = min(progress * REWARDS["workshop_approach"], 100.0 - p.workshop_approach_reward)
                p.workshop_approach_reward += shaped
                self._add_reward(p, "workshop_approach", custom_val=shaped)

        # One-time route commitment reward: no per-tick/per-distance farming.
        current_escape_target = self._nearest_escape_target(p)
        if current_escape_target is not None:
            new_escape_dist = self._escape_target_distance(p)
            route = current_escape_target[2]
            if route not in p.escape_proximity_rewarded and new_escape_dist <= TILE_SIZE * 4.0:
                p.escape_proximity_rewarded.add(route)
                path_key = "escape_path_vent" if route == "vent" else "escape_path_wall"
                proximity_key = "escape_proximity_vent" if route == "vent" else "escape_proximity_wall"
                commit_key = "escape_commit_vent" if route == "vent" else "escape_commit_wall"
                self._add_reward(p, path_key)
                self._add_reward(p, proximity_key)
                self._add_reward(p, commit_key)

        # Exploration reward for stepping onto a new tile
        if (col, row) not in p.visited_tiles:
            p.visited_tiles.add((col, row))
            self._add_reward(p, "explore_tile")
            if tile in ("W", "M"):
                self._add_reward(p, "workshop_tile")

        if tile in ("W", "M") and not p.reached_workshop:
            p.reached_workshop = True
            self._add_reward(p, "reach_workshop", popup="+50 ЦЕХ!")

        # Strong penalty for staying inside the cell room too long
        if tile in ("C", "B"):
            p.cell_ticks += 1
            if p.cell_ticks > CELL_GRACE_TICKS:
                self._add_reward(p, "cell_camp_penalty")
        else:
            p.cell_ticks = max(0, p.cell_ticks - 2)

        # Night policy: the cell is the safe destination; any other tile,
        # including the Workshop, receives the same curfew penalty.
        if self.is_night:
            p.day_idle_ticks = 0
            new_cell_dist = self._nearest_cell_distance(p.x, p.y)
            cell_progress = max(0.0, prev_cell_dist - new_cell_dist)
            if cell_progress > 0.0 and p.reward_breakdown.get("night_cell_approach", 0.0) < REWARDS["night_cell_approach_cap"]:
                shaped = min(
                    cell_progress * REWARDS["night_cell_approach"],
                    REWARDS["night_cell_approach_cap"] - p.reward_breakdown.get("night_cell_approach", 0.0),
                )
                self._add_reward(p, "night_cell_approach", custom_val=shaped)
            if tile in ("C", "B"):
                if p.reward_breakdown.get("night_cell_reward", 0.0) < 30.0:
                    self._add_reward(p, "night_cell_reward")
            else:
                self._add_reward(p, "night_outside_penalty")
        # Truancy check during Day (must work to earn Alibi!)
        elif not p.has_alibi and tile not in ("C", "B", "W", "M"):
            p.day_idle_ticks += 1
            if p.day_idle_ticks > TRUANT_GRACE_TICKS:
                self._add_reward(p, "truant_penalty")

        # Active Laser Gate tripwire
        if tile == "Z" and not self.is_blackout and p.laser_cooldown == 0:
            p.laser_cooldown = LASER_COOLDOWN_STEPS
            p.crime_timer = max(p.crime_timer, 240)
            self._add_reward(p, "laser_hit", popup="-12 ЛАЗЕР!")
            self._emit_noise(p.x, p.y, NOISE_LASER, color=(255, 55, 80))

        # Once a tool is acquired, staying alive is no longer the only objective:
        # apply a small bounded delay pressure until the prisoner commits to an
        # escape route. This prevents farming tools/work forever without making
        # a risky escape immediately suicidal.
        if (p.has_screwdriver or p.has_pickaxe) and not p.escaped and not p.escape_proximity_rewarded:
            if p.escape_delay_reward > REWARDS["escape_delay_cap"]:
                delay = max(REWARDS["escape_delay_after_tool"], REWARDS["escape_delay_cap"] - p.escape_delay_reward)
                self._add_reward(p, "escape_delay_after_tool", custom_val=delay)
                p.escape_delay_reward += delay

        # Check escape. Workshop routes are harder and therefore more valuable.
        if tile == "O":
            p.escaped = True
            reward_key = "escape_vent" if p.escape_route == "vent" else ("escape_wall" if p.escape_route == "wall" else "escape")
            if p.escape_route in ("vent", "wall"):
                route = p.escape_route
                prior = self.route_escape_counts[route]
                multiplier = max(
                    REWARDS["escape_route_min_multiplier"],
                    1.0 - prior * REWARDS["escape_route_decay"],
                )
                reward_value = REWARDS[reward_key] * multiplier
                self.route_escape_counts[route] += 1
                self._add_reward(p, "escape_route_scaled", custom_val=reward_value, popup=f"+{reward_value:.0f} ПОБЕГ!")
            else:
                self._add_reward(p, reward_key, popup=f"+{REWARDS[reward_key]:.0f} ПОБЕГ!")
            for g in self.guards:
                self._add_guard_reward(g, "prisoner_escaped", popup="-1000 СБЕЖАЛ!")
            return

        # Hiding check (shadow or locker + sneaking or nearly still)
        p.hidden = self.pmap.is_hiding_tile(col, row) and (p.sneaking or mag < 0.15)
        if not p.hidden and not act.get("interact", False):
            if math.hypot(p.x - prev_px, p.y - prev_py) < 0.35:
                self._add_reward(p, "stuck_penalty")
        if p.hidden and p.reward_breakdown.get("hide_from_beam", 0.0) < 15.0:
            # Small stealth reward (capped per episode to prevent infinite locker-camping)
            if any(math.hypot(g.x - p.x, g.y - p.y) < 190.0 for g in self.guards):
                self._add_reward(p, "hide_from_beam")

        # Footstep noise ripples every 16 ticks while moving
        if mag > 0.15 and not p.sneaking and self.step_count % 16 == 0:
            illegal, _ = self.get_prisoner_legal_status(p)
            if p.sprinting or self.is_night or illegal:
                noise_r = NOISE_SPRINT if p.sprinting else NOISE_WALK
                ripple_col = (255, 160, 90) if p.sprinting else (180, 195, 220)
                self._emit_noise(p.x, p.y, noise_r, color=ripple_col)

        # Pick up items on proximity
        for idx_it, it in enumerate(self.items):
            already = it.collected if self.shared_items else (idx_it in p.collected_item_ids)
            if not already and math.hypot(it.x - p.x, it.y - p.y) < PRISONER_RADIUS + 14.0:
                if self.shared_items:
                    it.collected = True
                else:
                    p.collected_item_ids.add(idx_it)
                if it.item_type == "pickaxe":
                    p.has_pickaxe = True
                    self._add_reward(p, "pickup_tool", custom_val=REWARDS["pickup_tool"], popup="+12 Кирка!")
                elif it.item_type == "keycard":
                    p.has_keycard = True
                    self._add_reward(p, "pickup_tool", custom_val=REWARDS["pickup_tool"], popup="+12 Ключ-карта!")
                elif it.item_type == "screwdriver":
                    p.has_screwdriver = True
                    self._add_reward(p, "pickup_tool", custom_val=REWARDS["pickup_tool"], popup="+12 Отмычка!")
                elif it.item_type == "stone":
                    p.stones += 1
                    self._add_reward(p, "pickup_tool", custom_val=REWARDS["pickup_tool"] * 0.5, popup="+15 Камень")

        # Auto-work when standing near Workbench (M) during Day (holding E works 1.5x faster!)
        # One shift per day: the second shift cannot start before Day 2.
        cycle_day = self.step_count // (2 * DAY_LENGTH_STEPS)
        can_work_today = (cycle_day == 0 and p.work_shifts == 0) or (cycle_day >= 1 and p.work_shifts == 1)
        if not self.is_night and p.work_shifts < 2 and can_work_today:
            for wc, wr in self.pmap.workbenches:
                wx, wy = tile_center(wc, wr)
                if math.hypot(wx - p.x, wy - p.y) <= TILE_SIZE * 1.45:
                    if not p.contacted_workbench:
                        p.contacted_workbench = True
                        self._add_reward(p, "workbench_contact", popup="+75 ВЕРСТАК!")
                    mult = 1.5 if act.get("interact", False) else 1.0
                    p.work_ticks += 1
                    p.work_progress += WORK_SPEED * mult
                    p.day_idle_ticks = max(0, p.day_idle_ticks - 3)
                    self._add_reward(p, "work_progress")
                    if p.work_progress >= WORK_SHIFT_MAX:
                        p.work_progress = 0.0
                        p.work_shifts += 1
                        p.last_work_shift_day = cycle_day
                        p.has_alibi = True
                        if not p.has_screwdriver:
                            p.has_screwdriver = True
                            self._add_reward(p, "work_shift_first", popup="+250 ОТМЫЧКА!")
                        elif not p.has_pickaxe:
                            p.has_pickaxe = True
                            self._add_reward(p, "work_shift_second", popup="+400 КИРКА!")
                    break

        # Throw decoy stone
        if act.get("throw_stone", False) and p.stones > 0 and p.stone_cooldown == 0:
            p.stones -= 1
            p.stone_cooldown = STONE_COOLDOWN_STEPS
            p.crime_timer = max(p.crime_timer, 150)
            if self.enable_visual_fx:
                self.floating_texts.append(FloatingText(x=p.x, y=p.y - 18, text="КАМЕНЬ!", color=(130, 225, 255)))
            spd = 6.5
            self.flying_stones.append(
                FlyingStone(
                    owner_id=p.pid,
                    x=p.x + math.cos(p.angle) * 12,
                    y=p.y + math.sin(p.angle) * 12,
                    vx=math.cos(p.angle) * spd,
                    vy=math.sin(p.angle) * spd,
                    steps_left=24,
                )
            )

        # Interact action (Work, Dig, Vent, Door, Power Switch)
        if act.get("interact", False):
            self._handle_interact(p, col, row)

    def _handle_interact(self, p: Prisoner, col: int, row: int):
        # Check adjacent tiles in 3x3 neighborhood for interactive objects
        for nr in range(row - 1, row + 2):
            for nc in range(col - 1, col + 2):
                ch = self.pmap.get_tile(nc, nr)
                tx, ty = tile_center(nc, nr)
                if math.hypot(tx - p.x, ty - p.y) > TILE_SIZE * 1.35:
                    continue

                # Power Switch
                if ch == "P" and self.switch_cooldown == 0:
                    p.crime_timer = max(p.crime_timer, 240)
                    self.blackout_timer = BLACKOUT_DURATION_STEPS
                    self.switch_cooldown = SWITCH_COOLDOWN_STEPS
                    self._emit_noise(tx, ty, NOISE_SWITCH, color=(255, 225, 90))
                    if p.reward_breakdown.get("flip_switch", 0.0) < 50.0:
                        self._add_reward(p, "flip_switch", popup="+25 БЛЭКАУТ!")
                    return

                # Cracked Wall (requires Pickaxe)
                if ch == "X" and p.has_pickaxe and self.pmap.cracked_walls.get((nc, nr), 0.0) > 0.0:
                    p.crime_timer = max(p.crime_timer, 240)
                    hp = self.pmap.cracked_walls[(nc, nr)] - DIG_DAMAGE_PER_ACTION
                    self.pmap.cracked_walls[(nc, nr)] = max(0.0, hp)
                    if p.escape_route_progress_reward < 220.0:
                        self._add_reward(p, "escape_progress_wall", custom_val=min(REWARDS["escape_progress_wall"], 220.0 - p.escape_route_progress_reward))
                        p.escape_route_progress_reward += min(REWARDS["escape_progress_wall"], 220.0 - p.escape_route_progress_reward)
                    self._add_reward(p, "dig_progress")
                    if self.step_count % 14 == 0:
                        self._emit_noise(tx, ty, NOISE_DIG, color=(255, 130, 80))
                    if hp <= 0.0:
                        p.escape_route = "wall"
                        self._bfs_cache.clear()
                        if self.enable_visual_fx:
                            self.floating_texts.append(FloatingText(x=tx, y=ty - 10, text="СТЕНА ПРОБИТА!", color=(120, 255, 150)))
                    return

                # Vent (requires Screwdriver)
                if ch == "V" and p.has_screwdriver and self.pmap.vents.get((nc, nr), 0.0) < 100.0:
                    p.crime_timer = max(p.crime_timer, 240)
                    prog = self.pmap.vents[(nc, nr)] + VENT_OPEN_SPEED
                    self.pmap.vents[(nc, nr)] = min(100.0, prog)
                    if p.escape_route_progress_reward < 180.0:
                        self._add_reward(p, "escape_progress_vent", custom_val=min(REWARDS["escape_progress_vent"], 180.0 - p.escape_route_progress_reward))
                        p.escape_route_progress_reward += min(REWARDS["escape_progress_vent"], 180.0 - p.escape_route_progress_reward)
                    self._add_reward(p, "vent_progress")
                    if prog >= 100.0:
                        p.escape_route = "vent"
                        self._bfs_cache.clear()
                        if self.enable_visual_fx:
                            self.floating_texts.append(FloatingText(x=tx, y=ty - 10, text="ЛЮК ОТКРЫТ!", color=(120, 255, 150)))
                    return

                # Security Door (requires Keycard)
                if ch == "D" and p.has_keycard and not self.pmap.doors.get((nc, nr), False):
                    p.crime_timer = max(p.crime_timer, 240)
                    self.pmap.doors[(nc, nr)] = True
                    self._bfs_cache.clear()
                    self._add_reward(p, "unlock_door", popup="+50 ДВЕРЬ ОТКРЫТА!")
                    return

    def _step_stones(self):
        remaining: List[FlyingStone] = []
        for st in self.flying_stones:
            nx = st.x + st.vx
            ny = st.y + st.vy
            col = int(nx // TILE_SIZE)
            row = int(ny // TILE_SIZE)
            st.steps_left -= 1

            hit_wall = self.pmap.is_solid(col, row)
            if hit_wall or st.steps_left <= 0:
                lx, ly = (st.x, st.y) if hit_wall else (nx, ny)
                lured = self._emit_noise(lx, ly, NOISE_STONE, color=(130, 220, 255))
                if lured and 0 <= st.owner_id < len(self.prisoners):
                    self._add_reward(self.prisoners[st.owner_id], "throw_stone_lure", popup="+18 ОТВЛЁК КОПА!")
            else:
                st.x, st.y = nx, ny
                remaining.append(st)
        self.flying_stones = remaining

    def _step_cameras(self):
        half_fov = math.radians(CAMERA_FOV_DEG * 0.5)
        for cam in self.cameras:
            if cam.alert_timer > 0:
                cam.alert_timer -= 1
            if self.is_blackout:
                continue

            cam.phase += CAMERA_SWEEP_SPEED
            cam.angle = cam.base_angle + math.sin(cam.phase) * cam.sweep_range

            for p in self.prisoners:
                if not p.alive or p.escaped or p.hidden:
                    continue
                # Cameras detect any visible prisoner in their cone; legality is
                # irrelevant to the camera sensor itself. Hiding still blocks sight.
                dx = p.x - cam.x
                dy = p.y - cam.y
                dist = math.hypot(dx, dy)
                if dist <= CAMERA_VIEW_DIST:
                    ang_to_p = math.atan2(dy, dx)
                    if angle_diff(ang_to_p, cam.angle) <= half_fov and self.has_line_of_sight(cam.x, cam.y, p.x, p.y):
                        cam.alert_timer = 45
                        p.camera_spotted_timer = 300
                        self._add_reward(p, "spotted_tick")
                        # Alert nearest guard to prisoner's position
                        if self.guards:
                            ng = min(self.guards, key=lambda g: (g.x - p.x) ** 2 + (g.y - p.y) ** 2)
                            ng.last_alert_pos = (p.x, p.y)
                            ng.last_alert_timer = GUARD_INVESTIGATE_TIME
                            if ng.state != "CHASE":
                                ng.state = "SUSPICIOUS"
                                ng.target_pos = (p.x, p.y)
                                ng.investigate_timer = GUARD_INVESTIGATE_TIME
                                ng.suspicion = max(ng.suspicion, 60.0)

    def _step_guards(self, guard_actions: Optional[List[Dict]] = None):
        half_fov = math.radians(GUARD_FOV_DEG * 0.5)
        if self.is_blackout:
            view_dist = GUARD_VIEW_DIST_BLACKOUT
        elif self.is_night:
            view_dist = GUARD_VIEW_DIST_NIGHT
        else:
            view_dist = GUARD_VIEW_DIST_DAY

        for g in self.guards:
            if g.last_alert_timer > 0:
                g.last_alert_timer -= 1

            spotted_prisoner: Optional[Prisoner] = None
            best_dist = 1e9

            for p in self.prisoners:
                if not p.alive or p.escaped:
                    continue
                illegal, _ = self.get_prisoner_legal_status(p)
                if not illegal:
                    continue
                dx = p.x - g.x
                dy = p.y - g.y
                dist = math.hypot(dx, dy)

                # Hidden prisoners are only spotted if guard is almost bumping into them
                eff_dist = 32.0 if p.hidden else view_dist
                if dist <= eff_dist:
                    ang_to_p = math.atan2(dy, dx)
                    in_cone = angle_diff(ang_to_p, g.angle) <= half_fov or dist < 34.0
                    if in_cone and self.has_line_of_sight(g.x, g.y, p.x, p.y):
                        if dist < best_dist:
                            best_dist = dist
                            spotted_prisoner = p

            if spotted_prisoner is not None:
                g.sees_wanted = True
                g.spotted_rel = ((spotted_prisoner.x - g.x) / MAP_WIDTH, (spotted_prisoner.y - g.y) / MAP_HEIGHT)
                self._add_reward(spotted_prisoner, "spotted_tick")
                self._add_guard_reward(g, "spot_illegal")
                gain = GUARD_SUSPICION_GAIN * (1.8 if best_dist < 90.0 else 1.0)
                g.suspicion = min(100.0, g.suspicion + gain)
                g.target_pos = (spotted_prisoner.x, spotted_prisoner.y)
                g.target_prisoner_id = spotted_prisoner.pid
                g.investigate_timer = GUARD_INVESTIGATE_TIME
                if g.suspicion >= 75.0:
                    g.state = "CHASE"
                elif g.state == "PATROL":
                    g.state = "SUSPICIOUS"
            else:
                g.sees_wanted = False
                g.spotted_rel = (0.0, 0.0)
                g.suspicion = max(0.0, g.suspicion - GUARD_SUSPICION_DECAY)
                if g.state == "CHASE" and g.suspicion < 25.0:
                    g.state = "SUSPICIOUS"

            # AI-Controlled Guard branch
            if guard_actions is not None:
                g_act = guard_actions[g.gid] if g.gid < len(guard_actions) else {}
                self._step_ai_guard(g, g_act, spotted_prisoner, best_dist)
                continue

            # Guard 1 goes to reset power switch if blackout has lasted a bit
            if self.is_blackout and g.gid == 1 and g.state == "PATROL" and self.blackout_timer < BLACKOUT_DURATION_STEPS - 90:
                if self.pmap.switches:
                    sx, sy = tile_center(*self.pmap.switches[0])
                    g.state = "RESET_POWER"
                    g.target_pos = (sx, sy)

            # Determine movement target & speed
            if g.state == "CHASE" and g.target_pos is not None:
                speed = GUARD_SPEED_CHASE
                tx, ty = g.target_pos
                # Check contact (beat cell loiterer or arrest criminal)
                if spotted_prisoner is not None and best_dist <= PRISONER_RADIUS + GUARD_RADIUS + 5.0:
                    if self._resolve_guard_contact(g, spotted_prisoner):
                        g.state = "PATROL"
                        g.suspicion = 0.0
                        g.target_pos = None
                        continue
            elif g.state == "RESET_POWER" and g.target_pos is not None:
                speed = GUARD_SPEED_INVESTIGATE
                tx, ty = g.target_pos
                if math.hypot(tx - g.x, ty - g.y) < 24.0:
                    self.blackout_timer = 0
                    g.state = "PATROL"
                    g.target_pos = None
                    continue
            elif g.state == "SUSPICIOUS" and g.target_pos is not None:
                speed = GUARD_SPEED_INVESTIGATE
                tx, ty = g.target_pos
                if math.hypot(tx - g.x, ty - g.y) < 18.0:
                    g.investigate_timer -= 1
                    g.angle += 0.04  # Look around suspiciously
                    if g.investigate_timer <= 0:
                        g.state = "PATROL"
                        g.target_pos = None
                    continue
                else:
                    g.investigate_timer -= 1
                    if g.investigate_timer <= 0:
                        g.state = "PATROL"
                        g.target_pos = None
            else:
                g.state = "PATROL"
                speed = GUARD_SPEED_PATROL
                wp_c, wp_r = g.route[g.waypoint_idx]
                tx, ty = tile_center(wp_c, wp_r)
                if math.hypot(tx - g.x, ty - g.y) < 14.0:
                    g.waypoint_idx = (g.waypoint_idx + 1) % len(g.route)
                    wp_c, wp_r = g.route[g.waypoint_idx]
                    tx, ty = tile_center(wp_c, wp_r)

            # Use BFS next tile if line of sight to target is blocked by a wall
            if not self.has_line_of_sight(g.x, g.y, tx, ty):
                sc, sr = int(g.x // TILE_SIZE), int(g.y // TILE_SIZE)
                gc, gr = int(tx // TILE_SIZE), int(ty // TILE_SIZE)
                nc, nr = self._next_bfs_step(sc, sr, gc, gr)
                tx, ty = tile_center(nc, nr)

            dx = tx - g.x
            dy = ty - g.y
            dist = math.hypot(dx, dy)
            if dist > 1e-4:
                vx = (dx / dist) * speed
                vy = (dy / dist) * speed
                g.angle = math.atan2(vy, vx)
                g.x, g.y = self._move_circle(g.x, g.y, vx, vy, GUARD_RADIUS, allow_outside=False)

    def _resolve_guard_contact(self, g: Guard, p: Prisoner) -> bool:
        """Handle guard touching an illegal prisoner. Returns True if arrested."""
        is_illegal, reason = self.get_prisoner_legal_status(p)
        # A guard may only act on a prisoner who is actually breaking a rule.
        # Safe prisoners (cell at night, legal work shift) are never touched.
        if not is_illegal:
            return False
        if reason == "CELL LOITER":
            # During Night, being in the cell is safe and guards do not beat
            # the prisoner for remaining there. Daytime loitering still gets hit.
            if self.is_night:
                return False
            if p.hit_cooldown == 0:
                p.hit_cooldown = 150  # 2.5s cooldown: hit once, then watch!
                self._add_reward(p, "guard_beat", popup="-35 УДАР!")
                if g.reward_breakdown.get("beat_slacker", 0.0) < 80.0:
                    self._add_guard_reward(g, "beat_slacker", popup="+40 УДАР!")
                dx = p.x - g.x
                dy = p.y - g.y
                d = math.hypot(dx, dy)
                if d > 1e-4:
                    p.x, p.y = self._move_circle(p.x, p.y, (dx / d) * 18.0, (dy / d) * 18.0, PRISONER_RADIUS)
            return False

        # Diagnostic only: capture the spatial context of an arrest so we can
        # test whether one prisoner is sacrificed while teammates remain away.
        teammates = [q for q in self.prisoners if q.pid != p.pid and q.alive and not q.escaped]
        if teammates:
            nearest_teammate = min(teammates, key=lambda q: math.hypot(q.x - p.x, q.y - p.y))
            teammate_distance = math.hypot(nearest_teammate.x - p.x, nearest_teammate.y - p.y)
            team_cx = sum(q.x for q in teammates) / len(teammates)
            team_cy = sum(q.y for q in teammates) / len(teammates)
            group_distance = math.hypot(team_cx - g.x, team_cy - g.y)
            bait_like = len(teammates) >= 2 and teammate_distance >= TILE_SIZE * 3.0 and group_distance >= TILE_SIZE * 2.0
            self.bait_metrics["arrest_events"].append({
                "step": self.step_count,
                "prisoner_id": p.pid,
                "guard_id": g.gid,
                "teammates_alive": len(teammates),
                "nearest_teammate_distance": round(teammate_distance, 2),
                "guard_to_team_centroid_distance": round(group_distance, 2),
                "bait_like": bait_like,
                "escaped_before": sum(1 for q in self.prisoners if q.escaped),
                "escapes_after": 0,
                "resolved": False,
            })
            if bait_like:
                self.bait_metrics["bait_like_arrests"] += 1

        p.alive = False
        self._add_reward(p, "caught", popup="-1000 АРЕСТ!")
        if p.camera_spotted_timer > 0:
            self._add_guard_reward(g, "catch_prisoner")
            self._add_guard_reward(g, "catch_camera_bonus", popup="+1400 ПО КАМЕРЕ!")
        else:
            self._add_guard_reward(g, "catch_prisoner", popup="+1000 ПОЙМАЛ!")
        return True

    def _step_ai_guard(self, g: Guard, act: Dict, spotted_prisoner: Optional[Prisoner], best_dist: float):
        """Drive a guard using Neural Net actions (dx, dy, sprint)."""
        self._add_guard_reward(g, "step_penalty")

        # Contact check: beat cell loiterers or arrest wanted prisoners
        if spotted_prisoner is not None and best_dist <= PRISONER_RADIUS + GUARD_RADIUS + 5.0:
            if self._resolve_guard_contact(g, spotted_prisoner):
                g.state = "PATROL"
                g.suspicion = 0.0
                return

        dx = float(act.get("dx", 0.0))
        dy = float(act.get("dy", 0.0))
        mag = math.hypot(dx, dy)
        if mag > 0.12:
            dx /= mag
            dy /= mag
            mag = 1.0
        else:
            dx, dy, mag = 0.0, 0.0, 0.0

        sprint = bool(act.get("sprint", False)) and mag > 0.1
        speed = GUARD_SPEED_CHASE if (sprint and g.sees_wanted) else (GUARD_SPEED_INVESTIGATE if sprint else GUARD_SPEED_PATROL)

        prev_x, prev_y = g.x, g.y
        if mag > 0.0:
            vx = dx * speed
            vy = dy * speed
            g.angle = math.atan2(vy, vx)
            g.x, g.y = self._move_circle(g.x, g.y, vx, vy, GUARD_RADIUS, allow_outside=False)

        if math.hypot(g.x - prev_x, g.y - prev_y) < 0.8:
            self._add_guard_reward(g, "stuck_penalty")

        # Exploration reward for patrolling new tiles
        col = int(g.x // TILE_SIZE)
        row = int(g.y // TILE_SIZE)
        if (col, row) not in g.visited_tiles:
            g.visited_tiles.add((col, row))
            self._add_guard_reward(g, "explore_tile")
        elif (self.pmap.get_tile(col, row) == "R" or 7 <= col <= 17) and g.reward_breakdown.get("patrol_security", 0.0) < 10.0:
            self._add_guard_reward(g, "patrol_security")

        # Reward moving closer to recent sound/camera alert
        if g.last_alert_pos is not None and g.last_alert_timer > 0:
            ax, ay = g.last_alert_pos
            old_d = math.hypot(ax - prev_x, ay - prev_y)
            new_d = math.hypot(ax - g.x, ay - g.y)
            if new_d < old_d - 0.5:
                self._add_guard_reward(g, "hear_investigate")

        # Turn lights back on if touching power switch during blackout
        if self.is_blackout and self.pmap.switches:
            sx, sy = tile_center(*self.pmap.switches[0])
            if math.hypot(sx - g.x, sy - g.y) < TILE_SIZE * 1.15:
                self.blackout_timer = 0
                self._add_guard_reward(g, "reset_power", popup="+200 СВЕТ ВКЛ!")

        # Update visual state badge
        if g.sees_wanted:
            g.state = "CHASE"
        elif g.last_alert_timer > 0:
            g.state = "SUSPICIOUS"
        else:
            g.state = "PATROL"

    def _step_fx(self):
        new_ripples = []
        for r in self.ripples:
            r.current_radius += (r.max_radius - r.current_radius) * 0.16 + 2.2
            r.alpha = max(0.0, 255.0 * (1.0 - r.current_radius / max(1.0, r.max_radius)))
            if r.current_radius < r.max_radius - 1.0:
                new_ripples.append(r)
        self.ripples = new_ripples

        new_texts = []
        for ft in self.floating_texts:
            ft.y -= 0.55
            ft.ttl -= 1
            if ft.ttl > 0:
                new_texts.append(ft)
        self.floating_texts = new_texts
