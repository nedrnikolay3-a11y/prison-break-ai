"""Prison map layout v2: Work Wing, Restricted Security Wing, Laser Gates, and 3 Escapes."""

from dataclasses import dataclass
from typing import List, Tuple, Dict

# Legend:
# '#' = Solid Wall
# '.' = Normal Floor
# 'C' = Cell Floor
# 'B' = Bed (in cell)
# 'W' = Workshop Floor
# 'M' = Workbench / Machine (work during Day -> Alibi + crafts Lockpick & Pickaxe!)
# 'S' = Shadow / Dark Corner
# 'L' = Locker (hide inside)
# 'R' = Restricted Security Zone (stepping in makes you WANTED!)
# 'Z' = Laser Gate (passable, triggers alarm + shock unless Power Switch is OFF!)
# 'X' = Cracked Wall (break with Pickaxe -> Escape!)
# 'D' = Security Door (unlock with Keycard -> Escape!)
# 'V' = Ventilation Grate (open with Lockpick -> Escape!)
# 'P' = Power Switch (disables cameras + lasers + dims guard vision!)
# 'O' = Outside Freedom Zone (escape target!)
# '1' = Prisoner spawn (treated as cell floor)

RAW_MAP = [
    "############################",
    "#BBBB#......#SSSS#RRRR#OOOO#",
    "#1CCC#..LL....P..ZRRRRXOOOO#",
    "#CCCC.......#....#RRRR#OOOO#",
    "#CCCC#......###.##RRRR#OOOO#",
    "#BBBB#..L........RRRRR#OOOO#",
    "######..####..#####Z..#OOOO#",
    "#.................RRRR#OOOO#",
    "#..S........##....SRRR#OOOO#",
    "#...........##...L.RRRVOOOO#",
    "#..####...........RRRR#OOOO#",
    "#..#WW#...........RRRR#OOOO#",
    "#..#WM#....S......RRRR#OOOO#",
    "#..#WW............RRRR#OOOO#",
    "#..#WM#...........##.ZDOOOO#",
    "#..#WW#...........##..#OOOO#",
    "#..####....####...RRRR#OOOO#",
    "#..........#SS#..LRRRR#OOOO#",
    "#....S........#...RRRR#OOOO#",
    "############################",
]

assert len(RAW_MAP) == 20, f"Expected 20 rows, got {len(RAW_MAP)}"
for idx, r in enumerate(RAW_MAP):
    assert len(r) == 28, f"Row {idx} expected 28 cols, got {len(r)}"


@dataclass
class CameraSpec:
    col: int
    row: int
    base_angle: float
    sweep_range: float


CAMERA_SPECS: List[CameraSpec] = [
    CameraSpec(col=14, row=8, base_angle=0.55, sweep_range=0.80),
    CameraSpec(col=21, row=5, base_angle=2.35, sweep_range=0.70),
    CameraSpec(col=20, row=16, base_angle=-2.20, sweep_range=0.75),
]

# Patrol routes & randomizable spawn candidates for Guards
PATROL_ROUTES: List[List[Tuple[int, int]]] = [
    [(7, 7), (16, 7), (16, 13), (8, 13), (8, 17), (2, 17), (2, 7)],
    [(19, 12), (19, 3), (21, 8), (21, 17), (16, 17), (15, 13), (10, 13)],
]

# Only Decoy Stones spawn on the floor.
# Lockpick & Pickaxe are crafted by working in the Workshop (M)!
# The keycard is intentionally removed: escape must be earned through the Workshop routes.
ITEM_SPAWNS: List[Tuple[int, int, str]] = [
    (10, 5, "stone"),        # Storage exit
    (2, 18, "stone"),        # Lower yard corner
    (12, 17, "stone"),       # Lower shadow alcove
]


class PrisonMap:
    def __init__(self):
        self.rows = len(RAW_MAP)
        self.cols = len(RAW_MAP[0])
        self.grid: List[List[str]] = [list(row) for row in RAW_MAP]

        self.cracked_walls: Dict[Tuple[int, int], float] = {}
        self.doors: Dict[Tuple[int, int], bool] = {}
        self.vents: Dict[Tuple[int, int], float] = {}

        self.prisoner_spawns: List[Tuple[int, int]] = []
        self.switches: List[Tuple[int, int]] = []
        self.workbenches: List[Tuple[int, int]] = []
        self.outside_tiles: List[Tuple[int, int]] = []
        self.lasers: List[Tuple[int, int]] = []

        self.reset_dynamic()

        for col, row, _ in ITEM_SPAWNS:
            assert not self.is_solid(col, row), f"Item spawn {(col, row)} inside solid tile!"
        for cam in CAMERA_SPECS:
            assert not self.is_solid(cam.col, cam.row), f"Camera {(cam.col, cam.row)} inside solid tile!"
        for route in PATROL_ROUTES:
            for col, row in route:
                assert not self.is_solid(col, row), f"Patrol waypoint {(col, row)} inside solid tile!"

    def reset_dynamic(self):
        from config import CRACKED_WALL_MAX_HP

        self.grid = [list(row) for row in RAW_MAP]
        self.cracked_walls.clear()
        self.doors.clear()
        self.vents.clear()
        self.prisoner_spawns.clear()
        self.switches.clear()
        self.workbenches.clear()
        self.outside_tiles.clear()
        self.lasers.clear()

        for r in range(self.rows):
            for c in range(self.cols):
                ch = self.grid[r][c]
                if ch == "1":
                    self.prisoner_spawns.append((c, r))
                    self.grid[r][c] = "C"
                elif ch == "C":
                    self.prisoner_spawns.append((c, r))
                elif ch == "X":
                    self.cracked_walls[(c, r)] = CRACKED_WALL_MAX_HP
                elif ch == "D":
                    self.doors[(c, r)] = False
                elif ch == "V":
                    self.vents[(c, r)] = 0.0
                elif ch == "P":
                    self.switches.append((c, r))
                elif ch == "M":
                    self.workbenches.append((c, r))
                elif ch == "O":
                    self.outside_tiles.append((c, r))
                elif ch == "Z":
                    self.lasers.append((c, r))

    def get_tile(self, col: int, row: int) -> str:
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return self.grid[row][col]
        return "#"

    def is_solid(self, col: int, row: int) -> bool:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            return True
        ch = self.grid[row][col]
        if ch == "#":
            return True
        if ch == "X":
            return self.cracked_walls.get((col, row), 0.0) > 0.0
        if ch == "D":
            return not self.doors.get((col, row), False)
        if ch == "V":
            return self.vents.get((col, row), 0.0) < 100.0
        return False

    def is_opaque(self, col: int, row: int) -> bool:
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            return True
        ch = self.grid[row][col]
        if ch == "#":
            return True
        if ch == "X":
            return self.cracked_walls.get((col, row), 0.0) > 0.0
        if ch == "D":
            return not self.doors.get((col, row), False)
        return False

    def is_hiding_tile(self, col: int, row: int) -> bool:
        return self.get_tile(col, row) in ("S", "L")
