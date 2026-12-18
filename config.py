"""Configuration and reward settings for Prison Break AI v2 (Tactical Stealth & Work)."""

# Display (1280x720 HD 16:9 — ready for recording)
TILE_SIZE = 36
GRID_COLS = 28
GRID_ROWS = 20
MAP_WIDTH = GRID_COLS * TILE_SIZE      # 1008 px
MAP_HEIGHT = GRID_ROWS * TILE_SIZE     # 720 px
HUD_WIDTH = 272
SCREEN_WIDTH = MAP_WIDTH + HUD_WIDTH   # 1280 px
SCREEN_HEIGHT = MAP_HEIGHT             # 720 px
FPS = 60

# Simulation timing
DAY_LENGTH_STEPS = 900                 # 15 sec Day, 15 sec Night
EPISODE_MAX_STEPS = DAY_LENGTH_STEPS * 4   # 2 full Day/Night cycles: Day 1, Night 1, Day 2, Night 2
BLACKOUT_DURATION_STEPS = 480          # 8 seconds when power switch is flipped

# Prisoner physics & movement
PRISONER_RADIUS = 11.0
PRISONER_SPEED_SNEAK = 1.65
PRISONER_SPEED_WALK = 2.65
PRISONER_SPEED_SPRINT = 4.1
PRISONER_MAX_STAMINA = 100.0
STAMINA_DRAIN_SPRINT = 0.85
STAMINA_REGEN = 0.5

# Noise radii (in pixels)
NOISE_SNEAK = 0.0
NOISE_WALK = 48.0
NOISE_SPRINT = 155.0
NOISE_DIG = 220.0
NOISE_STONE = 260.0
NOISE_SWITCH = 150.0
NOISE_LASER = 340.0

# Guard settings
GUARD_RADIUS = 13.0
GUARD_SPEED_PATROL = 1.7
GUARD_SPEED_INVESTIGATE = 2.35
GUARD_SPEED_CHASE = 3.15
GUARD_FOV_DEG = 75.0
GUARD_VIEW_DIST_DAY = 250.0
GUARD_VIEW_DIST_NIGHT = 220.0
GUARD_VIEW_DIST_BLACKOUT = 95.0
GUARD_SUSPICION_GAIN = 3.2
GUARD_SUSPICION_DECAY = 0.6
GUARD_INVESTIGATE_TIME = 240

# Security camera settings
CAMERA_VIEW_DIST = 210.0
CAMERA_FOV_DEG = 52.0
CAMERA_SWEEP_SPEED = 0.015

# Interaction & crafting mechanics
WORK_SHIFT_MAX = 100.0
WORK_SPEED = 1.25                      # ~80 ticks (~1.3s) per Work Shift -> grants Alibi + crafts tool!
TRUANT_GRACE_TICKS = 220               # ~3.6s during Day before skipping work triggers TRUANT!
CELL_GRACE_TICKS = 85                  # ~1.4s to leave the starting cell
CRACKED_WALL_MAX_HP = 100.0
DIG_DAMAGE_PER_ACTION = 1.8
VENT_OPEN_PROGRESS_MAX = 100.0
VENT_OPEN_SPEED = 2.0
STONE_COOLDOWN_STEPS = 120
SWITCH_COOLDOWN_STEPS = 180
LASER_COOLDOWN_STEPS = 60

# AI Vision (Raycasts)
NUM_RAYS = 12
RAY_MAX_DIST = 240.0

# ==============================================================================
# REWARD SYSTEM (Tactical balance: Work -> Craft/Alibi -> Stealth -> Escape)
# ==============================================================================
REWARDS = {
    # Positive milestones
    "explore_tile": 0.65,              # Discovering new areas of the prison
    "workshop_tile": 5.0,              # First discovery of a new workshop tile
    "workshop_approach": 2.0,           # Progress toward the workshop (capped at +100 per episode)
    "escape_approach": 2.0,             # Progress toward a usable exit after crafting (capped per episode)
    "reach_workshop": 50.0,             # First entry into the workshop
    "workbench_contact": 75.0,          # First contact with the workbench
    "work_progress": 0.35,             # Work is preparation, not the final objective
    "work_shift_done": 180.0,           # Compatibility/default reward for a completed shift
    "work_shift_first": 180.0,          # First shift: crafts screwdriver
    "work_shift_second": 620.0,         # Second shift: crafts pickaxe; escape remains more valuable
    "escape_path_vent": 420.0,          # One-time reward for committing to the ventilation route
    "escape_path_wall": 620.0,          # One-time reward for committing to the cracked-wall route
    "escape_commit_vent": 180.0,        # Explicitly starting the vent route
    "escape_commit_wall": 260.0,        # Explicitly starting the wall route
    "escape_progress_vent": 3.0,        # Bounded progress reward per real vent interaction
    "escape_progress_wall": 3.5,        # Bounded progress reward per real digging interaction
    "pickup_tool": 12.0,                # Tool pickup is useful but not a terminal objective
    "flip_switch": 25.0,               # Turning off lights, cameras & laser gates!
    "throw_stone_lure": 25.0,           # Stone distracted a guard!
    "dig_progress": 1.0,                # Compatibility reward; route progress gets extra bounded shaping
    "vent_progress": 1.0,               # Compatibility reward; route progress gets extra bounded shaping
    "unlock_door": 50.0,                # Legacy Security Door interaction
    "hide_from_beam": 0.25,             # Staying hidden in locker/shadow near a guard (capped at +15)
    "escape": 1000.0,                   # Legacy/fallback escape reward
    "escape_vent": 1500.0,              # Harder Workshop route: open ventilation and escape
    "escape_wall": 1500.0,              # Hardest Workshop route: break the wall and escape
    "escape_route_decay": 0.10,         # Each prior same-route escape reduces the next bonus by 10%
    "escape_route_min_multiplier": 0.50, # Keep repeated route escapes rewarding
    "escape_proximity_vent": 260.0,     # Reaching the usable vent area
    "escape_proximity_wall": 360.0,     # Reaching the usable cracked-wall area
    "all_escaped_bonus": 10000.0,       # Group bonus: every prisoner escaped (swarm mode only)
    "route_diversity_bonus": 240.0,     # Each teammate gets this once if both escape routes are actually used
    "escape_delay_after_tool": -0.08,   # Mild bounded pressure after the route is available
    "escape_delay_cap": -180.0,         # Never overwhelm the genuine escape reward

    # Penalties
    "step_penalty": -0.015,            # Time pressure
    "stuck_penalty": -0.02,            # Pushing into walls / standing still
    "cell_camp_penalty": -0.25,        # Staying inside cell too long during Day
    "night_cell_reward": 5.0,          # Strong one-time-safe-cell reward during Night
    "night_cell_approach": 12.0,       # Very strong progress reward toward the nearest cell during Night
    "night_cell_approach_cap": 1000.0, # Bound the Night return-home shaping
    "night_outside_penalty": -0.20,    # Curfew cost outside a cell, including Workshop
    "swarm_separation_reward": 0.08,    # Reward for staying outside another prisoner's body
    "swarm_separation_cap": 80.0,       # Bound the spacing reward per prisoner/episode
    "truant_penalty": -0.10,           # Skipping work during Day without an Alibi
    "guard_beat": -35.0,               # Guard hits loiterer / truant
    "guard_proximity_penalty_max": -2.0, # Maximum per-tick penalty at point-blank range
    "guard_proximity_radius": 220.0,   # Distance within which guard proximity matters
    "laser_hit": -12.0,                # Tripped active laser gate!
    "spotted_tick": -1.0,              # Spotted by Guard or Camera while wanted
    "caught": -1000.0,                 # Arrested!
}

# AI Guard Rewards
GUARD_REWARDS = {
    "explore_tile": 0.9,               # Lowered patrol reward so hunting & alerts matter more
    "patrol_security": 0.05,           # Small bonus for guarding East Security (capped at +10)
    "spot_illegal": 1.0,               # Tracking a wanted prisoner in flashlight cone
    "hear_investigate": 1.5,           # Strong reward for running toward camera/noise alerts!
    "reset_power": 200.0,              # High reward for turning lights & lasers back on!
    "beat_slacker": 40.0,              # Bonking cell loiterers (capped at 2 hits)
    "catch_prisoner": 1000.0,          # Arresting a wanted prisoner!
    "catch_camera_bonus": 400.0,       # Extra bonus for arresting a camera-spotted prisoner!
    "catch_all_bonus": 10000.0,        # Huge bonus when all prisoners are caught (0 escaped)!
    "step_penalty": -0.01,
    "stuck_penalty": -0.08,            # Anti-corner-camping penalty
    "prisoner_escaped": -1000.0,       # Failed to stop escape!
    "all_prisoners_escaped": -10000.0, # Group penalty: everyone escaped (swarm mode only)
}

COLORS = {
    "bg": (16, 19, 26),
    "hud_bg": (22, 26, 35),
    "hud_border": (45, 52, 68),
    "floor": (38, 43, 54),
    "floor_alt": (34, 39, 49),
    "cell_floor": (44, 48, 62),
    "workshop_floor": (54, 48, 40),
    "restricted_floor": (58, 34, 38),
    "restricted_stripe": (88, 42, 46),
    "outside_floor": (28, 62, 42),
    "wall": (74, 82, 98),
    "wall_top": (96, 106, 126),
    "cracked_wall": (145, 92, 64),
    "door_locked": (190, 62, 62),
    "door_open": (66, 165, 96),
    "vent": (110, 145, 165),
    "locker": (58, 72, 94),
    "shadow_zone": (20, 22, 30),
    "workbench": (180, 130, 62),
    "bed": (72, 110, 155),
    "switch_on": (245, 200, 66),
    "switch_off": (100, 110, 130),
    "laser_active": (255, 55, 75),
    "prisoner": (255, 145, 56),
    "prisoner_hidden": (120, 95, 75),
    "guard": (72, 140, 255),
    "guard_alert": (255, 75, 75),
    "guard_suspicious": (255, 205, 60),
    "text": (235, 240, 248),
    "text_dim": (150, 160, 180),
}
