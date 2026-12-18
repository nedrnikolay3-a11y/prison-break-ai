"""Co-Evolution Trainer: AI Prisoners vs AI Guards with live preview & checkpoints."""

import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple
import numpy as np
import pygame

from brain import (
    GUARD_ACT_SIZE,
    GUARD_HIDDEN_SIZE,
    GUARD_OBS_SIZE,
    PRISONER_ACT_SIZE,
    PRISONER_HIDDEN_SIZE,
    PRISONER_OBS_SIZE,
    NeuralNet,
    decode_guard_action,
    decode_prisoner_action,
    evolve_population,
    make_guard_net,
    make_prisoner_net,
)
from config import DAY_LENGTH_STEPS, FPS, REWARDS
from env import PrisonEnv
from renderer import PrisonRenderer

CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"
POP_SIZE = 32
GROUP_SIZE = 10
EVAL_STEPS = DAY_LENGTH_STEPS * 4  # Day 1, Night 1, Day 2, Night 2
GROUP_ESCAPE_BONUS = 60.0  # Per extra escape in the same team; capped below.
GROUP_ESCAPE_BONUS_CAP = 540.0
ROUTE_DIVERSITY_BONUS = REWARDS["route_diversity_bonus"]


def _eval_match(args: Tuple[List[np.ndarray], np.ndarray, np.ndarray, int, bool]) -> Dict:
    """Evaluate one 10-prisoner team against two guards."""
    p_vecs, g0_vec, g1_vec, eval_steps, security_enabled = args
    p_nets = [NeuralNet.unpack(v, PRISONER_OBS_SIZE, PRISONER_HIDDEN_SIZE, PRISONER_ACT_SIZE) for v in p_vecs]
    g0_net = NeuralNet.unpack(g0_vec, GUARD_OBS_SIZE, GUARD_HIDDEN_SIZE, GUARD_ACT_SIZE)
    g1_net = NeuralNet.unpack(g1_vec, GUARD_OBS_SIZE, GUARD_HIDDEN_SIZE, GUARD_ACT_SIZE)

    # Shared items make cooperation meaningful: one prisoner can work while
    # another carries the route, distracts guards, or reaches the exit.
    env = PrisonEnv(
        num_prisoners=len(p_nets),
        enable_visual_fx=False,
        shared_items=True,
        security_enabled=security_enabled,
    )
    obs = env.reset()

    for _ in range(eval_steps):
        p_acts = [decode_prisoner_action(net.forward(obs[i])) for i, net in enumerate(p_nets)]
        if security_enabled:
            guard_actions = [
                decode_guard_action(g0_net.forward(env.get_guard_observation(0))),
                decode_guard_action(g1_net.forward(env.get_guard_observation(1))),
            ]
        else:
            guard_actions = None
        obs, _, done, _ = env.step(p_acts, guard_actions=guard_actions)
        if done:
            break

    prisoners = []
    for p in env.prisoners:
        prisoners.append({
            "p_score": float(p.total_reward),
            "escaped": bool(p.escaped),
            "escape_route": p.escape_route,
            "caught": bool(not p.alive),
            "survival_steps": int(env.step_count),
            "reached_workshop": bool(p.reached_workshop),
            "contacted_workbench": bool(p.contacted_workbench),
            "first_shift": bool(p.work_shifts >= 1),
            "second_shift": bool(p.work_shifts >= 2),
            "got_screwdriver": bool(p.has_screwdriver),
            "got_pickaxe": bool(p.has_pickaxe),
            "max_work_progress": float(p.work_progress),
            "picked_tool": bool(p.has_pickaxe or p.has_keycard or p.has_screwdriver),
            "flipped_switch": "flip_switch" in p.reward_breakdown,
            "broke_wall": any(hp <= 0.0 for hp in env.pmap.cracked_walls.values()),
            "opened_vent": any(prog >= 100.0 for prog in env.pmap.vents.values()),
            "unlocked_door": any(env.pmap.doors.values()),
        })
    used_escape_routes = {p["escape_route"] for p in prisoners if p["escaped"] and p["escape_route"] in ("vent", "wall")}
    return {
        "p_scores": [p["p_score"] for p in prisoners],
        "prisoners": prisoners,
        "team_escaped": sum(1 for p in prisoners if p["escaped"]),
        "used_escape_routes": sorted(used_escape_routes),
        "route_diversity": "vent" in used_escape_routes and "wall" in used_escape_routes,
        "bait_like_arrests": int(env.bait_metrics["bait_like_arrests"]),
        "escapes_after_bait": int(env.bait_metrics["escapes_after_bait"]),
        "bait_escape_delays": list(env.bait_metrics["bait_escape_delays"]),
        "g0_score": float(env.guards[0].total_reward) if len(env.guards) > 0 else 0.0,
        "g1_score": float(env.guards[1].total_reward) if len(env.guards) > 1 else 0.0,
    }



def save_generation(
    gen: int,
    p_pop: List[NeuralNet],
    g_pop: List[NeuralNet],
    p_scores: List[float],
    g_scores: List[float],
    best_match_pair: Tuple[int, int, int],
    stats_entry: Dict,
):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    p_order = np.argsort(p_scores)[::-1]
    g_order = np.argsort(g_scores)[::-1]

    p_top = np.stack([p_pop[i].pack() for i in p_order[:12]])
    g_top = np.stack([g_pop[i].pack() for i in g_order[:6]])
    match_p_idx, match_g0_idx, match_g1_idx = best_match_pair

    np.savez_compressed(
        CHECKPOINT_DIR / f"gen_{gen:04d}.npz",
        p_top=p_top,
        g_top=g_top,
        match_p=p_pop[match_p_idx].pack(),
        match_g0=g_pop[match_g0_idx].pack(),
        match_g1=g_pop[match_g1_idx].pack(),
        p_all=np.stack([n.pack() for n in p_pop]),
        g_all=np.stack([n.pack() for n in g_pop]),
        meta=json.dumps(stats_entry),
    )


def run_live_replay(
    renderer: PrisonRenderer,
    p_nets: List[NeuralNet],
    g_nets: Tuple[NeuralNet, NeuralNet],
    gen: int,
    training_stats: Dict,
    swarm_mode: bool,
    turbo_mode: bool,
) -> Tuple[bool, bool, bool]:
    """Replay the generation's champion (or swarm) in the Pygame window.

    Returns (keep_running, swarm_mode, turbo_mode).
    """
    active_p_nets = p_nets[:10] if swarm_mode else p_nets[:1]
    env = PrisonEnv(num_prisoners=len(active_p_nets), enable_visual_fx=True, shared_items=False)
    renderer.env = env
    obs = env.reset()

    controls = [
        "УПРАВЛЕНИЕ ОБУЧЕНИЕМ:",
        " Space : След. поколение",
        " F : Турбо-режим (вкл/выкл)",
        " S : 1 Чемпион / 10 Рой",
        " B : Показать мозг ИИ",
        " R : Лучи зрения зека",
        " G : Лучи зрения копов",
        " P : Пауза повтора",
        " Esc : Сохранить и выйти",
    ]

    paused = False
    skip_replay = False
    steps_to_show = min(EVAL_STEPS, 900) if not swarm_mode else min(EVAL_STEPS, 750)

    for step_i in range(steps_to_show):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False, swarm_mode, turbo_mode
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False, swarm_mode, turbo_mode
                elif event.key == pygame.K_SPACE:
                    skip_replay = True
                elif event.key == pygame.K_f:
                    turbo_mode = not turbo_mode
                    if turbo_mode:
                        skip_replay = True
                elif event.key == pygame.K_s:
                    swarm_mode = not swarm_mode
                    skip_replay = True
                elif event.key == pygame.K_b:
                    renderer.show_brain = not renderer.show_brain
                elif event.key == pygame.K_r:
                    renderer.show_rays = not renderer.show_rays
                elif event.key == pygame.K_g:
                    renderer.show_guard_rays = not renderer.show_guard_rays
                elif event.key == pygame.K_p:
                    paused = not paused

        if skip_replay:
            break

        while paused:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False, swarm_mode, turbo_mode
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_p:
                        paused = False
                    elif event.key == pygame.K_ESCAPE:
                        return False, swarm_mode, turbo_mode
            renderer.render(
                active_pid=0,
                fps_cap=30,
                extra_banner=f"ПОК #{gen} [ПАУЗА]",
                training_stats=training_stats,
                controls_lines=controls,
            )

        p_acts = []
        brain_viz = None
        for idx, pnet in enumerate(active_p_nets):
            if idx == 0:
                out, brain_viz = pnet.forward(obs[idx], return_viz=True)
            else:
                out = pnet.forward(obs[idx])
            p_acts.append(decode_prisoner_action(out))

        g0_act = decode_guard_action(g_nets[0].forward(env.get_guard_observation(0)))
        g1_act = decode_guard_action(g_nets[1].forward(env.get_guard_observation(1)))

        obs, _, done, _ = env.step(p_acts, guard_actions=[g0_act, g1_act])

        # Focus rays/HUD on best alive prisoner in swarm mode
        alive_pids = [p.pid for p in env.prisoners if p.alive and not p.escaped]
        active_pid = alive_pids[0] if alive_pids else 0
        tag = f"ПОК #{gen} | {'РОЙ x10' if swarm_mode else 'ЧЕМПИОН 1v2'}"
        renderer.render(
            active_pid=active_pid,
            fps_cap=FPS,
            extra_banner=tag,
            brain_viz=brain_viz,
            training_stats=training_stats,
            controls_lines=controls,
        )
        if done:
            pygame.time.wait(450)
            break

    return True, swarm_mode, turbo_mode


def main():
    parser = argparse.ArgumentParser(description="Co-Evolution Trainer: AI Prisoners vs AI Guards")
    parser.add_argument("--gens", type=int, default=200, help="Total generations to train")
    parser.add_argument("--fresh", action="store_true", help="Start fresh even if checkpoints exist")
    parser.add_argument("--turbo", action="store_true", help="Skip live replays for fastest training")
    parser.add_argument("--headless", action="store_true", help="Run without opening Pygame window")
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    history_path = CHECKPOINT_DIR / "history.json"
    highlights_path = CHECKPOINT_DIR / "highlights.txt"

    start_gen = 1
    history: List[Dict] = []
    seen_milestones = set()
    best_p_record = -1e9
    best_g_record = -1e9

    if not args.fresh and history_path.exists():
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        if history:
            last_gen = history[-1]["gen"]
            last_npz = CHECKPOINT_DIR / f"gen_{last_gen:04d}.npz"
            if last_npz.exists():
                data = np.load(last_npz, allow_pickle=False)
                p_pop = [NeuralNet.unpack(v, PRISONER_OBS_SIZE, PRISONER_HIDDEN_SIZE, PRISONER_ACT_SIZE) for v in data["p_all"]]
                g_pop = [NeuralNet.unpack(v, GUARD_OBS_SIZE, GUARD_HIDDEN_SIZE, GUARD_ACT_SIZE) for v in data["g_all"]]
                start_gen = last_gen + 1
                best_p_record = max(h["p_best"] for h in history)
                best_g_record = max(h["g_best"] for h in history)
                for h in history:
                    seen_milestones.update(h.get("milestones", []))
                print(f"[RESUME] Loaded Gen {last_gen}. Continuing from Gen {start_gen}...")
            else:
                p_pop = [make_prisoner_net(rng) for _ in range(POP_SIZE)]
                g_pop = [make_guard_net(rng) for _ in range(POP_SIZE)]
    else:
        p_pop = [make_prisoner_net(rng) for _ in range(POP_SIZE)]
        g_pop = [make_guard_net(rng) for _ in range(POP_SIZE)]
        if args.fresh:
            for old_f in CHECKPOINT_DIR.glob("gen_*.npz"):
                old_f.unlink()
            if highlights_path.exists():
                highlights_path.unlink()
            if history_path.exists():
                history_path.unlink()

    renderer = None
    if not args.headless:
        dummy_env = PrisonEnv(num_prisoners=1, enable_visual_fx=True)
        renderer = PrisonRenderer(dummy_env)
        renderer.show_guard_rays = True

    swarm_mode = False
    turbo_mode = args.turbo
    workers = min(8, max(2, (os.cpu_count() or 4) - 1))
    print(f"Training {POP_SIZE} Prisoners vs {POP_SIZE} Guards on {workers} CPU workers...")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for gen in range(start_gen, start_gen + args.gens):
            # Team evaluation: every prisoner participates in several diverse
            # 10-person groups, so fitness cannot be explained by one teammate.
            p_vecs = [n.pack() for n in p_pop]
            g_vecs = [n.pack() for n in g_pop]
            security_enabled = True
            team_count = max(4, POP_SIZE // GROUP_SIZE)
            team_indices = []
            tasks = []
            for team_no in range(team_count):
                perm = rng.permutation(POP_SIZE)
                members = [int(x) for x in perm[:GROUP_SIZE]]
                g0_idx = int(rng.integers(0, POP_SIZE))
                g1_idx = int(rng.integers(0, POP_SIZE - 1))
                if g1_idx >= g0_idx:
                    g1_idx += 1
                tasks.append(([p_vecs[i] for i in members], g_vecs[g0_idx], g_vecs[g1_idx], EVAL_STEPS, security_enabled))
                team_indices.append((members, g0_idx, g1_idx))

            results = list(pool.map(_eval_match, tasks))

            p_score_lists: List[List[float]] = [[] for _ in range(POP_SIZE)]
            g_score_lists: List[List[float]] = [[] for _ in range(POP_SIZE)]
            escapes = 0
            arrests = 0
            milestone_counts = {
                "reached_workshop": 0,
                "contacted_workbench": 0,
                "first_shift": 0,
                "second_shift": 0,
                "got_screwdriver": 0,
                "got_pickaxe": 0,
                "opened_vent": 0,
                "broke_wall": 0,
                "escaped": 0,
                "caught": 0,
            }
            route_counts = {"vent": 0, "wall": 0, "door": 0, "unknown": 0}
            # Route bonuses decay across distinct escapes in this generation,
            # independently for ventilation and cracked wall.
            route_bonus_counts = {"vent": 0, "wall": 0}
            survival_steps = []
            milestones_now: List[str] = []

            best_team_idx = 0
            best_team_score = -1e9

            for idx, res in enumerate(results):
                members, g0i, g1i = team_indices[idx]
                g_score_lists[g0i].append(res["g0_score"])
                g_score_lists[g1i].append(res["g1_score"])
                team_escaped = int(res["team_escaped"])
                team_bonus = min(GROUP_ESCAPE_BONUS_CAP, max(0, team_escaped - 1) * GROUP_ESCAPE_BONUS)
                route_bonus = ROUTE_DIVERSITY_BONUS if res.get("route_diversity", False) else 0.0
                bait_like_arrests = int(res.get("bait_like_arrests", 0))
                escapes_after_bait = int(res.get("escapes_after_bait", 0))
                team_scores = []

                for local_idx, pi in enumerate(members):
                    pdata = res["prisoners"][local_idx]
                    score = float(pdata["p_score"]) + team_bonus + route_bonus
                    p_score_lists[pi].append(score)
                    team_scores.append(score)
                    for key in milestone_counts:
                        if pdata.get(key, False):
                            milestone_counts[key] += 1
                    route = pdata.get("escape_route") if pdata.get("escaped") else None
                    if route in route_counts:
                        route_counts[route] += 1
                    elif pdata.get("escaped"):
                        route_counts["unknown"] += 1
                    survival_steps.append(pdata.get("survival_steps", 0))

                    if pdata["escaped"]:
                        escapes += 1
                        if route in route_bonus_counts:
                            prior = route_bonus_counts[route]
                            multiplier = max(
                                REWARDS["escape_route_min_multiplier"],
                                1.0 - prior * REWARDS["escape_route_decay"],
                            )
                            base_key = "escape_vent" if route == "vent" else "escape_wall"
                            score += REWARDS[base_key] * (multiplier - 1.0)
                            p_score_lists[pi][-1] = score
                            route_bonus_counts[route] += 1
                        if "FIRST_ESCAPE" not in seen_milestones:
                            seen_milestones.add("FIRST_ESCAPE")
                            milestones_now.append("FIRST_ESCAPE")
                    if pdata["caught"]:
                        arrests += 1
                        if "FIRST_ARREST" not in seen_milestones:
                            seen_milestones.add("FIRST_ARREST")
                            milestones_now.append("FIRST_ARREST")
                    for metric, tag in (("picked_tool", "FIRST_TOOL"), ("flipped_switch", "FIRST_BLACKOUT"), ("broke_wall", "WALL_BROKEN"), ("opened_vent", "VENT_OPENED"), ("unlocked_door", "DOOR_UNLOCKED")):
                        if pdata[metric] and tag not in seen_milestones:
                            seen_milestones.add(tag)
                            milestones_now.append(tag)

                mean_team_score = float(np.mean(team_scores)) if team_scores else -1e9
                if mean_team_score > best_team_score:
                    best_team_score = mean_team_score
                    best_team_idx = idx

            p_scores = [float(np.mean(lst)) if lst else -999.0 for lst in p_score_lists]
            g_scores = [float(np.mean(lst)) if lst else -999.0 for lst in g_score_lists]

            p_best = float(max(p_scores))
            p_avg = float(np.mean(p_scores))
            g_best = float(max(g_scores))
            g_avg = float(np.mean(g_scores))

            if p_best > best_p_record:
                best_p_record = p_best
                milestones_now.append("P_RECORD")
            if g_best > best_g_record:
                best_g_record = g_best
                milestones_now.append("G_RECORD")

            route_diversity_teams = sum(1 for res in results if res.get("route_diversity", False))
            bait_like_arrests_total = sum(int(res.get("bait_like_arrests", 0)) for res in results)
            escapes_after_bait_total = sum(int(res.get("escapes_after_bait", 0)) for res in results)
            bait_escape_delays = [delay for res in results for delay in res.get("bait_escape_delays", [])]
            entry = {
                "gen": gen,
                "p_best": round(p_best, 2),
                "p_avg": round(p_avg, 2),
                "g_best": round(g_best, 2),
                "g_avg": round(g_avg, 2),
                "escapes": escapes,
                "arrests": arrests,
                "progress_counts": milestone_counts,
                "escape_routes": route_counts,
                "route_diversity_teams": route_diversity_teams,
                "bait_like_arrests": bait_like_arrests_total,
                "escapes_after_bait": escapes_after_bait_total,
                "bait_escape_delay_avg": round(float(np.mean(bait_escape_delays)), 2) if bait_escape_delays else 0.0,
                "survival_steps_avg": round(float(np.mean(survival_steps)), 2) if survival_steps else 0.0,
                "milestones": milestones_now,
            }
            history.append(entry)

            best_members, best_g0_idx, best_g1_idx = team_indices[best_team_idx]
            best_p_idx = best_members[0]
            save_generation(gen, p_pop, g_pop, p_scores, g_scores, (best_p_idx, best_g0_idx, best_g1_idx), entry)
            tmp_hist = history_path.with_suffix(".tmp")
            with open(tmp_hist, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
            os.replace(tmp_hist, history_path)

            if milestones_now:
                with open(highlights_path, "a", encoding="utf-8") as f:
                    f.write(f"Gen {gen:04d} | P_best={p_best:+.1f} G_best={g_best:+.1f} Esc={escapes} Arr={arrests} | {', '.join(milestones_now)}\n")

            ms_str = f"  <-- {', '.join(milestones_now)}" if milestones_now else ""
            print(f"Gen {gen:04d} | P: best={p_best:+6.1f} avg={p_avg:+6.1f} | G: best={g_best:+6.1f} avg={g_avg:+6.1f} | Esc={escapes:2d} Arr={arrests:2d}{ms_str}")

            # Live visual preview (shows every generation unless Turbo is toggled on;
            # even in Turbo mode, pauses to show major breakthroughs!)
            major_event = any(m in milestones_now for m in ("FIRST_ESCAPE", "FIRST_ARREST", "WALL_BROKEN", "VENT_OPENED", "DOOR_UNLOCKED"))
            if renderer is not None and (not turbo_mode or major_event):
                p_order = np.argsort(p_scores)[::-1]
                g_order = np.argsort(g_scores)[::-1]
                top_p_nets = [p_pop[i] for i in p_order[:10]]
                top_g_nets = (g_pop[g_order[0]], g_pop[g_order[1]])
                t_stats = {
                    "p_best": [h["p_best"] for h in history],
                    "g_best": [h["g_best"] for h in history],
                    "total_escapes": sum(h["escapes"] for h in history),
                    "total_arrests": sum(h["arrests"] for h in history),
                }
                keep_going, swarm_mode, turbo_mode = run_live_replay(
                    renderer, top_p_nets, top_g_nets, gen, t_stats, swarm_mode, turbo_mode
                )
                if not keep_going:
                    break
            elif renderer is not None:
                # Pump Pygame events in turbo mode so window stays responsive
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        sys.exit(0)
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_f:
                        turbo_mode = False

            # Evolve both populations!
            p_pop = evolve_population(p_pop, p_scores, elites=4, sigma=0.14, rate=0.22, rng=rng)
            g_pop = evolve_population(g_pop, g_scores, elites=4, sigma=0.14, rate=0.22, rng=rng)

    if renderer is not None:
        pygame.quit()
    print("Training stopped cleanly. Checkpoints saved in:", CHECKPOINT_DIR)


if __name__ == "__main__":
    main()
