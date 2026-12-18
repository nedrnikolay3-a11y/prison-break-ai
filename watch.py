"""Studio Replay Viewer with automatic live refresh for recording in OBS."""

import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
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
)
from config import FPS
from env import PrisonEnv
from renderer import PrisonRenderer

DEMO = False
CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"
GUARDS_FROM_GEN = 1
MILESTONE_TAGS = (
    "FIRST_ESCAPE",
    "FIRST_ARREST",
    "FIRST_TOOL",
    "FIRST_BLACKOUT",
    "WALL_BROKEN",
    "VENT_OPENED",
    "DOOR_UNLOCKED",
    "P_RECORD",
)


def load_gen_data(gen: int):
    path = CHECKPOINT_DIR / f"gen_{gen:04d}.npz"
    data = np.load(path, allow_pickle=False)
    p_top = [NeuralNet.unpack(v, PRISONER_OBS_SIZE, PRISONER_HIDDEN_SIZE, PRISONER_ACT_SIZE) for v in data["p_top"]]
    g_top = [NeuralNet.unpack(v, GUARD_OBS_SIZE, GUARD_HIDDEN_SIZE, GUARD_ACT_SIZE) for v in data["g_top"]]
    match_p = NeuralNet.unpack(data["match_p"], PRISONER_OBS_SIZE, PRISONER_HIDDEN_SIZE, PRISONER_ACT_SIZE)
    match_g0 = NeuralNet.unpack(data["match_g0"], GUARD_OBS_SIZE, GUARD_HIDDEN_SIZE, GUARD_ACT_SIZE)
    match_g1 = NeuralNet.unpack(data["match_g1"], GUARD_OBS_SIZE, GUARD_HIDDEN_SIZE, GUARD_ACT_SIZE)
    meta = json.loads(str(data["meta"]))
    return p_top, g_top, match_p, (match_g0, match_g1), meta


def scan_history(history_path: Path) -> Tuple[List[Dict], List[int], List[int]]:
    with open(history_path, "r", encoding="utf-8") as f:
        history: List[Dict] = json.load(f)
    available_gens = [h["gen"] for h in history if (CHECKPOINT_DIR / f"gen_{h['gen']:04d}.npz").exists()]
    milestone_indices = [
        idx for idx, _ in enumerate(available_gens)
        if idx < len(history) and any(m in history[idx].get("milestones", []) for m in MILESTONE_TAGS)
    ]
    return history, available_gens, milestone_indices


def main():
    history_path = CHECKPOINT_DIR / "history.json"
    if not history_path.exists():
        print("No checkpoints found yet! Run `python train.py` first.")
        return

    history, available_gens, milestone_indices = scan_history(history_path)
    if not available_gens:
        print("No gen_XXXX.npz files found.")
        return

    last_mtime = history_path.stat().st_mtime
    auto_follow = False
    auto_next = not DEMO
    waiting_for_new_gen = False
    gen_idx = len(available_gens) - 1  # Start on the latest generation
    generation_input = ""
    generation_input_active = False
    generation_notice = ""
    swarm_mode = True
    speed_mult = 1  # 0 = 30 FPS slow-mo, 1 = 60 FPS, 2 = 120 FPS
    paused = False

    dummy_env = PrisonEnv(num_prisoners=1, enable_visual_fx=True)
    renderer = PrisonRenderer(dummy_env)
    renderer.show_guard_rays = True

    controls = [
        "ПРОСМОТР (для OBS):",
        " Влево/Вправо : Поколение",
        " N : Авто-след. (ждать новое)",
        " A : Прыгнуть на последнее",
        " J : Ввести номер поколения",
        " M : След. событие",
        " S : 1 Чемпион / 10 Рой",
        " B/R/G : Мозг / Лучи зек/коп",
        " 1/2/3/4 : 0.5x/1x/2x/5x",
        " Охрана активна",
        " F11: Полный экран | Space: Пауза",
        " Bksp: Заново",
    ]

    def setup_episode():
        g_num = available_gens[gen_idx]
        p_top, g_top, _, _, meta = load_gen_data(g_num)
        security_enabled = g_num >= GUARDS_FROM_GEN
        if swarm_mode:
            p_nets = p_top[:10]
            g_nets = (g_top[0], g_top[1] if len(g_top) > 1 else g_top[0])
            env = PrisonEnv(num_prisoners=len(p_nets), enable_visual_fx=True, shared_items=False, security_enabled=security_enabled)
        else:
            p_nets = [p_top[0]]
            g_nets = (g_top[0], g_top[1] if len(g_top) > 1 else g_top[0])
            env = PrisonEnv(num_prisoners=1, enable_visual_fx=True, shared_items=True, security_enabled=security_enabled)
        if not security_enabled:
            env.guards.clear()
        renderer.env = env
        obs = env.reset()
        return g_num, p_nets, g_nets, meta, env, obs

    def refresh_history():
        nonlocal last_mtime, history, available_gens, milestone_indices
        try:
            cur_mtime = history_path.stat().st_mtime
            if cur_mtime != last_mtime:
                new_hist, new_gens, new_ms = scan_history(history_path)
                if new_gens:
                    last_mtime = cur_mtime
                    history, available_gens, milestone_indices = new_hist, new_gens, new_ms
                    return True
        except (OSError, json.JSONDecodeError, ValueError):
            pass
        return False

    g_num, p_nets, g_nets, meta, env, obs = setup_episode()
    poll_ticks = 0

    running = True
    while running:
        poll_ticks += 1
        poll_interval = 18 if waiting_for_new_gen else 45
        if poll_ticks >= poll_interval:
            poll_ticks = 0
            prev_latest = available_gens[-1]
            if refresh_history():
                if waiting_for_new_gen and gen_idx + 1 < len(available_gens):
                    waiting_for_new_gen = False
                    gen_idx += 1
                    g_num, p_nets, g_nets, meta, env, obs = setup_episode()
                elif auto_follow and available_gens[-1] != prev_latest:
                    gen_idx = len(available_gens) - 1
                    g_num, p_nets, g_nets, meta, env, obs = setup_episode()
                elif gen_idx >= len(available_gens):
                    waiting_for_new_gen = False
                    gen_idx = len(available_gens) - 1
                    g_num, p_nets, g_nets, meta, env, obs = setup_episode()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if generation_input_active:
                    if event.key == pygame.K_ESCAPE:
                        generation_input_active = False
                        generation_input = ""
                        generation_notice = ""
                    elif event.key == pygame.K_RETURN:
                        try:
                            requested_gen = int(generation_input)
                            if requested_gen in available_gens:
                                auto_follow = False
                                auto_next = False
                                waiting_for_new_gen = False
                                gen_idx = available_gens.index(requested_gen)
                                g_num, p_nets, g_nets, meta, env, obs = setup_episode()
                                generation_notice = f"Загружено поколение {requested_gen}"
                            else:
                                generation_notice = f"Поколение {requested_gen} не найдено"
                        except ValueError:
                            generation_notice = "Введите номер поколения"
                        generation_input_active = False
                        generation_input = ""
                    elif event.key == pygame.K_BACKSPACE:
                        generation_input = generation_input[:-1]
                    elif event.unicode.isdigit() and len(generation_input) < 6:
                        generation_input += event.unicode
                elif event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_F11:
                    renderer.toggle_fullscreen()
                elif event.key == pygame.K_j:
                    generation_input_active = True
                    generation_input = ""
                    generation_notice = ""
                elif event.key == pygame.K_RIGHT:
                    auto_follow = False
                    waiting_for_new_gen = False
                    gen_idx = (gen_idx + 1) % len(available_gens)
                    g_num, p_nets, g_nets, meta, env, obs = setup_episode()
                elif event.key == pygame.K_LEFT:
                    auto_follow = False
                    waiting_for_new_gen = False
                    gen_idx = (gen_idx - 1) % len(available_gens)
                    g_num, p_nets, g_nets, meta, env, obs = setup_episode()
                elif event.key == pygame.K_n:
                    auto_next = not auto_next
                    if not auto_next and waiting_for_new_gen:
                        waiting_for_new_gen = False
                        g_num, p_nets, g_nets, meta, env, obs = setup_episode()
                elif event.key == pygame.K_a:
                    auto_follow = not auto_follow
                    waiting_for_new_gen = False
                    gen_idx = len(available_gens) - 1
                    g_num, p_nets, g_nets, meta, env, obs = setup_episode()
                elif event.key == pygame.K_m and milestone_indices:
                    auto_follow = False
                    waiting_for_new_gen = False
                    nxt = [i for i in milestone_indices if i > gen_idx]
                    gen_idx = nxt[0] if nxt else milestone_indices[0]
                    g_num, p_nets, g_nets, meta, env, obs = setup_episode()
                elif event.key == pygame.K_s:
                    swarm_mode = not swarm_mode
                    waiting_for_new_gen = False
                    g_num, p_nets, g_nets, meta, env, obs = setup_episode()
                elif event.key == pygame.K_BACKSPACE:
                    waiting_for_new_gen = False
                    g_num, p_nets, g_nets, meta, env, obs = setup_episode()
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_b:
                    renderer.show_brain = not renderer.show_brain
                elif event.key == pygame.K_r:
                    renderer.show_rays = not renderer.show_rays
                elif event.key == pygame.K_g:
                    renderer.show_guard_rays = not renderer.show_guard_rays
                elif event.key == pygame.K_1:
                    speed_mult = 0
                elif event.key == pygame.K_2:
                    speed_mult = 1
                elif event.key == pygame.K_3:
                    speed_mult = 2
                elif event.key == pygame.K_4:
                    speed_mult = 3

        brain_viz = None
        episode_finished = False
        steps_per_frame = 5 if speed_mult == 3 else 1
        if not paused and not waiting_for_new_gen and not generation_input_active:
            for _ in range(steps_per_frame):
                p_acts = []
                for idx, pnet in enumerate(p_nets):
                    if idx == 0:
                        out, brain_viz = pnet.forward(obs[idx], return_viz=True)
                    else:
                        out = pnet.forward(obs[idx])
                    p_acts.append(decode_prisoner_action(out))

                if env.security_enabled:
                    g0_act = decode_guard_action(g_nets[0].forward(env.get_guard_observation(0)))
                    g1_act = decode_guard_action(g_nets[1].forward(env.get_guard_observation(1)))
                    guard_actions = [g0_act, g1_act]
                else:
                    guard_actions = None
                obs, _, done, _ = env.step(p_acts, guard_actions=guard_actions)
                if done:
                    episode_finished = True
                    break

        alive_pids = [p.pid for p in env.prisoners if p.alive and not p.escaped]
        active_pid = alive_pids[0] if alive_pids else 0
        ms_ru = {
            "FIRST_ESCAPE": "ПЕРВЫЙ ПОБЕГ",
            "FIRST_ARREST": "ПЕРВЫЙ АРЕСТ",
            "FIRST_TOOL": "ИНСТРУМЕНТ",
            "FIRST_BLACKOUT": "БЛЭКАУТ",
            "WALL_BROKEN": "СТЕНА ПРОБИТА",
            "VENT_OPENED": "ЛЮК ОТКРЫТ",
            "DOOR_UNLOCKED": "ДВЕРЬ ОТКРЫТА",
            "P_RECORD": "РЕКОРД ЗЕКА",
            "G_RECORD": "РЕКОРД КОПА",
        }
        ms_list = meta.get("milestones", [])
        ms_tag = f" [{ms_ru.get(ms_list[0], ms_list[0])}]" if ms_list else ""
        if waiting_for_new_gen:
            mode_tag = f" [ЖДЁМ ПОК #{g_num + 1}...]"
        elif auto_next:
            mode_tag = " [АВТО→]"
        elif auto_follow:
            mode_tag = " [LIVE]"
        else:
            mode_tag = ""
        banner = f"ПОК #{g_num}{mode_tag}{ms_tag}"
        if generation_input_active:
            banner += f" | ВВЕДИ ПОК: {generation_input}_"
        elif generation_notice:
            banner += f" | {generation_notice}"

        t_stats = {
            "p_best": [h["p_best"] for h in history[: gen_idx + 1]],
            "g_best": [h["g_best"] for h in history[: gen_idx + 1]],
            "total_escapes": sum(h["escapes"] for h in history[: gen_idx + 1]),
            "total_arrests": sum(h["arrests"] for h in history[: gen_idx + 1]),
        }

        fps = 30 if speed_mult == 0 else (FPS * 2 if speed_mult == 2 else FPS)
        renderer.render(
            active_pid=active_pid,
            fps_cap=fps,
            extra_banner=banner,
            brain_viz=brain_viz,
            training_stats=t_stats,
            controls_lines=controls,
        )

        if episode_finished:
            pygame.time.wait(150 if speed_mult == 3 else 800)
            if auto_next:
                refresh_history()
                if gen_idx + 1 < len(available_gens):
                    gen_idx += 1
                    g_num, p_nets, g_nets, meta, env, obs = setup_episode()
                else:
                    waiting_for_new_gen = True
            else:
                g_num, p_nets, g_nets, meta, env, obs = setup_episode()

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
