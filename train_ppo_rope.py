#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from collections import deque
import json
import multiprocessing as mp
import os
from queue import Empty
import shutil
import sys
import time
import traceback
from typing import Any, Callable, Optional, Union

import numpy as np
import torch as th

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from rope_mocap_env import RopeMocapAvoidEnv

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


class TqdmProgressBarCallback(BaseCallback):
    """
    Custom tqdm progress bar (Figure-1 style).
    - Uses ASCII-only bar characters to avoid terminal encoding issues.
    - Writes to STDERR so SB3 logs on STDOUT won't destroy the bar line.
    """
    def __init__(self, total_timesteps: int, desc: str = "Training", color: str = "magenta"):
        super().__init__(verbose=0)
        self.total_timesteps = int(total_timesteps)
        self.desc = str(desc)
        self.pbar = None
        self.use_tqdm = tqdm is not None
        self._simple_last_len = 0
        self._last = 0
        self._start_time = 0.0
        cmap = {
            "magenta": "\033[95m",
            "green": "\033[92m",
            "cyan": "\033[96m",
            "none": "",
        }
        self.color_code = cmap.get(str(color).lower(), "\033[95m")
        self.reset_code = "\033[0m" if self.color_code else ""

    def _on_training_start(self) -> None:
        self._start_time = time.perf_counter()
        if not self.use_tqdm:
            # Simple fallback progress printer to stderr when tqdm not available
            self._last = 0
            try:
                fill_char = "#"
                empty_char = "-"
                width = 30
                filled = 0
                bar = self.color_code + (fill_char * filled) + self.reset_code + (empty_char * (width - filled))
                sys.stderr.write(f"{self.desc}:   0.0% | {bar} | {0:,}/{self.total_timesteps:,} ts | 0.0 ts/s")
                sys.stderr.flush()
            except Exception:
                pass
            return

        # IMPORTANT:
        # - file=sys.stderr keeps SB3 logs (stdout) and tqdm bar separated
        # - ASCII-only characters avoid mojibake on non-UTF8 terminals
        self.pbar = tqdm(
            total=self.total_timesteps,
            desc=self.desc,
            dynamic_ncols=True,
            leave=True,
            file=sys.stderr,          # <-- keep SB3 logs clean on stdout
            disable=False,

            # ASCII-only bar to avoid mojibake under non-UTF8 consoles
            ascii="-#",
            # Explicitly expose percentage + speed + ETA
            bar_format="{desc}: " + self.color_code + "{bar}" + self.reset_code + " {percentage:6.2f}% | {n_fmt}/{total_fmt} ts [{elapsed}<{remaining}, {rate_fmt}]",
            position=0,
            mininterval=0.2,
            smoothing=0.0,
            unit="ts",
        )
        self._last = 0
        self.pbar.update(0)

    def _on_step(self) -> bool:
        cur = int(self.num_timesteps)
        delta = cur - self._last
        if delta <= 0:
            return True
        if self.use_tqdm:
            if self.pbar is not None:
                self.pbar.update(delta)
        else:
            # update simple stderr line with percentage + speed
            try:
                fill_char = "#"
                empty_char = "-"
                width = 30
                perc = float(cur) / float(self.total_timesteps) * 100.0
                filled = int(round((perc / 100.0) * width))
                if filled < 0:
                    filled = 0
                if filled > width:
                    filled = width
                bar = self.color_code + (fill_char * filled) + self.reset_code + (empty_char * (width - filled))
                elapsed = max(1e-9, time.perf_counter() - self._start_time)
                rate = float(cur) / elapsed
                sys.stderr.write(f"\r{self.desc}: {perc:6.2f}% | {bar} | {cur:,}/{self.total_timesteps:,} ts | {rate:,.1f} ts/s")
                sys.stderr.flush()
            except Exception:
                pass
        self._last = cur
        return True

    def _on_training_end(self) -> None:
        if self.use_tqdm:
            if self.pbar is not None:
                cur = int(self.num_timesteps)
                if cur > self._last:
                    self.pbar.update(cur - self._last)
                self.pbar.close()
                self.pbar = None
        else:
            try:
                sys.stderr.write("\n")
                sys.stderr.flush()
            except Exception:
                pass


def _clip_range_value(clip_range: Any) -> float:
    if callable(clip_range):
        return float(clip_range(1.0))
    return float(clip_range)


def _single_env_step(env: RopeMocapAvoidEnv, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
    out = env.step(action)
    if isinstance(out, tuple) and len(out) == 5:
        obs, reward, terminated, truncated, info = out
        done = bool(terminated) or bool(truncated)
        return obs, float(reward), done, info if isinstance(info, dict) else {}
    if isinstance(out, tuple) and len(out) == 4:
        obs, reward, done, info = out
        return obs, float(reward), bool(done), info if isinstance(info, dict) else {}
    raise RuntimeError(f"Unexpected env.step() return format: type={type(out)}, len={len(out) if isinstance(out, tuple) else 'NA'}")


def _single_env_reset(env: RopeMocapAvoidEnv, seed: Optional[int]) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        out = env.reset(seed=seed)
    except TypeError:
        out = env.reset()
    if isinstance(out, tuple) and len(out) == 2:
        obs, info = out
        return obs, info if isinstance(info, dict) else {}
    return out, {}


def _is_success_from_info(info: dict[str, Any], success_thresh: float) -> bool:
    if "is_success" in info:
        return bool(info["is_success"])
    d0 = info.get("d0", None)
    d1 = info.get("d1", None)
    if d0 is None or d1 is None:
        return False
    try:
        return (float(d0) < float(success_thresh)) and (float(d1) < float(success_thresh))
    except Exception:
        return False


def _normalize_obs_for_policy(obs_raw: np.ndarray, vecnorm: Optional[VecNormalize]) -> np.ndarray:
    if vecnorm is None:
        return obs_raw
    obs_b = np.asarray(obs_raw, dtype=np.float32)[None, ...]
    obs_n = vecnorm.normalize_obs(obs_b)
    return obs_n[0]


def _safe_nanmean(values: list[float]) -> float:
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def _safe_float(value: Any, *, default: float) -> float:
    try:
        x = float(value)
    except Exception:
        return float(default)
    if not np.isfinite(x):
        return float(default)
    return x


def _deterministic_best_score(det_summary: dict[str, Any]) -> tuple[float, float, float, float]:
    """
    Lexicographic best score (higher is better):
      1) success_rate
      2) - (mean_d0 + mean_d1)
      3) mean_ep_ret
      4) - mean_ep_len
    Non-finite values are downgraded to the worst side.
    """
    success_rate = _safe_float(det_summary.get("success_rate", None), default=float("-inf"))
    mean_d0 = _safe_float(det_summary.get("mean_d0", None), default=float("inf"))
    mean_d1 = _safe_float(det_summary.get("mean_d1", None), default=float("inf"))
    mean_ep_len = _safe_float(det_summary.get("mean_ep_len", None), default=float("inf"))
    mean_ep_ret = _safe_float(det_summary.get("mean_ep_ret", None), default=float("-inf"))

    distance_sum = mean_d0 + mean_d1
    if not np.isfinite(distance_sum):
        distance_sum = float("inf")
    return (
        float(success_rate),
        -float(distance_sum),
        float(mean_ep_ret),
        -float(mean_ep_len),
    )


def _best_criterion_payload(score: tuple[float, float, float, float]) -> dict[str, float]:
    success_rate, neg_distance_sum, mean_ep_ret, neg_mean_ep_len = score
    distance_sum = float("inf") if not np.isfinite(neg_distance_sum) else float(-neg_distance_sum)
    mean_ep_len = float("inf") if not np.isfinite(neg_mean_ep_len) else float(-neg_mean_ep_len)
    return {
        "success_rate": float(success_rate),
        "distance_sum": float(distance_sum),
        "mean_ep_len": float(mean_ep_len),
        "mean_ep_ret": float(mean_ep_ret),
    }


def _summary_success_rate_for_best(summary: Optional[dict[str, Any]]) -> float:
    if not isinstance(summary, dict):
        return float("-inf")
    return _safe_float(summary.get("success_rate", None), default=float("-inf"))


def _summary_distance_sum_for_best(summary: Optional[dict[str, Any]]) -> float:
    if not isinstance(summary, dict):
        return float("inf")
    d0 = _safe_float(summary.get("mean_d0", None), default=float("inf"))
    d1 = _safe_float(summary.get("mean_d1", None), default=float("inf"))
    s = d0 + d1
    if not np.isfinite(s):
        return float("inf")
    return float(s)


def _curriculum_best_score(
    *,
    event: dict[str, Any],
    det_summary: Optional[dict[str, Any]],
    sto_summary: Optional[dict[str, Any]],
) -> tuple[float, float, float, float, float, float]:
    """
    Curriculum-mode model selection score (higher is better), lexicographic:
      1) hard_pass flag (1/0), where hard_pass means:
           - no-rand DET >= 95%
           - no-rand STO >= 95%
           - no-rand DET mean(d0+d1) <= 0.90
      2) rho_min
      3) min(full-range DET, full-range STO)
      4) full-range DET
      5) full-range STO
      6) - full-range DET distance_sum
    """
    progress = event.get("curriculum_progress", None)
    rho_min = float("-inf")
    if isinstance(progress, dict):
        rho_min = _safe_float(progress.get("rho_min", None), default=float("-inf"))

    no_rand_det = event.get("no_rand_det", None)
    no_rand_sto = event.get("no_rand_sto", None)
    no_rand_det_sr = _summary_success_rate_for_best(no_rand_det)
    no_rand_sto_sr = _summary_success_rate_for_best(no_rand_sto)
    no_rand_det_dsum = _summary_distance_sum_for_best(no_rand_det)

    full_det_sr = _summary_success_rate_for_best(det_summary)
    full_sto_sr = _summary_success_rate_for_best(sto_summary)
    full_min_sr = min(full_det_sr, full_sto_sr)
    full_det_dsum = _summary_distance_sum_for_best(det_summary)

    hard_pass = bool(
        (no_rand_det_sr >= 0.95)
        and (no_rand_sto_sr >= 0.95)
        and (no_rand_det_dsum <= 0.90)
    )

    return (
        1.0 if hard_pass else 0.0,
        float(rho_min),
        float(full_min_sr),
        float(full_det_sr),
        float(full_sto_sr),
        -float(full_det_dsum),
    )


def _curriculum_best_criterion_payload(score: tuple[float, float, float, float, float, float]) -> dict[str, Any]:
    hard_pass, rho_min, full_min_sr, full_det_sr, full_sto_sr, neg_full_det_dsum = score
    full_det_dsum = float("inf") if not np.isfinite(neg_full_det_dsum) else float(-neg_full_det_dsum)
    return {
        "mode": "curriculum_rho",
        "hard_constraints_passed": bool(hard_pass >= 0.5),
        "rho_min": float(rho_min),
        "full_range_min_sr": float(full_min_sr),
        "full_range_det_sr": float(full_det_sr),
        "full_range_sto_sr": float(full_sto_sr),
        "full_range_det_distance_sum": float(full_det_dsum),
        "no_rand_det_sr_threshold": 0.95,
        "no_rand_sto_sr_threshold": 0.95,
        "no_rand_det_dsum_threshold": 0.90,
    }


def _distance_sum_from_det_summary(det_summary: dict[str, Any]) -> float:
    d0 = _safe_float(det_summary.get("mean_d0", None), default=float("inf"))
    d1 = _safe_float(det_summary.get("mean_d1", None), default=float("inf"))
    s = d0 + d1
    if not np.isfinite(s):
        return float("inf")
    return float(s)


def _evaluate_vectorized(
    *,
    model: PPO,
    venv: VecEnv,
    episodes: int,
    deterministic: bool,
    success_thresh: float,
    seed: int,
) -> Optional[dict[str, Any]]:
    if episodes <= 0:
        return None

    try:
        venv.seed(int(seed))
    except Exception:
        pass

    obs = venv.reset()
    n_envs = int(getattr(venv, "num_envs", 1))
    running_len = np.zeros(n_envs, dtype=np.int64)
    running_ret = np.zeros(n_envs, dtype=np.float64)
    successes = 0
    done_eps = 0
    ep_lens: list[int] = []
    ep_rets: list[float] = []
    d0_list: list[float] = []
    d1_list: list[float] = []

    while done_eps < episodes:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, rewards, dones, infos = venv.step(action)

        rewards_arr = np.asarray(rewards, dtype=np.float64).reshape(-1)
        dones_arr = np.asarray(dones, dtype=bool).reshape(-1)
        running_len += 1
        running_ret += rewards_arr

        done_idx = np.where(dones_arr)[0]
        for idx in done_idx:
            if done_eps >= episodes:
                break
            info = infos[idx] if isinstance(infos[idx], dict) else {}
            ok = _is_success_from_info(info, success_thresh)
            successes += int(ok)
            ep_lens.append(int(running_len[idx]))
            ep_rets.append(float(running_ret[idx]))
            d0_list.append(float(info.get("d0", np.nan)))
            d1_list.append(float(info.get("d1", np.nan)))
            running_len[idx] = 0
            running_ret[idx] = 0.0
            done_eps += 1

    success_rate = float(successes) / float(max(1, episodes))
    return {
        "successes": int(successes),
        "episodes": int(episodes),
        "success_rate": success_rate,
        "mean_ep_len": _safe_nanmean([float(v) for v in ep_lens]),
        "mean_ep_ret": _safe_nanmean(ep_rets),
        "mean_d0": _safe_nanmean(d0_list),
        "mean_d1": _safe_nanmean(d1_list),
    }


def _evaluate_snapshot_job(job: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    step = int(job["step"])
    model_path = str(job["model_path"])
    vecnorm_path = job.get("vecnorm_path", None)
    if vecnorm_path is not None:
        vecnorm_path = str(vecnorm_path)

    model = PPO.load(model_path, device=str(cfg["eval_async_device"]))
    eval_mode = str(job.get("eval_randomization_mode", cfg.get("eval_randomization_mode", "full_range"))).strip().lower()

    main_randomize_goals = bool(job.get("randomize_goals", cfg["randomize_goals"]))
    main_randomize_obstacles = bool(job.get("randomize_obstacles", cfg["randomize_obstacles"]))
    main_randomize_mocap_init = bool(job.get("randomize_mocap_init", cfg["randomize_mocap_init"]))
    main_obstacle_random_radius = job.get("obstacle_random_radius", None)
    main_goals_random_radius = job.get("goals_random_radius", None)
    main_mocaps_random_radius = job.get("mocaps_random_radius", None)

    def _build_eval_venv(
        *,
        randomize_goals: bool,
        randomize_obstacles: bool,
        randomize_mocap_init: bool,
        obstacle_random_radius: Optional[float],
        goals_random_radius: Optional[float],
        mocaps_random_radius: Optional[float],
    ) -> VecEnv:
        env_fns = [
            make_env_fn(
                rank=i,
                seed=int(cfg["eval_seed"]),
                xml_path=str(cfg["xml_path"]),
                frame_skip=int(cfg["frame_skip"]),
                action_scale=float(cfg["action_scale"]),
                max_steps=int(cfg["max_steps"]),
                max_substep_delta_scalar=float(cfg["max_substep_delta_scalar"]),
                randomize_goals=bool(randomize_goals),
                randomize_obstacles=bool(randomize_obstacles),
                randomize_mocap_init=bool(randomize_mocap_init),
                align_rope_on_reset=bool(cfg.get("align_rope_on_reset", True)),
                rope_rect_terminate=bool(cfg["rope_rect_terminate"]),
                mocap_contact_terminate=bool(cfg["mocap_contact_terminate"]),
                obs_include_mocap_abs=bool(cfg.get("obs_include_mocap_abs", True)),
                obs_include_mocap_kin=bool(cfg["obs_include_mocap_kin"]),
                obs_delta_clip=float(cfg["obs_delta_clip"]),
                mocap_collision_penalty=float(cfg["mocap_collision_penalty"]),
                proximity_penalty_weight=float(cfg["proximity_penalty_weight"]),
                proximity_threshold=float(cfg["proximity_threshold"]),
                success_thresh=float(cfg["success_thresh"]),
                side_consistency_check=bool(cfg["side_consistency_check"]),
                side_consistency_penalty=float(cfg["side_consistency_penalty"]),
                side_consistency_expand=float(cfg["side_consistency_expand"]),
                side_consistency_terminate=bool(cfg["side_consistency_terminate"]),
                action_smoothing=bool(cfg["action_smoothing"]),
                action_smoothing_alpha=float(cfg["action_smoothing_alpha"]),
                stagnation_penalty_enable=bool(cfg["stagnation_penalty_enable"]),
                stagnation_progress_eps=float(cfg["stagnation_progress_eps"]),
                stagnation_mocap_disp_eps=float(cfg["stagnation_mocap_disp_eps"]),
                stagnation_warmup_steps=int(cfg["stagnation_warmup_steps"]),
                stagnation_penalty_slope=float(cfg["stagnation_penalty_slope"]),
                stagnation_penalty_max=float(cfg["stagnation_penalty_max"]),
                progress_metric=str(cfg["progress_metric"]),
                distance_metric=str(cfg["distance_metric"]),
                distance_worst_alpha=float(cfg["distance_worst_alpha"]),
                near_success_closeness_mode=str(cfg["near_success_closeness_mode"]),
                near_success_require_both=bool(cfg["near_success_require_both"]),
                near_success_once=bool(cfg["near_success_once"]),
                imbalance_penalty_weight=float(cfg["imbalance_penalty_weight"]),
                reset_settle_steps=int(cfg["reset_settle_steps"]),
                max_reset_tries=int(cfg["max_reset_tries"]),
                reset_interp_steps=int(cfg["reset_interp_steps"]),
                obstacle_random_radius=None if obstacle_random_radius is None else float(obstacle_random_radius),
                goals_random_radius=None if goals_random_radius is None else float(goals_random_radius),
                mocaps_random_radius=None if mocaps_random_radius is None else float(mocaps_random_radius),
            )
            for i in range(int(cfg["eval_n_envs"]))
        ]
        if int(cfg["eval_n_envs"]) == 1:
            base_venv: VecEnv = DummyVecEnv(env_fns)
        else:
            base_venv = SubprocVecEnv(env_fns, start_method="spawn")
        if vecnorm_path and os.path.isfile(vecnorm_path):
            venv = VecNormalize.load(vecnorm_path, base_venv)
            venv.training = False
            venv.norm_reward = False
            return venv
        return base_venv

    def _run_eval_pair(
        *,
        randomize_goals: bool,
        randomize_obstacles: bool,
        randomize_mocap_init: bool,
        obstacle_random_radius: Optional[float],
        goals_random_radius: Optional[float],
        mocaps_random_radius: Optional[float],
        episodes_det: int,
        episodes_sto: int,
    ) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
        venv = _build_eval_venv(
            randomize_goals=randomize_goals,
            randomize_obstacles=randomize_obstacles,
            randomize_mocap_init=randomize_mocap_init,
            obstacle_random_radius=obstacle_random_radius,
            goals_random_radius=goals_random_radius,
            mocaps_random_radius=mocaps_random_radius,
        )
        try:
            det_summary_i = _evaluate_vectorized(
                model=model,
                venv=venv,
                episodes=int(episodes_det),
                deterministic=True,
                success_thresh=float(cfg["success_thresh"]),
                seed=int(cfg["eval_seed"]),
            )
            sto_summary_i = _evaluate_vectorized(
                model=model,
                venv=venv,
                episodes=int(episodes_sto),
                deterministic=False,
                success_thresh=float(cfg["success_thresh"]),
                seed=int(cfg["eval_seed"]) + 100000,
            )
            return det_summary_i, sto_summary_i
        finally:
            try:
                venv.close()
            except Exception:
                pass

    det_summary, sto_summary = _run_eval_pair(
        randomize_goals=main_randomize_goals,
        randomize_obstacles=main_randomize_obstacles,
        randomize_mocap_init=main_randomize_mocap_init,
        obstacle_random_radius=None if main_obstacle_random_radius is None else float(main_obstacle_random_radius),
        goals_random_radius=None if main_goals_random_radius is None else float(main_goals_random_radius),
        mocaps_random_radius=None if main_mocaps_random_radius is None else float(main_mocaps_random_radius),
        episodes_det=int(cfg["eval_episodes_det"]),
        episodes_sto=int(cfg["eval_episodes_sto"]),
    )

    no_rand_det: Optional[dict[str, Any]] = None
    no_rand_sto: Optional[dict[str, Any]] = None
    if bool(cfg.get("gate_require_no_rand", False)):
        nr_det_eps = int(cfg.get("gate_no_rand_episodes_det", 0))
        nr_sto_eps = int(cfg.get("gate_no_rand_episodes_sto", 0))
        if nr_det_eps > 0 or nr_sto_eps > 0:
            no_rand_det, no_rand_sto = _run_eval_pair(
                randomize_goals=False,
                randomize_obstacles=False,
                randomize_mocap_init=False,
                obstacle_random_radius=None,
                goals_random_radius=None,
                mocaps_random_radius=None,
                episodes_det=nr_det_eps,
                episodes_sto=nr_sto_eps,
            )

    out: dict[str, Any] = {
        "step": step,
        "det": det_summary,
        "sto": sto_summary,
        "eval_randomization_mode": eval_mode,
        "eval_distribution": {
            "randomize_goals": bool(main_randomize_goals),
            "randomize_obstacles": bool(main_randomize_obstacles),
            "randomize_mocap_init": bool(main_randomize_mocap_init),
            "obstacle_random_radius": None if main_obstacle_random_radius is None else float(main_obstacle_random_radius),
            "goals_random_radius": None if main_goals_random_radius is None else float(main_goals_random_radius),
            "mocaps_random_radius": None if main_mocaps_random_radius is None else float(main_mocaps_random_radius),
        },
        "model_path": model_path,
        "vecnorm_path": vecnorm_path,
    }
    if isinstance(job.get("curriculum_progress", None), dict):
        out["curriculum_progress"] = job["curriculum_progress"]
    if no_rand_det is not None:
        out["no_rand_det"] = no_rand_det
    if no_rand_sto is not None:
        out["no_rand_sto"] = no_rand_sto
    return out


def _async_eval_worker_main(
    request_queue: "mp.Queue[Optional[dict[str, Any]]]",
    result_queue: "mp.Queue[dict[str, Any]]",
    cfg: dict[str, Any],
) -> None:
    while True:
        job = request_queue.get()
        if job is None:
            break
        started = time.time()
        try:
            result = _evaluate_snapshot_job(job=job, cfg=cfg)
            result["elapsed_sec"] = float(time.time() - started)
            result_queue.put(result)
        except Exception as exc:
            result_queue.put(
                {
                    "step": int(job.get("step", -1)),
                    "model_path": job.get("model_path"),
                    "vecnorm_path": job.get("vecnorm_path"),
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )


def _evaluate_snapshot_job_payload(payload: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    """
    Pool-safe wrapper for parallel finalization after training end.
    """
    job, cfg = payload
    started = time.time()
    try:
        result = _evaluate_snapshot_job(job=job, cfg=cfg)
        result["elapsed_sec"] = float(time.time() - started)
        return result
    except Exception as exc:
        return {
            "step": int(job.get("step", -1)),
            "model_path": job.get("model_path"),
            "vecnorm_path": job.get("vecnorm_path"),
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }


class LogStdControlCallback(BaseCallback):
    """
    Runtime policy controls:
    - optional log_std initialization
    - optional log_std clamp
    - optional log_std freezing after N timesteps
    - optional linear ent_coef schedule (ent_coef -> ent_coef_final)
    """

    def __init__(
        self,
        *,
        total_timesteps: int,
        log_std_init: Optional[float] = None,
        log_std_min: Optional[float] = None,
        log_std_max: Optional[float] = None,
        freeze_log_std_after: int = 0,
        ent_coef_init: float = 0.0,
        ent_coef_final: Optional[float] = None,
    ):
        super().__init__(verbose=0)
        self.total_timesteps = int(max(1, total_timesteps))
        self.log_std_init = log_std_init
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.freeze_log_std_after = int(max(0, freeze_log_std_after))
        self.ent_coef_init = float(ent_coef_init)
        self.ent_coef_final = ent_coef_final
        self._log_std_frozen = False
        self._has_log_std = False

    def _get_log_std_param(self) -> Optional[th.nn.Parameter]:
        pol = getattr(self.model, "policy", None)
        if pol is None:
            return None
        log_std = getattr(pol, "log_std", None)
        if isinstance(log_std, th.nn.Parameter):
            return log_std
        return None

    def _set_log_std_init(self) -> None:
        if self.log_std_init is None:
            return
        log_std = self._get_log_std_param()
        if log_std is None:
            return
        with th.no_grad():
            log_std.fill_(float(self.log_std_init))

    def _clamp_log_std(self) -> None:
        if self.log_std_min is None and self.log_std_max is None:
            return
        log_std = self._get_log_std_param()
        if log_std is None:
            return
        self._has_log_std = True
        lo = float(self.log_std_min) if self.log_std_min is not None else -float("inf")
        hi = float(self.log_std_max) if self.log_std_max is not None else float("inf")
        with th.no_grad():
            log_std.clamp_(min=lo, max=hi)

    def _maybe_freeze_log_std(self) -> None:
        if self._log_std_frozen:
            return
        if self.freeze_log_std_after <= 0:
            return
        if int(self.num_timesteps) < self.freeze_log_std_after:
            return
        log_std = self._get_log_std_param()
        if log_std is None:
            return
        log_std.requires_grad_(False)
        self._log_std_frozen = True
        print(f"[INFO] log_std frozen at step={int(self.num_timesteps)}")

    def _update_ent_coef(self) -> None:
        if self.ent_coef_final is None:
            return
        frac = float(np.clip(self.num_timesteps / float(self.total_timesteps), 0.0, 1.0))
        val = float(self.ent_coef_init + (float(self.ent_coef_final) - self.ent_coef_init) * frac)
        self.model.ent_coef = val
        self.logger.record("train/ent_coef_runtime", val)

    def _record_log_std(self) -> None:
        log_std = self._get_log_std_param()
        if log_std is None:
            return
        arr = log_std.detach().cpu().numpy()
        self.logger.record("train/log_std_mean_runtime", float(np.mean(arr)))
        self.logger.record("train/log_std_min_runtime", float(np.min(arr)))
        self.logger.record("train/log_std_max_runtime", float(np.max(arr)))
        self.logger.record("train/log_std_frozen", 1.0 if self._log_std_frozen else 0.0)

    def _on_training_start(self) -> None:
        self._set_log_std_init()
        self._clamp_log_std()
        self._update_ent_coef()
        self._maybe_freeze_log_std()
        self._record_log_std()

    def _on_rollout_end(self) -> None:
        self._update_ent_coef()
        self._clamp_log_std()
        self._maybe_freeze_log_std()
        self._record_log_std()

    def _on_step(self) -> bool:
        self._maybe_freeze_log_std()
        return True


class SuccessRateCurriculumCallback(BaseCallback):
    """
    Success-rate driven curriculum over randomization radii.
    - Uses rollout episode success flags (`info["is_success"]`) as feedback.
    - Adjusts obstacles/goals/mocaps radii together with smoothed logistic step:
        sigma(z, s) = 1 / (1 + exp(-z / s))
        delta(sr)   = -r_step + r_step*sigma(sr-sr_low, s) + r_step*sigma(sr-sr_high, s)
    """

    def __init__(
        self,
        *,
        update_every_episodes: int = 200,
        r_init: float = 0.0,
        r_step: float = 0.02,
        sr_high: float = 0.85,
        sr_low: float = 0.15,
        smooth_width: float = 0.03,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=0)
        self.update_every_episodes = int(max(1, update_every_episodes))
        self.r_init = float(max(0.0, r_init))
        self.r_step = float(max(0.0, r_step))
        self.sr_high = float(sr_high)
        self.sr_low = float(sr_low)
        self.smooth_width = float(max(1e-9, smooth_width))
        self.verbose_flag = int(verbose)

        self._episodes_window = 0
        self._success_window = 0
        self._episodes_total = 0
        self._success_total = 0
        self._recent_success: deque[float] = deque(maxlen=max(10, self.update_every_episodes))

        self._obs_r_current: Optional[float] = None
        self._obs_r_max: Optional[float] = None
        self._goals_r_current: Optional[float] = None
        self._goals_r_max: Optional[float] = None
        self._mocaps_r_current: Optional[float] = None
        self._mocaps_r_max: Optional[float] = None

    @staticmethod
    def _sigmoid_stable(z: float, s: float) -> float:
        # Clip input to avoid exp overflow for extreme success-rate gaps.
        x = float(z) / float(max(1e-12, s))
        x = float(np.clip(x, -60.0, 60.0))
        return float(1.0 / (1.0 + np.exp(-x)))

    def _init_radius_group(
        self,
        *,
        get_method: str,
        set_method: str,
    ) -> tuple[Optional[float], Optional[float]]:
        try:
            info = self.training_env.env_method(get_method)
        except Exception:
            return None, None
        if not info:
            return None, None
        first = info[0]
        if not (isinstance(first, tuple) and len(first) >= 2):
            return None, None
        r_list = first[0] if isinstance(first[0], list) else []
        r_max_list = first[1] if isinstance(first[1], list) else []
        if len(r_max_list) == 0:
            return None, None
        max_global = float(min(float(x) for x in r_max_list))
        init_r = float(min(max_global, self.r_init))
        try:
            self.training_env.env_method(set_method, init_r)
        except Exception:
            pass
        return init_r, max_global

    def get_current_radii(self) -> dict[str, Optional[float]]:
        return {
            "obstacle_random_radius": None if self._obs_r_current is None else float(self._obs_r_current),
            "goals_random_radius": None if self._goals_r_current is None else float(self._goals_r_current),
            "mocaps_random_radius": None if self._mocaps_r_current is None else float(self._mocaps_r_current),
        }

    def get_radius_progress(self) -> dict[str, Optional[float]]:
        """
        Export normalized curriculum coverage (rho = current_r / r_max) for each group.
        rho_min is the conservative progress indicator across obstacle/goals/mocap groups.
        """
        def _rho(current: Optional[float], r_max: Optional[float]) -> Optional[float]:
            if current is None or r_max is None:
                return None
            if float(r_max) <= 1e-12:
                return None
            return float(np.clip(float(current) / float(r_max), 0.0, 1.0))

        rho_obs = _rho(self._obs_r_current, self._obs_r_max)
        rho_goals = _rho(self._goals_r_current, self._goals_r_max)
        rho_mocaps = _rho(self._mocaps_r_current, self._mocaps_r_max)
        rho_vals = [v for v in (rho_obs, rho_goals, rho_mocaps) if v is not None]
        rho_min = float(min(rho_vals)) if len(rho_vals) > 0 else None
        return {
            "obs_r_current": None if self._obs_r_current is None else float(self._obs_r_current),
            "obs_r_max": None if self._obs_r_max is None else float(self._obs_r_max),
            "rho_obs": rho_obs,
            "goals_r_current": None if self._goals_r_current is None else float(self._goals_r_current),
            "goals_r_max": None if self._goals_r_max is None else float(self._goals_r_max),
            "rho_goals": rho_goals,
            "mocaps_r_current": None if self._mocaps_r_current is None else float(self._mocaps_r_current),
            "mocaps_r_max": None if self._mocaps_r_max is None else float(self._mocaps_r_max),
            "rho_mocaps": rho_mocaps,
            "rho_min": rho_min,
        }

    def get_recent_success(self) -> Optional[float]:
        if len(self._recent_success) == 0:
            return None
        return float(np.mean(self._recent_success))

    def _on_training_start(self) -> None:
        self._episodes_window = 0
        self._success_window = 0
        self._episodes_total = 0
        self._success_total = 0
        self._recent_success.clear()

        self._obs_r_current, self._obs_r_max = self._init_radius_group(
            get_method="get_obstacle_random_radius_info",
            set_method="set_obstacle_random_radius",
        )
        self._goals_r_current, self._goals_r_max = self._init_radius_group(
            get_method="get_goals_random_radius_info",
            set_method="set_goals_random_radius",
        )
        self._mocaps_r_current, self._mocaps_r_max = self._init_radius_group(
            get_method="get_mocaps_random_radius_info",
            set_method="set_mocaps_random_radius",
        )

        if self.verbose_flag >= 1:
            print(
                "[CURRICULUM] initialized: "
                f"obs_r={self._obs_r_current}, goals_r={self._goals_r_current}, mocaps_r={self._mocaps_r_current}"
            )

    def _apply_radius_update(
        self,
        *,
        current: Optional[float],
        r_max: Optional[float],
        delta: float,
        set_method: str,
    ) -> Optional[float]:
        if current is None:
            return None
        new_r = float(current + delta)
        if r_max is not None:
            new_r = float(min(max(0.0, new_r), float(r_max)))
        else:
            new_r = float(max(0.0, new_r))
        if abs(new_r - float(current)) <= 1e-12:
            return float(current)
        try:
            self.training_env.env_method(set_method, float(new_r))
        except Exception:
            return float(current)
        return float(new_r)

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")
        if dones is None or infos is None:
            return True

        for done, info in zip(dones, infos):
            if not done:
                continue
            info_d = info if isinstance(info, dict) else {}
            is_success = bool(info_d.get("is_success", False))

            self._episodes_window += 1
            self._episodes_total += 1
            if is_success:
                self._success_window += 1
                self._success_total += 1
            self._recent_success.append(1.0 if is_success else 0.0)

            if self._episodes_window < self.update_every_episodes:
                continue

            sr = float(self._success_window) / float(max(1, self._episodes_window))
            sigma_low = self._sigmoid_stable(float(sr - self.sr_low), self.smooth_width)
            sigma_high = self._sigmoid_stable(float(sr - self.sr_high), self.smooth_width)
            delta = float(-self.r_step + self.r_step * sigma_low + self.r_step * sigma_high)
            if delta > 1e-9:
                reason = "increase"
            elif delta < -1e-9:
                reason = "decrease"
            else:
                reason = "keep"

            self._obs_r_current = self._apply_radius_update(
                current=self._obs_r_current,
                r_max=self._obs_r_max,
                delta=delta,
                set_method="set_obstacle_random_radius",
            )
            self._goals_r_current = self._apply_radius_update(
                current=self._goals_r_current,
                r_max=self._goals_r_max,
                delta=delta,
                set_method="set_goals_random_radius",
            )
            self._mocaps_r_current = self._apply_radius_update(
                current=self._mocaps_r_current,
                r_max=self._mocaps_r_max,
                delta=delta,
                set_method="set_mocaps_random_radius",
            )

            self.logger.record("rollout/curriculum_success_rate_window", float(sr))
            self.logger.record("rollout/curriculum_delta", float(delta))
            self.logger.record("rollout/curriculum_delta_smooth", float(delta))
            self.logger.record("rollout/curriculum_sigma_low", float(sigma_low))
            self.logger.record("rollout/curriculum_sigma_high", float(sigma_high))
            if self._obs_r_current is not None:
                self.logger.record("rollout/curriculum_obstacle_radius", float(self._obs_r_current))
            if self._goals_r_current is not None:
                self.logger.record("rollout/curriculum_goals_radius", float(self._goals_r_current))
            if self._mocaps_r_current is not None:
                self.logger.record("rollout/curriculum_mocaps_radius", float(self._mocaps_r_current))

            if self.verbose_flag >= 1:
                print(
                    "[CURRICULUM] "
                    f"episodes={self._episodes_total}, window_sr={sr:.3f}, action={reason}, "
                    f"delta={delta:.6f}, sigma_low={sigma_low:.4f}, sigma_high={sigma_high:.4f}, "
                    f"obs_r={self._obs_r_current}, goals_r={self._goals_r_current}, mocaps_r={self._mocaps_r_current}"
                )

            self._episodes_window = 0
            self._success_window = 0

        if self._episodes_total > 0:
            sr_total = float(self._success_total) / float(self._episodes_total)
            self.logger.record("rollout/curriculum_success_rate_total", float(sr_total))
        if len(self._recent_success) > 0:
            self.logger.record("rollout/curriculum_success_rate_recent", float(np.mean(self._recent_success)))
            self.logger.record("rollout/curriculum_success_window_size", float(len(self._recent_success)))

        return True


class PeriodicCheckpointCallback(BaseCallback):
    """
    Save periodic checkpoints by timesteps.
    - Always saves model zip.
    - Saves VecNormalize statistics when available.
    - Optionally keeps only the last N checkpoints.
    """

    def __init__(
        self,
        *,
        checkpoint_freq: int,
        checkpoint_dir: str,
        checkpoint_prefix: str = "ppo_ckpt",
        checkpoint_keep_last: int = 0,
    ):
        super().__init__(verbose=0)
        self.checkpoint_freq = int(max(1, checkpoint_freq))
        self.checkpoint_dir = os.path.expanduser(checkpoint_dir)
        prefix = str(checkpoint_prefix).strip()
        self.checkpoint_prefix = prefix if prefix else "ppo_ckpt"
        self.checkpoint_keep_last = int(max(0, checkpoint_keep_last))
        self._next_save_step = self.checkpoint_freq
        self._saved_bases: list[str] = []

    def _on_training_start(self) -> None:
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def _checkpoint_base(self, step: int) -> str:
        return os.path.join(self.checkpoint_dir, f"{self.checkpoint_prefix}_step_{int(step)}")

    def _save_checkpoint(self, step: int) -> None:
        base = self._checkpoint_base(step)
        self.model.save(base)
        vecnorm = self.model.get_vec_normalize_env()
        if isinstance(vecnorm, VecNormalize):
            vecnorm.save(f"{base}.vecnorm.pkl")
        self._saved_bases.append(base)
        self.logger.record("train/last_checkpoint_step", float(step))
        print(f"[CKPT] saved checkpoint at step={step}: {base}.zip")

    def _prune_old(self) -> None:
        if self.checkpoint_keep_last <= 0:
            return
        while len(self._saved_bases) > self.checkpoint_keep_last:
            base = self._saved_bases.pop(0)
            for path in (f"{base}.zip", f"{base}.vecnorm.pkl"):
                if os.path.isfile(path):
                    try:
                        os.remove(path)
                    except Exception:
                        pass

    def _on_step(self) -> bool:
        cur = int(self.num_timesteps)
        if cur < self._next_save_step:
            return True
        while cur >= self._next_save_step:
            step_to_save = int(self._next_save_step)
            self._save_checkpoint(step_to_save)
            self._next_save_step += self.checkpoint_freq
            self._prune_old()
        return True


class DeterministicEvalCallback(BaseCallback):
    """
    Periodically evaluate deterministic/stochastic success rates on a single env.
    Saves best checkpoint by:
    - legacy deterministic criterion when curriculum is disabled
    - curriculum-aware criterion when curriculum is enabled
    Supports early stopping by deterministic success target.
    """

    def __init__(
        self,
        *,
        outdir: str,
        xml_path: str,
        eval_freq: int,
        eval_episodes_det: int,
        eval_episodes_sto: int,
        eval_n_envs: int,
        eval_seed: int,
        frame_skip: int,
        action_scale: float,
        max_steps: int,
        max_substep_delta_scalar: float,
        randomize_goals: bool,
        randomize_obstacles: bool,
        randomize_mocap_init: bool,
        align_rope_on_reset: bool,
        rope_rect_terminate: bool,
        mocap_contact_terminate: bool,
        obs_include_mocap_abs: bool,
        obs_include_mocap_kin: bool,
        obs_delta_clip: float,
        mocap_collision_penalty: float,
        proximity_penalty_weight: float,
        proximity_threshold: float,
        success_thresh: float,
        side_consistency_check: bool,
        side_consistency_penalty: float,
        side_consistency_expand: float,
        side_consistency_terminate: bool,
        action_smoothing: bool,
        action_smoothing_alpha: float,
        stagnation_penalty_enable: bool,
        stagnation_progress_eps: float,
        stagnation_mocap_disp_eps: float,
        stagnation_warmup_steps: int,
        stagnation_penalty_slope: float,
        stagnation_penalty_max: float,
        progress_metric: str,
        distance_metric: str,
        distance_worst_alpha: float,
        near_success_closeness_mode: str,
        near_success_require_both: bool,
        near_success_once: bool,
        imbalance_penalty_weight: float,
        reset_settle_steps: int,
        max_reset_tries: int,
        reset_interp_steps: int,
        eval_randomization_mode: str,
        curriculum_callback: Optional[SuccessRateCurriculumCallback],
        target_det_success: Optional[float],
        target_det_consecutive: int,
        degradation_monitor_enable: bool,
        degradation_patience: int,
        degradation_distance_worse_ratio: float,
        degradation_no_improve_limit: int,
        degradation_skipped_alert_threshold: int,
        gate_require_no_rand: bool,
        gate_no_rand_episodes_det: int,
        gate_no_rand_episodes_sto: int,
    ):
        super().__init__(verbose=0)
        self.outdir = os.path.expanduser(outdir)
        self.xml_path = xml_path
        self.eval_freq = int(max(1, eval_freq))
        self.eval_episodes_det = int(max(0, eval_episodes_det))
        self.eval_episodes_sto = int(max(0, eval_episodes_sto))
        self.eval_n_envs = int(max(1, eval_n_envs))
        self.eval_seed = int(eval_seed)
        self.frame_skip = int(frame_skip)
        self.action_scale = float(action_scale)
        self.max_steps = int(max_steps)
        self.max_substep_delta_scalar = float(max_substep_delta_scalar)
        self.randomize_goals = bool(randomize_goals)
        self.randomize_obstacles = bool(randomize_obstacles)
        self.randomize_mocap_init = bool(randomize_mocap_init)
        self.align_rope_on_reset = bool(align_rope_on_reset)
        self.rope_rect_terminate = bool(rope_rect_terminate)
        self.mocap_contact_terminate = bool(mocap_contact_terminate)
        self.obs_include_mocap_abs = bool(obs_include_mocap_abs)
        self.obs_include_mocap_kin = bool(obs_include_mocap_kin)
        self.obs_delta_clip = float(obs_delta_clip)
        self.mocap_collision_penalty = float(mocap_collision_penalty)
        self.proximity_penalty_weight = float(proximity_penalty_weight)
        self.proximity_threshold = float(proximity_threshold)
        self.success_thresh = float(success_thresh)
        self.side_consistency_check = bool(side_consistency_check)
        self.side_consistency_penalty = float(side_consistency_penalty)
        self.side_consistency_expand = float(side_consistency_expand)
        self.side_consistency_terminate = bool(side_consistency_terminate)
        self.action_smoothing = bool(action_smoothing)
        self.action_smoothing_alpha = float(action_smoothing_alpha)
        self.stagnation_penalty_enable = bool(stagnation_penalty_enable)
        self.stagnation_progress_eps = float(stagnation_progress_eps)
        self.stagnation_mocap_disp_eps = float(stagnation_mocap_disp_eps)
        self.stagnation_warmup_steps = int(stagnation_warmup_steps)
        self.stagnation_penalty_slope = float(stagnation_penalty_slope)
        self.stagnation_penalty_max = float(stagnation_penalty_max)
        self.progress_metric = str(progress_metric)
        self.distance_metric = str(distance_metric)
        self.distance_worst_alpha = float(distance_worst_alpha)
        self.near_success_closeness_mode = str(near_success_closeness_mode)
        self.near_success_require_both = bool(near_success_require_both)
        self.near_success_once = bool(near_success_once)
        self.imbalance_penalty_weight = float(imbalance_penalty_weight)
        self.reset_settle_steps = int(max(0, reset_settle_steps))
        self.max_reset_tries = int(max(10, max_reset_tries))
        self.reset_interp_steps = int(max(1, reset_interp_steps))
        self.eval_randomization_mode = str(eval_randomization_mode).strip().lower()
        self.curriculum_callback = curriculum_callback
        self.target_det_success = target_det_success
        self.target_det_consecutive = int(max(1, target_det_consecutive))
        self.degradation_monitor_enable = bool(degradation_monitor_enable)
        self.degradation_patience = int(max(1, degradation_patience))
        self.degradation_distance_worse_ratio = float(max(0.0, degradation_distance_worse_ratio))
        self.degradation_no_improve_limit = int(max(1, degradation_no_improve_limit))
        self.degradation_skipped_alert_threshold = int(max(1, degradation_skipped_alert_threshold))
        self.gate_require_no_rand = bool(gate_require_no_rand)
        self.gate_no_rand_episodes_det = int(max(0, gate_no_rand_episodes_det))
        self.gate_no_rand_episodes_sto = int(max(0, gate_no_rand_episodes_sto))

        self._next_eval_step = self.eval_freq
        self._best_det_success = -1.0
        self._best_det_score: Optional[tuple[float, float, float, float]] = None
        self._curriculum_best_select = bool(self.curriculum_callback is not None)
        self._best_model_score: Optional[tuple[float, ...]] = None
        self._target_hits = 0
        self._history: list[dict[str, Any]] = []
        self._latest_eval_event: Optional[dict[str, Any]] = None
        self._latest_eval_step: int = -1
        self._event_seq: int = 0
        self._event_stream: list[dict[str, Any]] = []
        self._eval_venv: Optional[VecEnv] = None
        self._degradation_worse_streak = 0
        self._degradation_no_improve_streak = 0
        self._degradation_alerts: list[dict[str, Any]] = []
        self._last_skip_alert_total = 0
        self._eval_randomize_goals = bool(self.randomize_goals)
        self._eval_randomize_obstacles = bool(self.randomize_obstacles)
        self._eval_randomize_mocap_init = bool(self.randomize_mocap_init)
        self._eval_obstacle_radius: Optional[float] = None
        self._eval_goals_radius: Optional[float] = None
        self._eval_mocaps_radius: Optional[float] = None
        self._eval_signature: Optional[tuple[Any, ...]] = None

    def _capture_eval_distribution_state(self) -> dict[str, Any]:
        return {
            "randomize_goals": bool(self._eval_randomize_goals),
            "randomize_obstacles": bool(self._eval_randomize_obstacles),
            "randomize_mocap_init": bool(self._eval_randomize_mocap_init),
            "obstacle_radius": None if self._eval_obstacle_radius is None else float(self._eval_obstacle_radius),
            "goals_radius": None if self._eval_goals_radius is None else float(self._eval_goals_radius),
            "mocaps_radius": None if self._eval_mocaps_radius is None else float(self._eval_mocaps_radius),
        }

    def _apply_eval_distribution(
        self,
        *,
        randomize_goals: bool,
        randomize_obstacles: bool,
        randomize_mocap_init: bool,
        obstacle_radius: Optional[float],
        goals_radius: Optional[float],
        mocaps_radius: Optional[float],
    ) -> None:
        signature = (
            bool(randomize_goals),
            bool(randomize_obstacles),
            bool(randomize_mocap_init),
            None if obstacle_radius is None else float(obstacle_radius),
            None if goals_radius is None else float(goals_radius),
            None if mocaps_radius is None else float(mocaps_radius),
        )
        changed = signature != self._eval_signature

        self._eval_randomize_goals = bool(randomize_goals)
        self._eval_randomize_obstacles = bool(randomize_obstacles)
        self._eval_randomize_mocap_init = bool(randomize_mocap_init)
        self._eval_obstacle_radius = None if obstacle_radius is None else float(obstacle_radius)
        self._eval_goals_radius = None if goals_radius is None else float(goals_radius)
        self._eval_mocaps_radius = None if mocaps_radius is None else float(mocaps_radius)
        self._eval_signature = signature

        if changed and self._eval_venv is not None and self.eval_n_envs > 1:
            try:
                self._eval_venv.close()
            except Exception:
                pass
            self._eval_venv = None

    def _refresh_eval_distribution(self) -> None:
        mode = self.eval_randomization_mode
        if mode not in {"full_range", "deterministic", "follow_curriculum"}:
            mode = "full_range"

        randomize_goals = bool(self.randomize_goals)
        randomize_obstacles = bool(self.randomize_obstacles)
        randomize_mocap_init = bool(self.randomize_mocap_init)
        obstacle_radius: Optional[float] = None
        goals_radius: Optional[float] = None
        mocaps_radius: Optional[float] = None

        if mode == "deterministic":
            randomize_goals = False
            randomize_obstacles = False
            randomize_mocap_init = False
        elif mode == "follow_curriculum":
            cb = self.curriculum_callback
            if cb is not None:
                radii = cb.get_current_radii()
                obstacle_radius = radii.get("obstacle_random_radius", None)
                goals_radius = radii.get("goals_random_radius", None)
                mocaps_radius = radii.get("mocaps_random_radius", None)

        self._apply_eval_distribution(
            randomize_goals=bool(randomize_goals),
            randomize_obstacles=bool(randomize_obstacles),
            randomize_mocap_init=bool(randomize_mocap_init),
            obstacle_radius=obstacle_radius,
            goals_radius=goals_radius,
            mocaps_radius=mocaps_radius,
        )

    def _current_eval_job_overrides(self) -> dict[str, Any]:
        return {
            "randomize_goals": bool(self._eval_randomize_goals),
            "randomize_obstacles": bool(self._eval_randomize_obstacles),
            "randomize_mocap_init": bool(self._eval_randomize_mocap_init),
            "obstacle_random_radius": self._eval_obstacle_radius,
            "goals_random_radius": self._eval_goals_radius,
            "mocaps_random_radius": self._eval_mocaps_radius,
        }

    def _current_eval_distribution_payload(self) -> dict[str, Any]:
        return {
            "randomize_goals": bool(self._eval_randomize_goals),
            "randomize_obstacles": bool(self._eval_randomize_obstacles),
            "randomize_mocap_init": bool(self._eval_randomize_mocap_init),
            "obstacle_random_radius": None if self._eval_obstacle_radius is None else float(self._eval_obstacle_radius),
            "goals_random_radius": None if self._eval_goals_radius is None else float(self._eval_goals_radius),
            "mocaps_random_radius": None if self._eval_mocaps_radius is None else float(self._eval_mocaps_radius),
        }

    def _run_no_rand_probe(self) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
        if not self.gate_require_no_rand:
            return None, None

        det_eps = int(self.gate_no_rand_episodes_det)
        sto_eps = int(self.gate_no_rand_episodes_sto)
        if det_eps <= 0 and sto_eps <= 0:
            return None, None

        saved = self._capture_eval_distribution_state()
        try:
            self._apply_eval_distribution(
                randomize_goals=False,
                randomize_obstacles=False,
                randomize_mocap_init=False,
                obstacle_radius=None,
                goals_radius=None,
                mocaps_radius=None,
            )
            det_summary = self._evaluate_mode(deterministic=True, episodes=det_eps, seed_offset=2000000) if det_eps > 0 else None
            sto_summary = self._evaluate_mode(deterministic=False, episodes=sto_eps, seed_offset=2100000) if sto_eps > 0 else None
            return det_summary, sto_summary
        finally:
            self._apply_eval_distribution(
                randomize_goals=bool(saved["randomize_goals"]),
                randomize_obstacles=bool(saved["randomize_obstacles"]),
                randomize_mocap_init=bool(saved["randomize_mocap_init"]),
                obstacle_radius=saved["obstacle_radius"],
                goals_radius=saved["goals_radius"],
                mocaps_radius=saved["mocaps_radius"],
            )

    def get_latest_eval_event(self) -> Optional[dict[str, Any]]:
        return self._latest_eval_event

    def get_eval_events_since(self, last_event_id: int) -> list[dict[str, Any]]:
        """
        Return all eval events with internal event_id > last_event_id.
        Events are sorted by (step, _event_id) to provide model-step order.
        """
        cursor = int(last_event_id)
        out: list[dict[str, Any]] = []
        for event in self._event_stream:
            eid = int(event.get("_event_id", -1))
            if eid > cursor:
                out.append(dict(event))
        out.sort(key=lambda e: (int(e.get("step", -1)), int(e.get("_event_id", -1))))
        return out

    def _publish_eval_event(self, event: dict[str, Any]) -> None:
        """
        Publish one eval event to:
        - eval_history (backward compatible payload)
        - latest event snapshot
        - internal event stream with monotonic _event_id
        """
        event_clean = dict(event)
        self._history.append(event_clean)

        self._event_seq += 1
        event_stream_item = dict(event_clean)
        event_stream_item["_event_id"] = int(self._event_seq)
        self._event_stream.append(event_stream_item)

        self._latest_eval_event = event_stream_item
        self._latest_eval_step = int(event_clean.get("step", -1))

    def _history_for_dump(self) -> list[dict[str, Any]]:
        """
        Return eval history sorted by model step to make downstream analysis
        independent from async completion order.
        """
        indexed = list(enumerate(self._history))
        indexed.sort(
            key=lambda pair: (
                int(pair[1].get("step", -1)),
                int(pair[1].get("_event_id", -1)),
                int(pair[0]),
            )
        )
        return [dict(event) for _, event in indexed]

    def _write_history(self) -> None:
        history_path = os.path.join(self.outdir, "eval_history.json")
        payload = self._history_for_dump()
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)

    def _create_eval_env(self) -> RopeMocapAvoidEnv:
        goal_mode = "xml" if self._eval_randomize_goals else "fixed"
        deterministic_reset = not (self._eval_randomize_goals or self._eval_randomize_obstacles or self._eval_randomize_mocap_init)
        env = RopeMocapAvoidEnv(
            self.xml_path,
            frame_skip=self.frame_skip,
            action_scale=self.action_scale,
            max_steps=self.max_steps,
            max_substep_delta=self.max_substep_delta_scalar,
            randomize_goals=self._eval_randomize_goals,
            randomize_obstacles=self._eval_randomize_obstacles,
            randomize_mocap_init=self._eval_randomize_mocap_init,
            align_rope_on_reset=self.align_rope_on_reset,
            goal_mode=goal_mode,
            deterministic_reset=deterministic_reset,
            rope_rect_terminate=self.rope_rect_terminate,
            mocap_contact_terminate=self.mocap_contact_terminate,
            obs_include_mocap_abs=self.obs_include_mocap_abs,
            obs_include_mocap_kin=self.obs_include_mocap_kin,
            obs_delta_clip=self.obs_delta_clip,
            mocap_collision_penalty=self.mocap_collision_penalty,
            proximity_penalty_weight=self.proximity_penalty_weight,
            proximity_threshold=self.proximity_threshold,
            success_thresh=self.success_thresh,
            side_consistency_check=self.side_consistency_check,
            side_consistency_penalty=self.side_consistency_penalty,
            side_consistency_expand=self.side_consistency_expand,
            side_consistency_terminate=self.side_consistency_terminate,
            action_smoothing=self.action_smoothing,
            action_smoothing_alpha=self.action_smoothing_alpha,
            stagnation_penalty_enable=self.stagnation_penalty_enable,
            stagnation_progress_eps=self.stagnation_progress_eps,
            stagnation_mocap_disp_eps=self.stagnation_mocap_disp_eps,
            stagnation_warmup_steps=self.stagnation_warmup_steps,
            stagnation_penalty_slope=self.stagnation_penalty_slope,
            stagnation_penalty_max=self.stagnation_penalty_max,
            progress_metric=self.progress_metric,
            distance_metric=self.distance_metric,
            distance_worst_alpha=self.distance_worst_alpha,
            near_success_closeness_mode=self.near_success_closeness_mode,
            near_success_require_both=self.near_success_require_both,
            near_success_once=self.near_success_once,
            imbalance_penalty_weight=self.imbalance_penalty_weight,
            reset_settle_steps=self.reset_settle_steps,
            max_reset_tries=self.max_reset_tries,
            reset_interp_steps=self.reset_interp_steps,
        )
        if self._eval_obstacle_radius is not None:
            try:
                env.set_obstacle_random_radius(float(self._eval_obstacle_radius))
            except Exception:
                pass
        if self._eval_goals_radius is not None:
            try:
                env.set_goals_random_radius(float(self._eval_goals_radius))
            except Exception:
                pass
        if self._eval_mocaps_radius is not None:
            try:
                env.set_mocaps_random_radius(float(self._eval_mocaps_radius))
            except Exception:
                pass
        return env

    def _create_eval_env_fn(self, rank: int) -> Callable[[], Monitor]:
        def _init() -> Monitor:
            goal_mode = "xml" if self._eval_randomize_goals else "fixed"
            deterministic_reset = not (self._eval_randomize_goals or self._eval_randomize_obstacles or self._eval_randomize_mocap_init)
            env = RopeMocapAvoidEnv(
                self.xml_path,
                frame_skip=self.frame_skip,
                action_scale=self.action_scale,
                max_steps=self.max_steps,
                max_substep_delta=self.max_substep_delta_scalar,
                randomize_goals=self._eval_randomize_goals,
                randomize_obstacles=self._eval_randomize_obstacles,
                randomize_mocap_init=self._eval_randomize_mocap_init,
                align_rope_on_reset=self.align_rope_on_reset,
                goal_mode=goal_mode,
                deterministic_reset=deterministic_reset,
                rope_rect_terminate=self.rope_rect_terminate,
                mocap_contact_terminate=self.mocap_contact_terminate,
                obs_include_mocap_abs=self.obs_include_mocap_abs,
                obs_include_mocap_kin=self.obs_include_mocap_kin,
                obs_delta_clip=self.obs_delta_clip,
                mocap_collision_penalty=self.mocap_collision_penalty,
                proximity_penalty_weight=self.proximity_penalty_weight,
                proximity_threshold=self.proximity_threshold,
                success_thresh=self.success_thresh,
                side_consistency_check=self.side_consistency_check,
                side_consistency_penalty=self.side_consistency_penalty,
                side_consistency_expand=self.side_consistency_expand,
                side_consistency_terminate=self.side_consistency_terminate,
                action_smoothing=self.action_smoothing,
                action_smoothing_alpha=self.action_smoothing_alpha,
                stagnation_penalty_enable=self.stagnation_penalty_enable,
                stagnation_progress_eps=self.stagnation_progress_eps,
                stagnation_mocap_disp_eps=self.stagnation_mocap_disp_eps,
                stagnation_warmup_steps=self.stagnation_warmup_steps,
                stagnation_penalty_slope=self.stagnation_penalty_slope,
                stagnation_penalty_max=self.stagnation_penalty_max,
                progress_metric=self.progress_metric,
                distance_metric=self.distance_metric,
                distance_worst_alpha=self.distance_worst_alpha,
                near_success_closeness_mode=self.near_success_closeness_mode,
                near_success_require_both=self.near_success_require_both,
                near_success_once=self.near_success_once,
                imbalance_penalty_weight=self.imbalance_penalty_weight,
                reset_settle_steps=self.reset_settle_steps,
                max_reset_tries=self.max_reset_tries,
                reset_interp_steps=self.reset_interp_steps,
            )
            if self._eval_obstacle_radius is not None:
                try:
                    env.set_obstacle_random_radius(float(self._eval_obstacle_radius))
                except Exception:
                    pass
            if self._eval_goals_radius is not None:
                try:
                    env.set_goals_random_radius(float(self._eval_goals_radius))
                except Exception:
                    pass
            if self._eval_mocaps_radius is not None:
                try:
                    env.set_mocaps_random_radius(float(self._eval_mocaps_radius))
                except Exception:
                    pass
            env = Monitor(env)
            try:
                env.reset(seed=int(self.eval_seed + rank))
            except TypeError:
                try:
                    env.seed(int(self.eval_seed + rank))
                except Exception:
                    pass
            return env

        return _init

    def _ensure_eval_venv(self) -> VecEnv:
        if self._eval_venv is not None:
            return self._eval_venv
        env_fns = [
            make_env_fn(
                rank=i,
                seed=self.eval_seed,
                xml_path=self.xml_path,
                frame_skip=self.frame_skip,
                action_scale=self.action_scale,
                max_steps=self.max_steps,
                max_substep_delta_scalar=self.max_substep_delta_scalar,
                randomize_goals=self._eval_randomize_goals,
                randomize_obstacles=self._eval_randomize_obstacles,
                randomize_mocap_init=self._eval_randomize_mocap_init,
                align_rope_on_reset=self.align_rope_on_reset,
                rope_rect_terminate=self.rope_rect_terminate,
                mocap_contact_terminate=self.mocap_contact_terminate,
                obs_include_mocap_abs=self.obs_include_mocap_abs,
                obs_include_mocap_kin=self.obs_include_mocap_kin,
                obs_delta_clip=self.obs_delta_clip,
                mocap_collision_penalty=self.mocap_collision_penalty,
                proximity_penalty_weight=self.proximity_penalty_weight,
                proximity_threshold=self.proximity_threshold,
                success_thresh=self.success_thresh,
                side_consistency_check=self.side_consistency_check,
                side_consistency_penalty=self.side_consistency_penalty,
                side_consistency_expand=self.side_consistency_expand,
                side_consistency_terminate=self.side_consistency_terminate,
                action_smoothing=self.action_smoothing,
                action_smoothing_alpha=self.action_smoothing_alpha,
                stagnation_penalty_enable=self.stagnation_penalty_enable,
                stagnation_progress_eps=self.stagnation_progress_eps,
                stagnation_mocap_disp_eps=self.stagnation_mocap_disp_eps,
                stagnation_warmup_steps=self.stagnation_warmup_steps,
                stagnation_penalty_slope=self.stagnation_penalty_slope,
                stagnation_penalty_max=self.stagnation_penalty_max,
                progress_metric=self.progress_metric,
                distance_metric=self.distance_metric,
                distance_worst_alpha=self.distance_worst_alpha,
                near_success_closeness_mode=self.near_success_closeness_mode,
                near_success_require_both=self.near_success_require_both,
                near_success_once=self.near_success_once,
                imbalance_penalty_weight=self.imbalance_penalty_weight,
                reset_settle_steps=self.reset_settle_steps,
                max_reset_tries=self.max_reset_tries,
                reset_interp_steps=self.reset_interp_steps,
                obstacle_random_radius=self._eval_obstacle_radius,
                goals_random_radius=self._eval_goals_radius,
                mocaps_random_radius=self._eval_mocaps_radius,
            )
            for i in range(self.eval_n_envs)
        ]
        if self.eval_n_envs == 1:
            self._eval_venv = DummyVecEnv(env_fns)
        else:
            self._eval_venv = SubprocVecEnv(env_fns, start_method="spawn")
        return self._eval_venv

    def _evaluate_mode_parallel(self, *, deterministic: bool, episodes: int, seed_offset: int) -> Optional[dict[str, Any]]:
        if episodes <= 0:
            return None

        venv = self._ensure_eval_venv()
        vecnorm = self.model.get_vec_normalize_env()
        vecnorm_training_old = None
        if isinstance(vecnorm, VecNormalize):
            vecnorm_training_old = bool(vecnorm.training)
            vecnorm.training = False

        successes = 0
        ep_lens: list[int] = []
        ep_rets: list[float] = []
        d0_list: list[float] = []
        d1_list: list[float] = []
        running_len = np.zeros(self.eval_n_envs, dtype=np.int64)
        running_ret = np.zeros(self.eval_n_envs, dtype=np.float64)
        done_eps = 0

        try:
            try:
                venv.seed(int(self.eval_seed + seed_offset))
            except Exception:
                pass
            obs_raw = venv.reset()

            while done_eps < episodes:
                obs_pol = np.asarray(obs_raw, dtype=np.float32)
                if isinstance(vecnorm, VecNormalize):
                    obs_pol = vecnorm.normalize_obs(obs_pol)

                action, _ = self.model.predict(obs_pol, deterministic=deterministic)
                obs_raw, rewards, dones, infos = venv.step(action)

                rewards_arr = np.asarray(rewards, dtype=np.float64)
                dones_arr = np.asarray(dones, dtype=bool)
                running_len += 1
                running_ret += rewards_arr

                done_idx = np.where(dones_arr)[0]
                for idx in done_idx:
                    if done_eps >= episodes:
                        break
                    info = infos[idx] if isinstance(infos[idx], dict) else {}
                    ok = _is_success_from_info(info, self.success_thresh)
                    successes += int(ok)
                    ep_lens.append(int(running_len[idx]))
                    ep_rets.append(float(running_ret[idx]))
                    d0_list.append(float(info.get("d0", np.nan)))
                    d1_list.append(float(info.get("d1", np.nan)))
                    running_len[idx] = 0
                    running_ret[idx] = 0.0
                    done_eps += 1
        finally:
            if isinstance(vecnorm, VecNormalize) and vecnorm_training_old is not None:
                vecnorm.training = vecnorm_training_old

        success_rate = float(successes) / float(max(1, episodes))
        return {
            "successes": int(successes),
            "episodes": int(episodes),
            "success_rate": success_rate,
            "mean_ep_len": _safe_nanmean([float(v) for v in ep_lens]),
            "mean_ep_ret": _safe_nanmean(ep_rets),
            "mean_d0": _safe_nanmean(d0_list),
            "mean_d1": _safe_nanmean(d1_list),
        }

    def _on_training_start(self) -> None:
        self._refresh_eval_distribution()
        if self.eval_n_envs > 1:
            self._ensure_eval_venv()

    def _on_training_end(self) -> None:
        if self._eval_venv is not None:
            try:
                self._eval_venv.close()
            except Exception:
                pass
            self._eval_venv = None

    def _evaluate_mode(self, *, deterministic: bool, episodes: int, seed_offset: int) -> Optional[dict[str, Any]]:
        if episodes <= 0:
            return None
        if self.eval_n_envs > 1:
            return self._evaluate_mode_parallel(deterministic=deterministic, episodes=episodes, seed_offset=seed_offset)

        env = self._create_eval_env()
        vecnorm = self.model.get_vec_normalize_env()
        vecnorm_training_old = None
        if isinstance(vecnorm, VecNormalize):
            vecnorm_training_old = bool(vecnorm.training)
            vecnorm.training = False

        successes = 0
        ep_lens: list[int] = []
        ep_rets: list[float] = []
        d0_list: list[float] = []
        d1_list: list[float] = []

        try:
            for ep in range(episodes):
                obs_raw, _ = _single_env_reset(env, seed=self.eval_seed + seed_offset + ep)
                done = False
                ep_len = 0
                ep_ret = 0.0
                last_info: dict[str, Any] = {}

                while not done:
                    obs_pol = _normalize_obs_for_policy(obs_raw, vecnorm if isinstance(vecnorm, VecNormalize) else None)
                    action, _ = self.model.predict(obs_pol, deterministic=deterministic)
                    obs_raw, reward, done, info = _single_env_step(env, action)
                    ep_len += 1
                    ep_ret += float(reward)
                    last_info = info

                ok = _is_success_from_info(last_info, self.success_thresh)
                successes += int(ok)
                ep_lens.append(ep_len)
                ep_rets.append(ep_ret)
                d0_list.append(float(last_info.get("d0", np.nan)))
                d1_list.append(float(last_info.get("d1", np.nan)))
        finally:
            if isinstance(vecnorm, VecNormalize) and vecnorm_training_old is not None:
                vecnorm.training = vecnorm_training_old
            env.close()

        success_rate = float(successes) / float(max(1, episodes))
        return {
            "successes": int(successes),
            "episodes": int(episodes),
            "success_rate": success_rate,
            "mean_ep_len": _safe_nanmean([float(v) for v in ep_lens]),
            "mean_ep_ret": _safe_nanmean(ep_rets),
            "mean_d0": _safe_nanmean(d0_list),
            "mean_d1": _safe_nanmean(d1_list),
        }

    def _best_model_selection(
        self,
        *,
        event: dict[str, Any],
        det_summary: dict[str, Any],
        sto_summary: Optional[dict[str, Any]],
    ) -> tuple[tuple[float, ...], dict[str, Any]]:
        if self._curriculum_best_select:
            score = _curriculum_best_score(event=event, det_summary=det_summary, sto_summary=sto_summary)
            payload = _curriculum_best_criterion_payload(score)
            return score, payload

        score_legacy = _deterministic_best_score(det_summary)
        payload_legacy = dict(_best_criterion_payload(score_legacy))
        payload_legacy["mode"] = "deterministic_legacy"
        return score_legacy, payload_legacy

    def _save_best_det(self, det_summary: dict[str, Any], best_criterion: dict[str, Any]) -> None:
        model_path = os.path.join(self.outdir, "best_det_model")
        vecnorm_path = os.path.join(self.outdir, "best_det_vecnorm.pkl")
        summary_path = os.path.join(self.outdir, "best_det_summary.json")

        self.model.save(model_path)
        vecnorm = self.model.get_vec_normalize_env()
        if isinstance(vecnorm, VecNormalize):
            vecnorm.save(vecnorm_path)
        payload = dict(det_summary)
        payload["best_criterion"] = dict(best_criterion)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)

    def _record_summary(self, prefix: str, summary: dict[str, Any]) -> None:
        self.logger.record(f"{prefix}/success_rate", float(summary["success_rate"]))
        self.logger.record(f"{prefix}/mean_ep_len", float(summary["mean_ep_len"]))
        self.logger.record(f"{prefix}/mean_ep_ret", float(summary["mean_ep_ret"]))
        self.logger.record(f"{prefix}/mean_d0", float(summary["mean_d0"]))
        self.logger.record(f"{prefix}/mean_d1", float(summary["mean_d1"]))

    def _degradation_alerts_path(self) -> str:
        return os.path.join(self.outdir, "degradation_alerts.json")

    def _write_degradation_alerts(self) -> None:
        try:
            with open(self._degradation_alerts_path(), "w", encoding="utf-8") as f:
                json.dump(self._degradation_alerts, f, indent=2, ensure_ascii=False, default=_json_default)
        except Exception:
            pass

    def _emit_degradation_alert(self, alert: dict[str, Any]) -> None:
        self._degradation_alerts.append(alert)
        self.logger.record("eval_det/degradation_alert", 1.0)
        self.logger.record("eval_det/degradation_alert_count", float(len(self._degradation_alerts)))
        reason = str(alert.get("reason", "unknown"))
        step = int(alert.get("step", -1))
        distance_sum = alert.get("distance_sum", None)
        success_rate = alert.get("success_rate", None)
        print(
            f"[ALERT][DEGRADATION] step={step}, reason={reason}, "
            f"success_rate={success_rate}, distance_sum={distance_sum}"
        )
        self._write_degradation_alerts()

    def _evaluate_degradation(
        self,
        *,
        step: int,
        det_summary: dict[str, Any],
        pending_jobs: Optional[int] = None,
        skipped_snapshot_total: Optional[int] = None,
        max_pending: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        if not self.degradation_monitor_enable:
            return []

        alerts: list[dict[str, Any]] = []
        success_rate = _safe_float(det_summary.get("success_rate", None), default=float("-inf"))
        mean_d0 = _safe_float(det_summary.get("mean_d0", None), default=float("inf"))
        mean_d1 = _safe_float(det_summary.get("mean_d1", None), default=float("inf"))
        mean_ep_ret = _safe_float(det_summary.get("mean_ep_ret", None), default=float("-inf"))
        distance_sum = _distance_sum_from_det_summary(det_summary)

        if (not np.isfinite(mean_d0)) or (not np.isfinite(mean_d1)):
            alerts.append(
                {
                    "step": int(step),
                    "reason": "non_finite_distance",
                    "success_rate": float(success_rate),
                    "distance_sum": float(distance_sum),
                    "mean_d0": det_summary.get("mean_d0", None),
                    "mean_d1": det_summary.get("mean_d1", None),
                    "mean_ep_ret": det_summary.get("mean_ep_ret", None),
                }
            )

        if self._best_det_score is not None:
            best_success = float(self._best_det_success)
            best_distance_sum = float("inf")
            if np.isfinite(self._best_det_score[1]):
                best_distance_sum = float(-self._best_det_score[1])

            if (
                np.isfinite(best_distance_sum)
                and (success_rate <= best_success + 1e-12)
                and (distance_sum > best_distance_sum * (1.0 + self.degradation_distance_worse_ratio))
            ):
                self._degradation_worse_streak += 1
            else:
                self._degradation_worse_streak = 0

            if self._degradation_worse_streak >= self.degradation_patience:
                alerts.append(
                    {
                        "step": int(step),
                        "reason": "sustained_worse_than_best",
                        "success_rate": float(success_rate),
                        "distance_sum": float(distance_sum),
                        "best_success_rate": float(best_success),
                        "best_distance_sum": float(best_distance_sum),
                        "worse_streak": int(self._degradation_worse_streak),
                    }
                )
                self._degradation_worse_streak = 0

            det_score = _deterministic_best_score(det_summary)
            if det_score <= self._best_det_score:
                self._degradation_no_improve_streak += 1
            else:
                self._degradation_no_improve_streak = 0

            if self._degradation_no_improve_streak >= self.degradation_no_improve_limit:
                alerts.append(
                    {
                        "step": int(step),
                        "reason": "long_no_improvement",
                        "success_rate": float(success_rate),
                        "distance_sum": float(distance_sum),
                        "mean_ep_ret": float(mean_ep_ret),
                        "no_improve_streak": int(self._degradation_no_improve_streak),
                    }
                )
                self._degradation_no_improve_streak = 0

        if (skipped_snapshot_total is not None) and (max_pending is not None):
            skipped_i = int(max(0, skipped_snapshot_total))
            pending_i = int(max(-1, pending_jobs if pending_jobs is not None else -1))
            max_pending_i = int(max_pending)
            if (
                skipped_i - self._last_skip_alert_total >= self.degradation_skipped_alert_threshold
                and pending_i >= max_pending_i
            ):
                alerts.append(
                    {
                        "step": int(step),
                        "reason": "eval_queue_saturated",
                        "success_rate": float(success_rate),
                        "distance_sum": float(distance_sum),
                        "pending_jobs": int(pending_i),
                        "max_pending": int(max_pending_i),
                        "skipped_snapshot_total": int(skipped_i),
                    }
                )
                self._last_skip_alert_total = skipped_i

        for alert in alerts:
            self._emit_degradation_alert(alert)
        return alerts

    def _on_step(self) -> bool:
        cur = int(self.num_timesteps)
        if cur < self._next_eval_step:
            return True
        self._refresh_eval_distribution()
        self._next_eval_step = cur + self.eval_freq

        print(f"[EVAL] running evaluation at step={cur} ...")
        event: dict[str, Any] = {
            "step": cur,
            "eval_randomization_mode": str(self.eval_randomization_mode),
            "eval_distribution": self._current_eval_distribution_payload(),
        }
        if self.curriculum_callback is not None:
            try:
                event["curriculum_progress"] = self.curriculum_callback.get_radius_progress()
            except Exception:
                pass

        det_summary = self._evaluate_mode(deterministic=True, episodes=self.eval_episodes_det, seed_offset=0)
        sto_summary = self._evaluate_mode(deterministic=False, episodes=self.eval_episodes_sto, seed_offset=100000)

        if det_summary is not None:
            self._record_summary("eval_det", det_summary)
            self.logger.record("eval_det/degradation_alert", 0.0)
            event["det"] = det_summary
            det_rate = float(det_summary["success_rate"])
            alerts = self._evaluate_degradation(step=cur, det_summary=det_summary)
            if alerts:
                event["degradation_alerts"] = alerts
            det_score = _deterministic_best_score(det_summary)
            if self._best_det_score is None or det_score > self._best_det_score:
                self._best_det_score = det_score
                self._best_det_success = float(det_score[0])
            self.logger.record("eval_det/best_success_rate", float(self._best_det_success))

            if self.target_det_success is not None:
                if det_rate >= float(self.target_det_success):
                    self._target_hits += 1
                else:
                    self._target_hits = 0
                self.logger.record("eval_det/target_hits", float(self._target_hits))
                if self._target_hits >= self.target_det_consecutive:
                    print(
                        f"[EVAL] early stop triggered: deterministic success rate >= {self.target_det_success} "
                        f"for {self._target_hits} consecutive evals."
                    )
                    return False

        if sto_summary is not None:
            self._record_summary("eval_sto", sto_summary)
            event["sto"] = sto_summary

        no_rand_det, no_rand_sto = self._run_no_rand_probe()
        if isinstance(no_rand_det, dict):
            self._record_summary("eval_no_rand_det", no_rand_det)
            event["no_rand_det"] = no_rand_det
        if isinstance(no_rand_sto, dict):
            self._record_summary("eval_no_rand_sto", no_rand_sto)
            event["no_rand_sto"] = no_rand_sto

        if det_summary is not None:
            best_model_score, best_criterion = self._best_model_selection(
                event=event,
                det_summary=det_summary,
                sto_summary=sto_summary if isinstance(sto_summary, dict) else None,
            )
            if self._best_model_score is None or best_model_score > self._best_model_score:
                self._best_model_score = best_model_score
                mode = str(best_criterion.get("mode", "deterministic_legacy"))
                if mode == "curriculum_rho":
                    print(
                        f"[EVAL] new best model (curriculum) at step={cur}: "
                        f"hard_ok={best_criterion.get('hard_constraints_passed')}, "
                        f"rho_min={best_criterion.get('rho_min')}, "
                        f"full_min_sr={best_criterion.get('full_range_min_sr')}"
                    )
                else:
                    print(
                        f"[EVAL] new best deterministic summary at step={cur}: "
                        f"success_rate={det_score[0]:.4f}, distance_sum={-det_score[1]:.6f}, "
                        f"mean_ep_ret={det_score[2]:.3f}, mean_ep_len={-det_score[3]:.1f}"
                    )
                self._save_best_det(det_summary, best_criterion)

        self._publish_eval_event(event)
        self._write_history()

        return True


class AsyncDeterministicEvalCallback(DeterministicEvalCallback):
    """
    Asynchronous evaluator:
    - training thread only snapshots and enqueues jobs
    - worker process evaluates snapshots and returns summaries
    - callback updates best_det artifacts without blocking learn()
    """

    def __init__(
        self,
        *,
        eval_async_device: str = "cpu",
        eval_async_max_pending: int = 2,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.eval_async_device = str(eval_async_device)
        self.eval_async_max_pending = int(max(1, eval_async_max_pending))
        self._mp_ctx: Optional[mp.context.BaseContext] = None
        self._request_queue: Optional["mp.Queue[Optional[dict[str, Any]]]"] = None
        self._result_queue: Optional["mp.Queue[dict[str, Any]]"] = None
        self._worker: Optional[mp.Process] = None
        self._pending_steps: set[int] = set()
        self._pending_jobs: dict[int, dict[str, Any]] = {}
        self._async_skipped_snapshot_total = 0
        self._snapshot_dir = os.path.join(self.outdir, "async_eval_snapshots")

    def _worker_cfg(self) -> dict[str, Any]:
        return {
            "xml_path": self.xml_path,
            "eval_randomization_mode": str(self.eval_randomization_mode),
            "eval_n_envs": int(self.eval_n_envs),
            "eval_seed": int(self.eval_seed),
            "eval_episodes_det": int(self.eval_episodes_det),
            "eval_episodes_sto": int(self.eval_episodes_sto),
            "gate_require_no_rand": bool(self.gate_require_no_rand),
            "gate_no_rand_episodes_det": int(self.gate_no_rand_episodes_det),
            "gate_no_rand_episodes_sto": int(self.gate_no_rand_episodes_sto),
            "frame_skip": int(self.frame_skip),
            "action_scale": float(self.action_scale),
            "max_steps": int(self.max_steps),
            "max_substep_delta_scalar": float(self.max_substep_delta_scalar),
            "randomize_goals": bool(self.randomize_goals),
            "randomize_obstacles": bool(self.randomize_obstacles),
            "randomize_mocap_init": bool(self.randomize_mocap_init),
            "align_rope_on_reset": bool(self.align_rope_on_reset),
            "rope_rect_terminate": bool(self.rope_rect_terminate),
            "mocap_contact_terminate": bool(self.mocap_contact_terminate),
            "obs_include_mocap_abs": bool(self.obs_include_mocap_abs),
            "obs_include_mocap_kin": bool(self.obs_include_mocap_kin),
            "obs_delta_clip": float(self.obs_delta_clip),
            "mocap_collision_penalty": float(self.mocap_collision_penalty),
            "proximity_penalty_weight": float(self.proximity_penalty_weight),
            "proximity_threshold": float(self.proximity_threshold),
            "success_thresh": float(self.success_thresh),
            "side_consistency_check": bool(self.side_consistency_check),
            "side_consistency_penalty": float(self.side_consistency_penalty),
            "side_consistency_expand": float(self.side_consistency_expand),
            "side_consistency_terminate": bool(self.side_consistency_terminate),
            "action_smoothing": bool(self.action_smoothing),
            "action_smoothing_alpha": float(self.action_smoothing_alpha),
            "stagnation_penalty_enable": bool(self.stagnation_penalty_enable),
            "stagnation_progress_eps": float(self.stagnation_progress_eps),
            "stagnation_mocap_disp_eps": float(self.stagnation_mocap_disp_eps),
            "stagnation_warmup_steps": int(self.stagnation_warmup_steps),
            "stagnation_penalty_slope": float(self.stagnation_penalty_slope),
            "stagnation_penalty_max": float(self.stagnation_penalty_max),
            "progress_metric": str(self.progress_metric),
            "distance_metric": str(self.distance_metric),
            "distance_worst_alpha": float(self.distance_worst_alpha),
            "near_success_closeness_mode": str(self.near_success_closeness_mode),
            "near_success_require_both": bool(self.near_success_require_both),
            "near_success_once": bool(self.near_success_once),
            "imbalance_penalty_weight": float(self.imbalance_penalty_weight),
            "reset_settle_steps": int(self.reset_settle_steps),
            "max_reset_tries": int(self.max_reset_tries),
            "reset_interp_steps": int(self.reset_interp_steps),
            "eval_async_device": self.eval_async_device,
        }

    def _snapshot_base(self, step: int) -> str:
        return os.path.join(self._snapshot_dir, f"eval_snapshot_step_{int(step)}")

    def _enqueue_snapshot(self, step: int) -> None:
        if self._request_queue is None:
            return
        if len(self._pending_steps) >= self.eval_async_max_pending:
            print(
                f"[EVAL-ASYNC] skip snapshot at step={step}: pending={len(self._pending_steps)} "
                f">= max_pending={self.eval_async_max_pending}"
            )
            self._async_skipped_snapshot_total += 1
            self.logger.record("eval_async/skipped_snapshot", 1.0)
            return
        os.makedirs(self._snapshot_dir, exist_ok=True)
        base = self._snapshot_base(step)
        self.model.save(base)
        vecnorm = self.model.get_vec_normalize_env()
        vecnorm_path: Optional[str] = None
        if isinstance(vecnorm, VecNormalize):
            vecnorm_path = f"{base}.vecnorm.pkl"
            vecnorm.save(vecnorm_path)
        job: dict[str, Any] = {"step": int(step), "model_path": f"{base}.zip", "vecnorm_path": vecnorm_path}
        job.update(self._current_eval_job_overrides())
        job["eval_randomization_mode"] = str(self.eval_randomization_mode)
        if self.curriculum_callback is not None:
            try:
                job["curriculum_progress"] = self.curriculum_callback.get_radius_progress()
            except Exception:
                pass
        self._request_queue.put(job)
        self._pending_steps.add(int(step))
        self._pending_jobs[int(step)] = dict(job)
        self.logger.record("eval_async/pending_jobs", float(len(self._pending_steps)))
        print(f"[EVAL-ASYNC] queued snapshot at step={step}")

    def _cleanup_snapshot_files(self, event: dict[str, Any]) -> None:
        model_path = event.get("model_path", None)
        vecnorm_path = event.get("vecnorm_path", None)
        for path in (model_path, vecnorm_path):
            if path and isinstance(path, str) and os.path.isfile(path):
                try:
                    os.remove(path)
                except Exception:
                    pass

    def _save_best_from_snapshot(
        self,
        event: dict[str, Any],
        det_summary: dict[str, Any],
        best_criterion: dict[str, Any],
    ) -> None:
        model_src = event.get("model_path", None)
        if not isinstance(model_src, str) or (not os.path.isfile(model_src)):
            return
        model_dst = os.path.join(self.outdir, "best_det_model.zip")
        shutil.copy2(model_src, model_dst)

        vecnorm_src = event.get("vecnorm_path", None)
        vecnorm_dst = os.path.join(self.outdir, "best_det_vecnorm.pkl")
        if isinstance(vecnorm_src, str) and os.path.isfile(vecnorm_src):
            shutil.copy2(vecnorm_src, vecnorm_dst)

        summary_path = os.path.join(self.outdir, "best_det_summary.json")
        payload = dict(det_summary)
        payload["step"] = int(event.get("step", self.num_timesteps))
        payload["best_criterion"] = dict(best_criterion)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)

    def _handle_eval_event(self, event: dict[str, Any]) -> bool:
        """
        Process one evaluation event and update in-memory / on-disk states.
        Returns True when a valid event is consumed from queues/pools.
        """
        step = int(event.get("step", -1))
        if step >= 0:
            self._pending_steps.discard(step)
            self._pending_jobs.pop(step, None)

        if "error" in event:
            print(f"[EVAL-ASYNC] step={step} failed: {event.get('error')}")
            tb = event.get("traceback", "")
            if isinstance(tb, str) and tb.strip():
                print(tb)
            self._cleanup_snapshot_files(event)
            return True

        det_summary = event.get("det", None)
        sto_summary = event.get("sto", None)
        history_event: dict[str, Any] = {"step": step}
        for k in ("eval_randomization_mode", "eval_distribution", "curriculum_progress"):
            if k in event:
                history_event[k] = event.get(k)

        if isinstance(det_summary, dict):
            self._record_summary("eval_det", det_summary)
            self.logger.record("eval_det/degradation_alert", 0.0)
            history_event["det"] = det_summary
            det_rate = float(det_summary["success_rate"])
            alerts = self._evaluate_degradation(
                step=step,
                det_summary=det_summary,
                pending_jobs=int(len(self._pending_steps)),
                skipped_snapshot_total=int(self._async_skipped_snapshot_total),
                max_pending=int(self.eval_async_max_pending),
            )
            if alerts:
                history_event["degradation_alerts"] = alerts
            det_score = _deterministic_best_score(det_summary)
            if self._best_det_score is None or det_score > self._best_det_score:
                self._best_det_score = det_score
                self._best_det_success = float(det_score[0])
            self.logger.record("eval_det/best_success_rate", float(self._best_det_success))
            if self.target_det_success is not None:
                if det_rate >= float(self.target_det_success):
                    self._target_hits += 1
                else:
                    self._target_hits = 0
                self.logger.record("eval_det/target_hits", float(self._target_hits))

        if isinstance(sto_summary, dict):
            self._record_summary("eval_sto", sto_summary)
            history_event["sto"] = sto_summary

        no_rand_det_summary = event.get("no_rand_det", None)
        no_rand_sto_summary = event.get("no_rand_sto", None)
        if isinstance(no_rand_det_summary, dict):
            self._record_summary("eval_no_rand_det", no_rand_det_summary)
            history_event["no_rand_det"] = no_rand_det_summary
        if isinstance(no_rand_sto_summary, dict):
            self._record_summary("eval_no_rand_sto", no_rand_sto_summary)
            history_event["no_rand_sto"] = no_rand_sto_summary

        if isinstance(det_summary, dict):
            best_model_score, best_criterion = self._best_model_selection(
                event=history_event,
                det_summary=det_summary,
                sto_summary=sto_summary if isinstance(sto_summary, dict) else None,
            )
            if self._best_model_score is None or best_model_score > self._best_model_score:
                self._best_model_score = best_model_score
                mode = str(best_criterion.get("mode", "deterministic_legacy"))
                if mode == "curriculum_rho":
                    print(
                        f"[EVAL-ASYNC] new best model (curriculum) at step={step}: "
                        f"hard_ok={best_criterion.get('hard_constraints_passed')}, "
                        f"rho_min={best_criterion.get('rho_min')}, "
                        f"full_min_sr={best_criterion.get('full_range_min_sr')}"
                    )
                else:
                    print(
                        f"[EVAL-ASYNC] new best deterministic summary at step={step}: "
                        f"success_rate={det_score[0]:.4f}, distance_sum={-det_score[1]:.6f}, "
                        f"mean_ep_ret={det_score[2]:.3f}, mean_ep_len={-det_score[3]:.1f}"
                    )
                self._save_best_from_snapshot(event, det_summary, best_criterion)

        self._publish_eval_event(history_event)
        self._cleanup_snapshot_files(event)
        return True

    def _drain_results(self) -> bool:
        if self._result_queue is None:
            return False
        got_any = False
        while True:
            try:
                event = self._result_queue.get_nowait()
            except Empty:
                break
            except Exception:
                break
            consumed = self._handle_eval_event(event)
            got_any = got_any or consumed

        if got_any:
            self.logger.record("eval_async/pending_jobs", float(len(self._pending_steps)))
            self._write_history()
        return got_any

    def _collect_remaining_jobs(self) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        steps = sorted(int(s) for s in list(self._pending_steps))
        for step in steps:
            job = self._pending_jobs.get(step)
            if not isinstance(job, dict):
                base = self._snapshot_base(step)
                model_path = f"{base}.zip"
                vecnorm_path = f"{base}.vecnorm.pkl"
                job = {
                    "step": int(step),
                    "model_path": model_path,
                    "vecnorm_path": vecnorm_path if os.path.isfile(vecnorm_path) else None,
                }
                job.update(self._current_eval_job_overrides())
                job["eval_randomization_mode"] = str(self.eval_randomization_mode)
                if self.curriculum_callback is not None:
                    try:
                        job["curriculum_progress"] = self.curriculum_callback.get_radius_progress()
                    except Exception:
                        pass
            model_path = str(job.get("model_path", ""))
            if (not model_path) or (not os.path.isfile(model_path)):
                self._pending_steps.discard(step)
                self._pending_jobs.pop(step, None)
                continue
            vecnorm_path = job.get("vecnorm_path", None)
            if isinstance(vecnorm_path, str) and (not os.path.isfile(vecnorm_path)):
                job["vecnorm_path"] = None
            jobs.append(dict(job))
        return jobs

    def _finalize_pending_jobs_parallel(self) -> None:
        jobs = self._collect_remaining_jobs()
        if not jobs:
            return
        max_parallel_tasks = 4
        workers = int(min(len(jobs), max_parallel_tasks))
        heartbeat_sec = 600.0  # Print liveness/progress heartbeat every 10 minutes.
        print(
            f"[EVAL-ASYNC] training finished with {len(jobs)} pending eval job(s); "
            f"switching to parallel finalization (workers={workers}, max={max_parallel_tasks}) ..."
        )
        cfg = self._worker_cfg()
        payloads = [(job, cfg) for job in jobs]
        total = len(payloads)
        started_wall = time.time()
        last_heartbeat = float(started_wall)

        if workers <= 1:
            for done_idx, payload in enumerate(payloads, start=1):
                step = int(payload[0].get("step", -1))
                print(f"[EVAL-ASYNC][FINAL] running {done_idx}/{total}: step={step}", flush=True)
                event = _evaluate_snapshot_job_payload(payload)
                self._handle_eval_event(event)
                status = "error" if "error" in event else "ok"
                elapsed = float(event.get("elapsed_sec", float("nan")))
                wall_elapsed = float(time.time() - started_wall)
                avg = wall_elapsed / float(done_idx)
                eta = avg * float(max(0, total - done_idx))
                if np.isfinite(elapsed):
                    print(
                        f"[EVAL-ASYNC][FINAL] done {done_idx}/{total}: step={step}, "
                        f"status={status}, task_elapsed={elapsed:.2f}s, eta~{eta:.1f}s",
                        flush=True,
                    )
                else:
                    print(
                        f"[EVAL-ASYNC][FINAL] done {done_idx}/{total}: step={step}, "
                        f"status={status}, eta~{eta:.1f}s",
                        flush=True,
                    )
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=workers) as pool:
                async_results = [pool.apply_async(_evaluate_snapshot_job_payload, (payload,)) for payload in payloads]
                consumed: set[int] = set()
                done_idx = 0
                while done_idx < total:
                    progressed = False
                    for idx, ar in enumerate(async_results):
                        if idx in consumed:
                            continue
                        if not ar.ready():
                            continue
                        event = ar.get()
                        consumed.add(idx)
                        done_idx += 1
                        progressed = True

                        self._handle_eval_event(event)
                        step = int(event.get("step", -1))
                        status = "error" if "error" in event else "ok"
                        elapsed = float(event.get("elapsed_sec", float("nan")))
                        wall_elapsed = float(time.time() - started_wall)
                        avg = wall_elapsed / float(done_idx)
                        eta = avg * float(max(0, total - done_idx))
                        if np.isfinite(elapsed):
                            print(
                                f"[EVAL-ASYNC][FINAL] done {done_idx}/{total}: step={step}, "
                                f"status={status}, task_elapsed={elapsed:.2f}s, eta~{eta:.1f}s",
                                flush=True,
                            )
                        else:
                            print(
                                f"[EVAL-ASYNC][FINAL] done {done_idx}/{total}: step={step}, "
                                f"status={status}, eta~{eta:.1f}s",
                                flush=True,
                            )

                    now = float(time.time())
                    if (done_idx < total) and ((now - last_heartbeat) >= heartbeat_sec):
                        pending = int(total - done_idx)
                        wall_elapsed = float(now - started_wall)
                        if done_idx > 0:
                            avg = wall_elapsed / float(done_idx)
                            eta = avg * float(pending)
                        else:
                            eta = float("nan")
                        if np.isfinite(eta):
                            print(
                                f"[EVAL-ASYNC][FINAL] heartbeat: done {done_idx}/{total}, "
                                f"pending={pending}, elapsed={wall_elapsed:.1f}s, eta~{eta:.1f}s",
                                flush=True,
                            )
                        else:
                            print(
                                f"[EVAL-ASYNC][FINAL] heartbeat: done {done_idx}/{total}, "
                                f"pending={pending}, elapsed={wall_elapsed:.1f}s",
                                flush=True,
                            )
                        last_heartbeat = now

                    if not progressed:
                        time.sleep(1.0)

        self.logger.record("eval_async/pending_jobs", float(len(self._pending_steps)))
        self._write_history()

    def _on_training_start(self) -> None:
        os.makedirs(self.outdir, exist_ok=True)
        os.makedirs(self._snapshot_dir, exist_ok=True)
        self._refresh_eval_distribution()
        self._mp_ctx = mp.get_context("spawn")
        self._request_queue = self._mp_ctx.Queue()
        self._result_queue = self._mp_ctx.Queue()
        self._worker = self._mp_ctx.Process(
            target=_async_eval_worker_main,
            args=(self._request_queue, self._result_queue, self._worker_cfg()),
            daemon=False,
        )
        self._worker.start()
        self._next_eval_step = self.eval_freq
        print(f"[EVAL-ASYNC] worker started (pid={self._worker.pid})")

    def _on_step(self) -> bool:
        self._drain_results()
        cur = int(self.num_timesteps)
        if cur >= self._next_eval_step:
            self._refresh_eval_distribution()
            while cur >= self._next_eval_step:
                step_to_eval = int(self._next_eval_step)
                self._next_eval_step += self.eval_freq
                self._enqueue_snapshot(step_to_eval)
        return True

    def _on_training_end(self) -> None:
        # Collect already finished results first.
        self._drain_results()

        # Stop async worker; we'll finish remaining jobs in parallel below.
        if self._request_queue is not None:
            try:
                self._request_queue.put(None)
            except Exception:
                pass
        if self._worker is not None:
            try:
                self._worker.join(timeout=1.0)
            except Exception:
                pass
        self._drain_results()
        if self._worker is not None and self._worker.is_alive():
            try:
                self._worker.terminate()
                self._worker.join(timeout=5.0)
            except Exception:
                pass

        # Final drain after worker termination (in case result queue still had items).
        self._drain_results()

        # Required behavior: if training ends with unfinished evals, switch to parallel
        # finalization and wait until all pending eval jobs are completed.
        self._finalize_pending_jobs_parallel()

        self._worker = None
        self._request_queue = None
        self._result_queue = None
        self._pending_steps.clear()
        self._pending_jobs.clear()


class RhoGateDecisionCallback(BaseCallback):
    """
    Stage gate decision callback (non-blocking).
    - Reads online eval event stream from eval callback.
    - Reads curriculum radius progress from SuccessRateCurriculumCallback.
    - Evaluates Layer-1 (no-rand), common constraint, and Layer-2 (full-range/rho phase).
    - Writes decision artifacts without stopping training.
    """

    def __init__(
        self,
        *,
        outdir: str,
        stage: str,
        curriculum_callback: SuccessRateCurriculumCallback,
        eval_callback: DeterministicEvalCallback,
        rho_soft_start: float = 0.45,
        rho_hard_start: float = 0.75,
        rho_min_growth: float = 0.01,
        rho_growth_evals: int = 2,
        soft_nonzero_rate: float = 0.01,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=0)
        self.outdir = os.path.expanduser(outdir)
        self.stage = str(stage).strip().lower()
        self.curriculum_callback = curriculum_callback
        self.eval_callback = eval_callback
        self.rho_soft_start = float(rho_soft_start)
        self.rho_hard_start = float(rho_hard_start)
        self.rho_min_growth = float(rho_min_growth)
        self.rho_growth_evals = int(max(1, rho_growth_evals))
        self.soft_nonzero_rate = float(soft_nonzero_rate)
        self.verbose_flag = int(verbose)

        self._history: list[dict[str, Any]] = []
        self._latest: Optional[dict[str, Any]] = None
        self._last_consumed_event_id = 0
        self._rho_by_step: deque[tuple[int, float]] = deque(maxlen=max(8, self.rho_growth_evals + 4))
        self._rho_growth_last_step = -1

    def _history_path(self) -> str:
        return os.path.join(self.outdir, "gate_history.json")

    def _latest_path(self) -> str:
        return os.path.join(self.outdir, "gate_latest.json")

    def _write_outputs(self) -> None:
        try:
            history_sorted = sorted(
                self._history,
                key=lambda e: (int(e.get("step", -1)), int(e.get("event_id", -1))),
            )
            with open(self._history_path(), "w", encoding="utf-8") as f:
                json.dump(history_sorted, f, indent=2, ensure_ascii=False, default=_json_default)
            if self._latest is not None:
                with open(self._latest_path(), "w", encoding="utf-8") as f:
                    json.dump(self._latest, f, indent=2, ensure_ascii=False, default=_json_default)
        except Exception:
            pass

    def _phase_from_rho(self, rho_min: float) -> str:
        if rho_min < self.rho_soft_start:
            return "A"
        if rho_min < self.rho_hard_start:
            return "B"
        return "C"

    @staticmethod
    def _summary_success_rate(summary: dict[str, Any]) -> float:
        return _safe_float(summary.get("success_rate", None), default=float("nan"))

    @staticmethod
    def _summary_distance_sum(summary: dict[str, Any]) -> float:
        d0 = _safe_float(summary.get("mean_d0", None), default=float("nan"))
        d1 = _safe_float(summary.get("mean_d1", None), default=float("nan"))
        if not (np.isfinite(d0) and np.isfinite(d1)):
            return float("nan")
        return float(d0 + d1)

    def _estimate_rho_at_step(self, target_step: int) -> tuple[Optional[float], str]:
        points = sorted((int(s), float(v)) for s, v in self._rho_by_step if np.isfinite(v))
        if len(points) == 0:
            return None, "missing"

        for s, v in points:
            if s == int(target_step):
                return float(v), "exact"

        before: Optional[tuple[int, float]] = None
        after: Optional[tuple[int, float]] = None
        for s, v in points:
            if s <= int(target_step):
                before = (s, v)
            if s >= int(target_step) and after is None:
                after = (s, v)

        if before is not None and after is not None and before[0] < after[0]:
            s0, r0 = before
            s1, r1 = after
            t = float(int(target_step) - int(s0)) / float(max(1, int(s1) - int(s0)))
            return float(r0 + (r1 - r0) * t), "interp"
        if before is not None:
            return float(before[1]), "floor"
        if after is not None:
            return float(after[1]), "ceil"
        return None, "missing"

    def _calc_rho_growth(self, *, step: int, rho_min: float) -> tuple[Optional[float], bool, int, Optional[float], str]:
        window_steps = int(max(1, getattr(self.eval_callback, "eval_freq", 1)))
        target_step = int(max(0, int(step) - int(window_steps)))
        if not np.isfinite(rho_min):
            return None, False, target_step, None, "invalid_current"
        rho_ref, method = self._estimate_rho_at_step(target_step)
        if rho_ref is None or (not np.isfinite(rho_ref)):
            return None, False, target_step, None, method
        growth = float(rho_min - rho_ref)
        return growth, bool(growth >= self.rho_min_growth), target_step, float(rho_ref), method

    def _build_decision(self, event: dict[str, Any]) -> dict[str, Any]:
        step = int(event.get("step", -1))
        event_id = int(event.get("_event_id", -1))
        progress = event.get("curriculum_progress", None)
        if not isinstance(progress, dict):
            progress = self.curriculum_callback.get_radius_progress()
        recent_success = self.curriculum_callback.get_recent_success()

        rho_obs = _safe_float(progress.get("rho_obs", None), default=float("nan"))
        rho_goals = _safe_float(progress.get("rho_goals", None), default=float("nan"))
        rho_mocaps = _safe_float(progress.get("rho_mocaps", None), default=float("nan"))
        rho_min = _safe_float(progress.get("rho_min", None), default=float("nan"))

        if np.isfinite(rho_min):
            # Keep growth trend monotonic in step order; late async events should not rewrite it.
            if step > int(self._rho_growth_last_step):
                self._rho_by_step.append((int(step), float(rho_min)))
                self._rho_growth_last_step = int(step)

        growth, growth_ok, growth_target_step, growth_rho_ref, growth_method = self._calc_rho_growth(
            step=step,
            rho_min=float(rho_min),
        )
        phase = self._phase_from_rho(float(rho_min)) if np.isfinite(rho_min) else "A"

        eval_mode = str(event.get("eval_randomization_mode", "")).strip().lower()

        det_main = event.get("det", {}) if isinstance(event.get("det", {}), dict) else {}
        sto_main = event.get("sto", {}) if isinstance(event.get("sto", {}), dict) else {}
        det_no_rand = event.get("no_rand_det", {}) if isinstance(event.get("no_rand_det", {}), dict) else {}
        sto_no_rand = event.get("no_rand_sto", {}) if isinstance(event.get("no_rand_sto", {}), dict) else {}

        if len(det_no_rand) == 0 and eval_mode == "deterministic":
            det_no_rand = det_main
        if len(sto_no_rand) == 0 and eval_mode == "deterministic":
            sto_no_rand = sto_main

        det_full = det_main if eval_mode == "full_range" else {}
        sto_full = sto_main if eval_mode == "full_range" else {}

        no_rand_det_sr = self._summary_success_rate(det_no_rand)
        no_rand_sto_sr = self._summary_success_rate(sto_no_rand)
        no_rand_det_dsum = self._summary_distance_sum(det_no_rand)

        full_det_sr = self._summary_success_rate(det_full)
        full_sto_sr = self._summary_success_rate(sto_full)

        layer1_available = bool(np.isfinite(no_rand_det_sr) and np.isfinite(no_rand_sto_sr))
        common_available = bool(np.isfinite(no_rand_det_dsum))
        full_range_available = bool(np.isfinite(full_det_sr) and np.isfinite(full_sto_sr))

        layer1_pass = bool(layer1_available and (no_rand_det_sr >= 0.95) and (no_rand_sto_sr >= 0.95))
        common_ok = bool(common_available and (no_rand_det_dsum <= 0.90))

        layer2_pass = False
        layer2_reason = "insufficient_signals"
        if self.stage != "stage1":
            layer2_pass = False
            layer2_reason = "stage_rule_not_implemented"
        else:
            if phase == "A":
                # Phase-A: record-only (no hard full-range gate).
                layer2_pass = True
                layer2_reason = "phase_a_record_only"
            elif phase == "B":
                soft_ok = bool(
                    full_range_available
                    and ((full_det_sr >= self.soft_nonzero_rate) or (full_sto_sr >= self.soft_nonzero_rate))
                )
                layer2_pass = bool(soft_ok)
                layer2_reason = "phase_b_soft_fullrange"
            else:
                hard_ok = bool(full_range_available and (full_det_sr >= 0.05) and (full_sto_sr >= 0.05))
                layer2_pass = bool(hard_ok)
                layer2_reason = "phase_c_hard_fullrange"

        gate_pass = False
        reason = layer2_reason
        if self.stage != "stage1":
            recommended_action = "manual_review_stage_rule"
            gate_pass = False
            reason = "stage_rule_not_implemented"
        elif (not layer1_available) or (not common_available):
            recommended_action = "collect_no_rand_eval"
            gate_pass = False
            reason = "missing_no_rand_signals"
        elif (not layer1_pass) or (not common_ok):
            recommended_action = "enter_repair"
            gate_pass = False
            reason = "layer1_or_common_failed"
        elif phase in {"B", "C"} and (not full_range_available):
            recommended_action = "collect_full_range_eval"
            gate_pass = False
            reason = "missing_full_range_signals"
        elif phase == "A":
            recommended_action = "continue_stage1_push"
            gate_pass = True
            reason = "phase_a_record_only"
        elif layer2_pass:
            recommended_action = "advance_candidate"
            gate_pass = True
            reason = layer2_reason
        else:
            recommended_action = "continue_stage1_push"
            gate_pass = False
            reason = layer2_reason

        out = {
            "event_id": None if event_id < 0 else int(event_id),
            "step": int(step),
            "stage": self.stage,
            "rho_obs": None if not np.isfinite(rho_obs) else float(rho_obs),
            "rho_goals": None if not np.isfinite(rho_goals) else float(rho_goals),
            "rho_mocap": None if not np.isfinite(rho_mocaps) else float(rho_mocaps),
            "rho_min": None if not np.isfinite(rho_min) else float(rho_min),
            "eval_randomization_mode": eval_mode,
            "full_range_det_sr": None if not np.isfinite(full_det_sr) else float(full_det_sr),
            "full_range_sto_sr": None if not np.isfinite(full_sto_sr) else float(full_sto_sr),
            "no_rand_det_sr": None if not np.isfinite(no_rand_det_sr) else float(no_rand_det_sr),
            "no_rand_sto_sr": None if not np.isfinite(no_rand_sto_sr) else float(no_rand_sto_sr),
            "no_rand_det_dsum": None if not np.isfinite(no_rand_det_dsum) else float(no_rand_det_dsum),
            # Backward-compatible aliases:
            "det_sr": None if not np.isfinite(full_det_sr) else float(full_det_sr),
            "sto_sr": None if not np.isfinite(full_sto_sr) else float(full_sto_sr),
            "det_dsum": None if not np.isfinite(no_rand_det_dsum) else float(no_rand_det_dsum),
            "phase": phase,
            "layer1_available": bool(layer1_available),
            "layer1_pass": bool(layer1_pass),
            "common_available": bool(common_available),
            "common_ok": bool(common_ok),
            "full_range_available": bool(full_range_available),
            "layer2_pass": bool(layer2_pass),
            "gate_pass": bool(gate_pass),
            "recommended_action": recommended_action,
            "reason": reason,
            "rho_growth": None if growth is None else float(growth),
            "rho_growth_ok": bool(growth_ok),
            "rho_growth_reference_step": int(growth_target_step),
            "rho_growth_reference_rho": None if growth_rho_ref is None else float(growth_rho_ref),
            "rho_growth_reference_method": str(growth_method),
            "rho_growth_evals": int(self.rho_growth_evals),
            "rho_growth_window_steps": int(max(1, getattr(self.eval_callback, "eval_freq", 1))),
            "rho_min_growth_threshold": float(self.rho_min_growth),
            "soft_nonzero_rate_threshold": float(self.soft_nonzero_rate),
            "layer1_det_threshold": 0.95,
            "layer1_sto_threshold": 0.95,
            "common_dsum_threshold": 0.90,
            "det_dsum_threshold": 0.90,
            "recent_success_rate": None if recent_success is None else float(recent_success),
        }
        return out

    def _consume_new_events(self) -> None:
        events = self.eval_callback.get_eval_events_since(self._last_consumed_event_id)
        if len(events) == 0:
            return

        max_event_id = int(self._last_consumed_event_id)
        for event in events:
            event_id = int(event.get("_event_id", -1))
            if event_id > max_event_id:
                max_event_id = event_id

            step = int(event.get("step", -1))
            if step < 0:
                continue

            decision = self._build_decision(event)
            self._history.append(dict(decision))

            if self._latest is None:
                self._latest = dict(decision)
            else:
                latest_step = int(self._latest.get("step", -1))
                latest_eid = int(self._latest.get("event_id", -1))
                if (step > latest_step) or (step == latest_step and event_id > latest_eid):
                    self._latest = dict(decision)

            rho_min = decision.get("rho_min", None)
            det_sr = decision.get("det_sr", None)
            sto_sr = decision.get("sto_sr", None)
            no_rand_det_sr = decision.get("no_rand_det_sr", None)
            no_rand_sto_sr = decision.get("no_rand_sto_sr", None)
            self.logger.record("gate/layer2_pass", 1.0 if decision["layer2_pass"] else 0.0)
            self.logger.record("gate/layer1_pass", 1.0 if decision.get("layer1_pass", False) else 0.0)
            self.logger.record("gate/common_ok", 1.0 if decision.get("common_ok", False) else 0.0)
            self.logger.record("gate/gate_pass", 1.0 if decision.get("gate_pass", False) else 0.0)
            if rho_min is not None:
                self.logger.record("gate/rho_min", float(rho_min))
            if det_sr is not None:
                self.logger.record("gate/det_sr", float(det_sr))
            if sto_sr is not None:
                self.logger.record("gate/sto_sr", float(sto_sr))
            if no_rand_det_sr is not None:
                self.logger.record("gate/no_rand_det_sr", float(no_rand_det_sr))
            if no_rand_sto_sr is not None:
                self.logger.record("gate/no_rand_sto_sr", float(no_rand_sto_sr))
            if decision.get("det_dsum", None) is not None:
                self.logger.record("gate/det_dsum", float(decision["det_dsum"]))

            if self.verbose_flag >= 1:
                print(
                    f"[GATE] event_id={event_id}, step={step}, stage={self.stage}, phase={decision['phase']}, "
                    f"rho_min={rho_min}, full_det_sr={det_sr}, full_sto_sr={sto_sr}, "
                    f"no_rand_det_sr={no_rand_det_sr}, no_rand_sto_sr={no_rand_sto_sr}, "
                    f"no_rand_det_dsum={decision.get('det_dsum', None)}, "
                    f"layer1_pass={decision.get('layer1_pass', None)}, "
                    f"common_ok={decision.get('common_ok', None)}, "
                    f"layer2_pass={decision['layer2_pass']}, gate_pass={decision.get('gate_pass', None)}, "
                    f"action={decision['recommended_action']}, reason={decision.get('reason', '')}"
                )

        self._last_consumed_event_id = int(max_event_id)
        self._write_outputs()

    def _on_training_start(self) -> None:
        os.makedirs(self.outdir, exist_ok=True)

    def _on_step(self) -> bool:
        self._consume_new_events()
        return True

    def _on_training_end(self) -> None:
        self._consume_new_events()
        self._write_outputs()

def _parse_int_list(s: Optional[str], *, name: str) -> Optional[list[int]]:
    if s is None:
        return None
    s = str(s).strip()
    if s == "" or s.lower() in {"none", "null"}:
        return None
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    parts = [p for p in s.replace(",", " ").split() if p]
    try:
        vals = [int(p) for p in parts]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"{name} must be like '256,256,128' (got: {s!r})") from e
    if len(vals) == 0 or any(v <= 0 for v in vals):
        raise argparse.ArgumentTypeError(f"{name} must contain positive integers (got: {vals})")
    return vals


def _parse_max_substep_delta(s: str) -> Union[float, np.ndarray]:
    s = str(s).strip()
    if s == "":
        return 0.02
    if "," not in s and " " not in s:
        try:
            return float(s)
        except ValueError as e:
            raise argparse.ArgumentTypeError(f"--max-substep-delta invalid float: {s!r}") from e
    parts = [p for p in s.replace(",", " ").split() if p]
    try:
        vals = np.array([float(p) for p in parts], dtype=np.float32)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"--max-substep-delta invalid list: {s!r}") from e
    if vals.size not in (2, 3):
        raise argparse.ArgumentTypeError(
            "--max-substep-delta must be a float or 2/3 floats (e.g. '0.02' or '0.02,0.02')"
        )
    return vals


def _to_scalar_max_substep_delta(msd: Union[float, np.ndarray]) -> float:
    if isinstance(msd, np.ndarray):
        if msd.size == 0:
            return 0.02
        return float(np.max(msd))
    return float(msd)


def _activation_from_name(name: str) -> type[th.nn.Module]:
    name = str(name).strip().lower()
    table = {
        "relu": th.nn.ReLU,
        "tanh": th.nn.Tanh,
        "elu": th.nn.ELU,
        "leaky_relu": th.nn.LeakyReLU,
        "gelu": th.nn.GELU,
        "selu": th.nn.SELU,
    }
    if name not in table:
        raise ValueError(f"Unknown activation {name!r}. Choose from: {', '.join(table.keys())}")
    return table[name]


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def _smoke_test_env(
    *,
    xml_path: str,
    frame_skip: int,
    action_scale: float,
    max_steps: int,
    max_substep_delta_scalar: float,
    mocap_collision_penalty: float,
    proximity_penalty_weight: float,
    proximity_threshold: float,
    align_rope_on_reset: bool = True,
    success_thresh: float = 0.05,
    side_consistency_check: bool = False,
    side_consistency_penalty: float = 15.0,
    side_consistency_expand: float = 0.02,
    side_consistency_terminate: bool = False,
    obs_include_mocap_abs: bool = True,
    action_smoothing: bool = True,
    action_smoothing_alpha: float = 0.95,
    stagnation_penalty_enable: bool = False,
    stagnation_progress_eps: float = 5e-4,
    stagnation_mocap_disp_eps: float = 2e-5,
    stagnation_warmup_steps: int = 60,
    stagnation_penalty_slope: float = 0.01,
    stagnation_penalty_max: float = 0.5,
    progress_metric: str = "sum",
    distance_metric: str = "sum",
    distance_worst_alpha: float = 0.8,
    near_success_closeness_mode: str = "avg",
    near_success_require_both: bool = False,
    near_success_once: bool = False,
    imbalance_penalty_weight: float = 0.0,
    reset_settle_steps: int = 10,
    max_reset_tries: int = 2000,
    reset_interp_steps: int = 80,
):
    print("[INFO] Smoke-test env (reset + one step) ...")
    env = RopeMocapAvoidEnv(
        xml_path,
        frame_skip=int(frame_skip),
        action_scale=float(action_scale),
        max_steps=int(max_steps),
        max_substep_delta=float(max_substep_delta_scalar),
        mocap_collision_penalty=float(mocap_collision_penalty),
        proximity_penalty_weight=float(proximity_penalty_weight),
        proximity_threshold=float(proximity_threshold),
        align_rope_on_reset=bool(align_rope_on_reset),
        success_thresh=float(success_thresh),
        side_consistency_check=bool(side_consistency_check),
        side_consistency_penalty=float(side_consistency_penalty),
        side_consistency_expand=float(side_consistency_expand),
        side_consistency_terminate=bool(side_consistency_terminate),
        obs_include_mocap_abs=bool(obs_include_mocap_abs),
        action_smoothing=bool(action_smoothing),
        action_smoothing_alpha=float(action_smoothing_alpha),
        stagnation_penalty_enable=bool(stagnation_penalty_enable),
        stagnation_progress_eps=float(stagnation_progress_eps),
        stagnation_mocap_disp_eps=float(stagnation_mocap_disp_eps),
        stagnation_warmup_steps=int(stagnation_warmup_steps),
        stagnation_penalty_slope=float(stagnation_penalty_slope),
        stagnation_penalty_max=float(stagnation_penalty_max),
        progress_metric=str(progress_metric),
        distance_metric=str(distance_metric),
        distance_worst_alpha=float(distance_worst_alpha),
        near_success_closeness_mode=str(near_success_closeness_mode),
        near_success_require_both=bool(near_success_require_both),
        near_success_once=bool(near_success_once),
        imbalance_penalty_weight=float(imbalance_penalty_weight),
        reset_settle_steps=int(reset_settle_steps),
        max_reset_tries=int(max_reset_tries),
        reset_interp_steps=int(reset_interp_steps),
    )
    env.reset(seed=0)
    a = env.action_space.sample()
    env.step(a)
    env.close()
    print("[INFO] Smoke-test passed.")


def make_env_fn(
    *,
    rank: int,
    seed: int,
    xml_path: str,
    frame_skip: int,
    action_scale: float,
    max_steps: int,
    max_substep_delta_scalar: float,
    randomize_goals: bool,
    randomize_obstacles: bool,
    randomize_mocap_init: bool,
    align_rope_on_reset: bool = True,
    rope_rect_terminate: bool = True,
    mocap_contact_terminate: bool = True,
    obs_include_mocap_abs: bool = True,
    obs_include_mocap_kin: bool = True,
    obs_delta_clip: float = 1.0,
    mocap_collision_penalty: float = 5.0,
    proximity_penalty_weight: float = 1.0,
    proximity_threshold: float = 0.1,
    success_thresh: float = 0.05,
    side_consistency_check: bool = False,
    side_consistency_penalty: float = 15.0,
    side_consistency_expand: float = 0.02,
    side_consistency_terminate: bool = False,
    action_smoothing: bool = True,
    action_smoothing_alpha: float = 0.95,
    stagnation_penalty_enable: bool = False,
    stagnation_progress_eps: float = 5e-4,
    stagnation_mocap_disp_eps: float = 2e-5,
    stagnation_warmup_steps: int = 60,
    stagnation_penalty_slope: float = 0.01,
    stagnation_penalty_max: float = 0.5,
    progress_metric: str = "sum",
    distance_metric: str = "sum",
    distance_worst_alpha: float = 0.8,
    near_success_closeness_mode: str = "avg",
    near_success_require_both: bool = False,
    near_success_once: bool = False,
    imbalance_penalty_weight: float = 0.0,
    reset_settle_steps: int = 10,
    max_reset_tries: int = 2000,
    reset_interp_steps: int = 80,
    obstacle_random_radius: Optional[float] = None,
    goals_random_radius: Optional[float] = None,
    mocaps_random_radius: Optional[float] = None,
) -> Callable[[], Monitor]:
    def _init() -> Monitor:
        # If no randomization, use fixed goal_mode and deterministic reset for reproducibility
        goal_mode = "xml" if randomize_goals else "fixed"
        deterministic = not (randomize_goals or randomize_obstacles or randomize_mocap_init)
        
        env = RopeMocapAvoidEnv(
            xml_path,
            frame_skip=int(frame_skip),
            action_scale=float(action_scale),
            max_steps=int(max_steps),
            max_substep_delta=float(max_substep_delta_scalar),
            randomize_goals=bool(randomize_goals),
            randomize_obstacles=bool(randomize_obstacles),
            randomize_mocap_init=bool(randomize_mocap_init),
            align_rope_on_reset=bool(align_rope_on_reset),
            goal_mode=goal_mode,
            deterministic_reset=deterministic,
            rope_rect_terminate=bool(rope_rect_terminate),
            mocap_contact_terminate=bool(mocap_contact_terminate),
            obs_include_mocap_abs=bool(obs_include_mocap_abs),
            obs_include_mocap_kin=bool(obs_include_mocap_kin),
            obs_delta_clip=float(obs_delta_clip),
            mocap_collision_penalty=float(mocap_collision_penalty),
            proximity_penalty_weight=float(proximity_penalty_weight),
            proximity_threshold=float(proximity_threshold),
            success_thresh=float(success_thresh),
            side_consistency_check=bool(side_consistency_check),
            side_consistency_penalty=float(side_consistency_penalty),
            side_consistency_expand=float(side_consistency_expand),
            side_consistency_terminate=bool(side_consistency_terminate),
            action_smoothing=bool(action_smoothing),
            action_smoothing_alpha=float(action_smoothing_alpha),
            stagnation_penalty_enable=bool(stagnation_penalty_enable),
            stagnation_progress_eps=float(stagnation_progress_eps),
            stagnation_mocap_disp_eps=float(stagnation_mocap_disp_eps),
            stagnation_warmup_steps=int(stagnation_warmup_steps),
            stagnation_penalty_slope=float(stagnation_penalty_slope),
            stagnation_penalty_max=float(stagnation_penalty_max),
            progress_metric=str(progress_metric),
            distance_metric=str(distance_metric),
            distance_worst_alpha=float(distance_worst_alpha),
            near_success_closeness_mode=str(near_success_closeness_mode),
            near_success_require_both=bool(near_success_require_both),
            near_success_once=bool(near_success_once),
            imbalance_penalty_weight=float(imbalance_penalty_weight),
            reset_settle_steps=int(reset_settle_steps),
            max_reset_tries=int(max_reset_tries),
            reset_interp_steps=int(reset_interp_steps),
        )
        if obstacle_random_radius is not None:
            try:
                env.set_obstacle_random_radius(float(obstacle_random_radius))
            except Exception:
                pass
        if goals_random_radius is not None:
            try:
                env.set_goals_random_radius(float(goals_random_radius))
            except Exception:
                pass
        if mocaps_random_radius is not None:
            try:
                env.set_mocaps_random_radius(float(mocaps_random_radius))
            except Exception:
                pass
        env = Monitor(env)
        try:
            env.reset(seed=int(seed + rank))
        except TypeError:
            try:
                env.seed(int(seed + rank))
            except Exception:
                pass
        return env

    return _init


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Train PPO for RopeMocapAvoidEnv (MuJoCo)")
    p.add_argument("--xml", type=str, required=True)
    p.add_argument("--outdir", type=str, default="./runs/exp")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--load-model", type=str, default=None, help="Path to existing ppo_rope.zip to continue training")
    p.add_argument("--load-vecnorm", type=str, default=None, help="Path to vecnorm.pkl to restore normalization stats")
    p.add_argument(
        "--resume-mode",
        type=str,
        default="policy_transfer",
        choices=["policy_transfer", "full_load"],
        help="Resume strategy: policy_transfer(new PPO + transferred params) or full_load(load old PPO as-is).",
    )
    p.add_argument(
        "--resume-override-hparams",
        dest="resume_override_hparams",
        action="store_true",
        default=True,
        help="When resuming with policy_transfer, override PPO hyperparams using current CLI values (default on).",
    )
    p.add_argument(
        "--no-resume-override-hparams",
        dest="resume_override_hparams",
        action="store_false",
        help="When resuming, keep hyperparams from the loaded model.",
    )

    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--frame-skip", type=int, default=8)
    p.add_argument("--action-scale", type=float, default=1e-3)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--max-substep-delta", type=_parse_max_substep_delta, default="0.02")
    p.add_argument("--reset-settle-steps", type=int, default=10, help="Post-interpolation settle steps during reset.")
    p.add_argument("--max-reset-tries", type=int, default=2000, help="Maximum attempts to find a feasible reset state.")
    p.add_argument("--reset-interp-steps", type=int, default=80, help="Interpolation steps for moving mocaps to desired reset pose.")
    p.add_argument("--mocap-collision-penalty", type=float, default=5.0, help="Non-terminating penalty when mocap collides with obstacles.")
    p.add_argument("--proximity-penalty-weight", type=float, default=1.0, help="Weight for quadratic proximity penalty near obstacles.")
    p.add_argument("--proximity-threshold", type=float, default=0.1, help="Distance threshold (m) inside which proximity penalty applies.")
    p.add_argument("--success-thresh", type=float, default=0.05, help="Success threshold (m) for each endpoint to reach goal.")

    p.add_argument("--side-consistency-check", action="store_true", help="Enable side consistency check (prevent forking).")
    p.add_argument("--side-consistency-penalty", type=float, default=15.0, help="Penalty for side consistency violations.")
    p.add_argument("--side-consistency-expand", type=float, default=0.02, help="Expansion margin (m) for side consistency check.")
    p.add_argument("--side-consistency-terminate", action="store_true", help="Terminate on side consistency violation.")

    p.add_argument("--randomize-goals", action="store_true")
    p.add_argument("--randomize-obstacles", action="store_true")
    p.add_argument("--randomize-mocap-init", action="store_true")
    p.add_argument("--curriculum-enable", action="store_true", help="Enable success-rate curriculum over randomization radii.")
    p.add_argument("--curriculum-update-every", type=int, default=200, help="Curriculum update window in episodes.")
    p.add_argument("--curriculum-r-init", type=float, default=0.0, help="Initial global randomization radius.")
    p.add_argument("--curriculum-r-step", type=float, default=0.02, help="Radius step size when curriculum updates.")
    p.add_argument("--curriculum-sr-high", type=float, default=0.85, help="Increase radius when SR is above this threshold.")
    p.add_argument("--curriculum-sr-low", type=float, default=0.15, help="Decrease radius when SR is below this threshold.")
    p.add_argument(
        "--curriculum-smooth-width",
        type=float,
        default=0.03,
        help="Logistic smoothing width for curriculum step update (success-rate units, must be > 0).",
    )
    p.add_argument(
        "--align-rope-on-reset",
        dest="align_rope_on_reset",
        action="store_true",
        default=True,
        help="Align rope/mocap yaw to endpoint direction at reset (default on).",
    )
    p.add_argument(
        "--no-align-rope-on-reset",
        dest="align_rope_on_reset",
        action="store_false",
        help="Disable reset-time yaw alignment and keep XML mocap quat.",
    )

    p.add_argument("--no-rope-terminate", action="store_true", help="Disable rope collision early termination (use penalty instead).")
    p.add_argument("--no-mocap-terminate", action="store_true", help="Disable mocap collision early termination (use penalty instead).")
    p.add_argument("--no-obs-mocap-abs", action="store_true", help="Exclude mocap absolute XY from observation (reduce 4 dims)")
    p.add_argument("--no-obs-mocap-kin", action="store_true", help="Exclude mocap delta-pos from observation (reduce 4 dims)")

    p.add_argument("--obs-delta-clip", type=float, default=1.0, help="Clip normalized delta-pos to [-clip, +clip]")
    p.add_argument("--no-action-smoothing", action="store_true", help="Disable action smoothing in the environment.")
    p.add_argument("--action-smoothing-alpha", type=float, default=0.95, help="EMA alpha used by env action smoothing.")
    p.add_argument("--stagnation-penalty-enable", action="store_true", help="Enable collision-zone stagnation penalty.")
    p.add_argument("--stagnation-progress-eps", type=float, default=5e-4, help="Progress threshold for stagnation detection.")
    p.add_argument("--stagnation-mocap-disp-eps", type=float, default=2e-5, help="Mocap displacement threshold for stagnation detection.")
    p.add_argument("--stagnation-warmup-steps", type=int, default=60, help="Consecutive stagnation steps before penalty starts.")
    p.add_argument("--stagnation-penalty-slope", type=float, default=0.01, help="Per-step growth of stagnation penalty after warmup.")
    p.add_argument("--stagnation-penalty-max", type=float, default=0.5, help="Maximum per-step stagnation penalty.")
    p.add_argument("--progress-metric", type=str, default="sum", choices=["sum", "worst"], help="Metric used by progress term: sum(d0+d1) or worst(max(d0,d1)).")
    p.add_argument("--distance-metric", type=str, default="sum", choices=["sum", "worst", "hybrid"], help="Metric used by distance penalty.")
    p.add_argument("--distance-worst-alpha", type=float, default=0.8, help="Hybrid distance blend alpha for worst term.")
    p.add_argument("--near-success-closeness-mode", type=str, default="avg", choices=["avg", "min"], help="Near-success closeness aggregation.")
    p.add_argument("--near-success-require-both", action="store_true", help="Require both endpoints inside near-success threshold to grant near-success shaping.")
    p.add_argument("--near-success-once", action="store_true", help="Grant near-success shaping only once per episode (first valid entry).")
    p.add_argument("--imbalance-penalty-weight", type=float, default=0.0, help="Penalty weight for endpoint imbalance |d0-d1|.")

    p.add_argument("--norm-reward", action="store_true")
    p.add_argument("--norm-obs", action="store_true")
    p.add_argument("--clip-obs", type=float, default=10.0)

    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--n-steps", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--ent-coef-final", type=float, default=None, help="Final entropy coefficient for linear schedule from ent-coef.")
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=None)
    p.add_argument("--log-std-init", type=float, default=None, help="Optional initial log_std value for Gaussian policy.")
    p.add_argument("--log-std-min", type=float, default=None, help="Lower bound for policy log_std clamp.")
    p.add_argument("--log-std-max", type=float, default=None, help="Upper bound for policy log_std clamp.")
    p.add_argument(
        "--freeze-log-std-after",
        type=int,
        default=0,
        help="Freeze policy log_std parameter after this many timesteps (0 disables).",
    )
    p.add_argument("--eval-freq", type=int, default=0, help="Evaluation frequency in timesteps (0 disables).")
    p.add_argument("--eval-episodes-det", type=int, default=0, help="Deterministic eval episodes at each eval step.")
    p.add_argument("--eval-episodes-sto", type=int, default=0, help="Stochastic eval episodes at each eval step.")
    p.add_argument("--eval-n-envs", type=int, default=1, help="Number of parallel environments used by periodic evaluation callback.")
    p.add_argument(
        "--eval-randomization-mode",
        type=str,
        default="full_range",
        choices=["full_range", "deterministic", "follow_curriculum"],
        help="Evaluation distribution mode: full_range | deterministic | follow_curriculum.",
    )
    p.add_argument("--eval-async", action="store_true", help="Run evaluation asynchronously in a worker process.")
    p.add_argument("--eval-async-device", type=str, default="cpu", help="Device used by async evaluation worker.")
    p.add_argument("--eval-async-max-pending", type=int, default=2, help="Max pending async snapshots before dropping new eval requests.")
    p.add_argument("--no-degradation-monitor", action="store_true", help="Disable automatic degradation detection during online evaluations.")
    p.add_argument("--degradation-patience", type=int, default=3, help="Consecutive eval count for sustained deterioration alerts.")
    p.add_argument("--degradation-distance-worse-ratio", type=float, default=0.10, help="Distance_sum degradation ratio vs current best (e.g. 0.10 means +10%%).")
    p.add_argument("--degradation-no-improve-limit", type=int, default=10, help="Consecutive eval count without best improvement before alert.")
    p.add_argument("--degradation-skipped-alert-threshold", type=int, default=5, help="Alert when skipped async snapshots increase by this amount under queue saturation.")
    p.add_argument("--target-det-success", type=float, default=None, help="Early-stop target deterministic success rate.")
    p.add_argument(
        "--target-det-consecutive",
        type=int,
        default=1,
        help="Require target deterministic success for N consecutive evaluations before early stop.",
    )
    p.add_argument("--gate-enable", action="store_true", help="Enable rho-based Layer-2 gate decision callback.")
    p.add_argument(
        "--gate-stage",
        type=str,
        default="stage1",
        choices=["stage1", "stage2", "stage3", "stage4"],
        help="Gate stage rule set. Currently stage1 rule is fully implemented.",
    )
    p.add_argument("--gate-rho-soft-start", type=float, default=0.45, help="rho threshold that enters Phase-B.")
    p.add_argument("--gate-rho-hard-start", type=float, default=0.75, help="rho threshold that enters Phase-C hard full-range gate.")
    p.add_argument("--gate-rho-min-growth", type=float, default=0.01, help="Minimum rho_min net growth over recent eval windows for Phase-A pass.")
    p.add_argument("--gate-rho-growth-evals", type=int, default=2, help="Number of recent eval points used for rho growth check in Phase-A.")
    p.add_argument("--gate-soft-nonzero-rate", type=float, default=0.01, help="Phase-B soft full-range threshold (DET>=x or STO>=x).")
    p.add_argument(
        "--gate-no-rand-episodes-det",
        type=int,
        default=20,
        help="no-rand deterministic episodes used by gate Layer-1/common-constraint checks.",
    )
    p.add_argument(
        "--gate-no-rand-episodes-sto",
        type=int,
        default=20,
        help="no-rand stochastic episodes used by gate Layer-1 checks.",
    )
    p.add_argument("--eval-seed", type=int, default=12345, help="Base seed used by periodic evaluation callback.")
    p.add_argument("--checkpoint-freq", type=int, default=0, help="Periodic checkpoint frequency in timesteps (0 disables).")
    p.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Directory to write periodic checkpoints (default: <outdir>/checkpoints).",
    )
    p.add_argument("--checkpoint-prefix", type=str, default="ppo_ckpt", help="Filename prefix for periodic checkpoints.")
    p.add_argument(
        "--checkpoint-keep-last",
        type=int,
        default=0,
        help="Keep only the latest N periodic checkpoints (0 keeps all).",
    )

    p.add_argument("--policy", type=str, default="MlpPolicy")
    p.add_argument("--net-arch", type=str, default="256,256")
    p.add_argument("--pi-arch", type=str, default=None)
    p.add_argument("--vf-arch", type=str, default=None)
    p.add_argument("--activation", type=str, default="relu")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--verbose", type=int, default=1)
    p.add_argument("--log-interval", type=int, default=1)
    p.add_argument("--progress-bar", action="store_true", help="Show custom tqdm progress bar (Figure-1 style)")
    p.add_argument(
        "--bar-color",
        type=str,
        default="magenta",
        choices=["magenta", "green", "cyan", "none"],
        help="Color of the progress bar (magenta/green/cyan/none)",
    )
    return p


def _build_model_from_args(
    *,
    args: argparse.Namespace,
    venv: Union[SubprocVecEnv, VecNormalize],
    act_fn: type[th.nn.Module],
    pi_arch: list[int],
    vf_arch: list[int],
    outdir: str,
) -> PPO:
    return PPO(
        policy=args.policy,
        env=venv,
        n_steps=int(args.n_steps),
        batch_size=int(args.batch_size),
        n_epochs=int(args.n_epochs),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        learning_rate=float(args.learning_rate),
        ent_coef=float(args.ent_coef),
        clip_range=float(args.clip_range),
        vf_coef=float(args.vf_coef),
        max_grad_norm=float(args.max_grad_norm),
        target_kl=args.target_kl,
        policy_kwargs=dict(activation_fn=act_fn, net_arch=dict(pi=pi_arch, vf=vf_arch)),
        tensorboard_log=os.path.join(outdir, "tb"),
        seed=int(args.seed),
        verbose=int(args.verbose),
        device=args.device,
    )


def _effective_hparams_snapshot(model: PPO, *, args: argparse.Namespace, resume_strategy: str) -> dict[str, Any]:
    lr = float(model.lr_schedule(1.0)) if callable(model.lr_schedule) else float(model.learning_rate)
    clip_range = _clip_range_value(model.clip_range)
    eff: dict[str, Any] = {
        "resume_strategy": resume_strategy,
        "n_steps": int(model.n_steps),
        "batch_size": int(model.batch_size),
        "n_epochs": int(model.n_epochs),
        "gamma": float(model.gamma),
        "gae_lambda": float(model.gae_lambda),
        "learning_rate": lr,
        "ent_coef": float(model.ent_coef),
        "clip_range": float(clip_range),
        "vf_coef": float(model.vf_coef),
        "max_grad_norm": float(model.max_grad_norm),
        "target_kl": None if model.target_kl is None else float(model.target_kl),
        "ent_coef_final": args.ent_coef_final,
        "log_std_init": args.log_std_init,
        "log_std_min": args.log_std_min,
        "log_std_max": args.log_std_max,
        "freeze_log_std_after": int(args.freeze_log_std_after),
        "eval_freq": int(args.eval_freq),
        "eval_episodes_det": int(args.eval_episodes_det),
        "eval_episodes_sto": int(args.eval_episodes_sto),
        "eval_n_envs": int(args.eval_n_envs),
        "eval_randomization_mode": str(args.eval_randomization_mode),
        "target_det_success": args.target_det_success,
        "target_det_consecutive": int(args.target_det_consecutive),
        "gate_enable": bool(args.gate_enable),
        "gate_stage": str(args.gate_stage),
        "gate_rho_soft_start": float(args.gate_rho_soft_start),
        "gate_rho_hard_start": float(args.gate_rho_hard_start),
        "gate_rho_min_growth": float(args.gate_rho_min_growth),
        "gate_rho_growth_evals": int(args.gate_rho_growth_evals),
        "gate_soft_nonzero_rate": float(args.gate_soft_nonzero_rate),
        "gate_no_rand_episodes_det": int(args.gate_no_rand_episodes_det),
        "gate_no_rand_episodes_sto": int(args.gate_no_rand_episodes_sto),
        "checkpoint_freq": int(args.checkpoint_freq),
        "checkpoint_dir": args.checkpoint_dir,
        "checkpoint_prefix": args.checkpoint_prefix,
        "checkpoint_keep_last": int(args.checkpoint_keep_last),
        "curriculum_enable": bool(args.curriculum_enable),
        "curriculum_update_every": int(args.curriculum_update_every),
        "curriculum_r_init": float(args.curriculum_r_init),
        "curriculum_r_step": float(args.curriculum_r_step),
        "curriculum_sr_high": float(args.curriculum_sr_high),
        "curriculum_sr_low": float(args.curriculum_sr_low),
        "curriculum_smooth_width": float(args.curriculum_smooth_width),
        "eval_async": bool(args.eval_async),
        "eval_async_device": str(args.eval_async_device),
        "eval_async_max_pending": int(args.eval_async_max_pending),
        "degradation_monitor_enable": bool(not args.no_degradation_monitor),
        "degradation_patience": int(args.degradation_patience),
        "degradation_distance_worse_ratio": float(args.degradation_distance_worse_ratio),
        "degradation_no_improve_limit": int(args.degradation_no_improve_limit),
        "degradation_skipped_alert_threshold": int(args.degradation_skipped_alert_threshold),
        "action_smoothing": bool(not args.no_action_smoothing),
        "action_smoothing_alpha": float(args.action_smoothing_alpha),
        "obs_include_mocap_abs": bool(not args.no_obs_mocap_abs),
        "obs_include_mocap_kin": bool(not args.no_obs_mocap_kin),
        "stagnation_penalty_enable": bool(args.stagnation_penalty_enable),
        "stagnation_progress_eps": float(args.stagnation_progress_eps),
        "stagnation_mocap_disp_eps": float(args.stagnation_mocap_disp_eps),
        "stagnation_warmup_steps": int(args.stagnation_warmup_steps),
        "stagnation_penalty_slope": float(args.stagnation_penalty_slope),
        "stagnation_penalty_max": float(args.stagnation_penalty_max),
        "progress_metric": str(args.progress_metric),
        "distance_metric": str(args.distance_metric),
        "distance_worst_alpha": float(args.distance_worst_alpha),
        "near_success_closeness_mode": str(args.near_success_closeness_mode),
        "near_success_require_both": bool(args.near_success_require_both),
        "near_success_once": bool(args.near_success_once),
        "imbalance_penalty_weight": float(args.imbalance_penalty_weight),
        "align_rope_on_reset": bool(args.align_rope_on_reset),
        "reset_settle_steps": int(args.reset_settle_steps),
        "max_reset_tries": int(args.max_reset_tries),
        "reset_interp_steps": int(args.reset_interp_steps),
    }

    log_std = getattr(model.policy, "log_std", None)
    if isinstance(log_std, th.nn.Parameter):
        arr = log_std.detach().cpu().numpy()
        eff["policy_log_std_mean"] = float(np.mean(arr))
        eff["policy_log_std_min"] = float(np.min(arr))
        eff["policy_log_std_max"] = float(np.max(arr))
    return eff


def main() -> None:
    args = build_argparser().parse_args()

    if args.log_std_min is not None and args.log_std_max is not None and float(args.log_std_min) > float(args.log_std_max):
        raise ValueError("--log-std-min must be <= --log-std-max")
    if args.ent_coef_final is not None and float(args.ent_coef_final) < 0.0:
        raise ValueError("--ent-coef-final must be >= 0")
    if int(args.eval_freq) < 0:
        raise ValueError("--eval-freq must be >= 0")
    if int(args.checkpoint_freq) < 0:
        raise ValueError("--checkpoint-freq must be >= 0")
    if int(args.checkpoint_keep_last) < 0:
        raise ValueError("--checkpoint-keep-last must be >= 0")
    if int(args.eval_episodes_det) < 0 or int(args.eval_episodes_sto) < 0:
        raise ValueError("--eval-episodes-det/--eval-episodes-sto must be >= 0")
    if int(args.eval_n_envs) <= 0:
        raise ValueError("--eval-n-envs must be >= 1")
    if int(args.eval_async_max_pending) <= 0:
        raise ValueError("--eval-async-max-pending must be >= 1")
    if int(args.degradation_patience) <= 0:
        raise ValueError("--degradation-patience must be >= 1")
    if float(args.degradation_distance_worse_ratio) < 0.0:
        raise ValueError("--degradation-distance-worse-ratio must be >= 0")
    if int(args.degradation_no_improve_limit) <= 0:
        raise ValueError("--degradation-no-improve-limit must be >= 1")
    if int(args.degradation_skipped_alert_threshold) <= 0:
        raise ValueError("--degradation-skipped-alert-threshold must be >= 1")
    if int(args.stagnation_warmup_steps) <= 0:
        raise ValueError("--stagnation-warmup-steps must be >= 1")
    if int(args.reset_settle_steps) < 0:
        raise ValueError("--reset-settle-steps must be >= 0")
    if int(args.max_reset_tries) < 10:
        raise ValueError("--max-reset-tries must be >= 10")
    if int(args.reset_interp_steps) <= 0:
        raise ValueError("--reset-interp-steps must be >= 1")
    if float(args.stagnation_progress_eps) < 0.0:
        raise ValueError("--stagnation-progress-eps must be >= 0")
    if float(args.stagnation_mocap_disp_eps) < 0.0:
        raise ValueError("--stagnation-mocap-disp-eps must be >= 0")
    if float(args.stagnation_penalty_slope) < 0.0:
        raise ValueError("--stagnation-penalty-slope must be >= 0")
    if float(args.stagnation_penalty_max) < 0.0:
        raise ValueError("--stagnation-penalty-max must be >= 0")
    if str(args.progress_metric).strip().lower() not in {"sum", "worst"}:
        raise ValueError("--progress-metric must be one of: sum, worst")
    if str(args.distance_metric).strip().lower() not in {"sum", "worst", "hybrid"}:
        raise ValueError("--distance-metric must be one of: sum, worst, hybrid")
    if not (0.0 <= float(args.distance_worst_alpha) <= 1.0):
        raise ValueError("--distance-worst-alpha must be in [0, 1]")
    if str(args.near_success_closeness_mode).strip().lower() not in {"avg", "min"}:
        raise ValueError("--near-success-closeness-mode must be one of: avg, min")
    if float(args.imbalance_penalty_weight) < 0.0:
        raise ValueError("--imbalance-penalty-weight must be >= 0")
    if int(args.curriculum_update_every) <= 0:
        raise ValueError("--curriculum-update-every must be >= 1")
    if float(args.curriculum_r_init) < 0.0:
        raise ValueError("--curriculum-r-init must be >= 0")
    if float(args.curriculum_r_step) < 0.0:
        raise ValueError("--curriculum-r-step must be >= 0")
    if not (0.0 <= float(args.curriculum_sr_low) < float(args.curriculum_sr_high) <= 1.0):
        raise ValueError("--curriculum-sr-low and --curriculum-sr-high must satisfy 0 <= low < high <= 1")
    if float(args.curriculum_smooth_width) <= 0.0:
        raise ValueError("--curriculum-smooth-width must be > 0")
    if str(args.eval_randomization_mode).strip().lower() not in {"full_range", "deterministic", "follow_curriculum"}:
        raise ValueError("--eval-randomization-mode must be one of: full_range, deterministic, follow_curriculum")
    if str(args.eval_randomization_mode).strip().lower() == "follow_curriculum" and not bool(args.curriculum_enable):
        print("[WARN] --eval-randomization-mode follow_curriculum is set but --curriculum-enable is off; fallback to full_range behavior.")
    if args.target_det_success is not None:
        if not (0.0 <= float(args.target_det_success) <= 1.0):
            raise ValueError("--target-det-success must be in [0, 1]")
        if int(args.eval_episodes_det) <= 0:
            raise ValueError("--target-det-success requires --eval-episodes-det > 0")
    if int(args.eval_freq) > 0 and int(args.eval_episodes_det) <= 0 and int(args.eval_episodes_sto) <= 0:
        raise ValueError("--eval-freq requires --eval-episodes-det > 0 or --eval-episodes-sto > 0")
    if bool(args.eval_async) and int(args.eval_freq) <= 0:
        raise ValueError("--eval-async requires --eval-freq > 0")
    if float(args.gate_rho_soft_start) < 0.0 or float(args.gate_rho_soft_start) > 1.0:
        raise ValueError("--gate-rho-soft-start must be in [0, 1]")
    if float(args.gate_rho_hard_start) < 0.0 or float(args.gate_rho_hard_start) > 1.0:
        raise ValueError("--gate-rho-hard-start must be in [0, 1]")
    if float(args.gate_rho_soft_start) >= float(args.gate_rho_hard_start):
        raise ValueError("--gate-rho-soft-start must be < --gate-rho-hard-start")
    if float(args.gate_rho_min_growth) < 0.0:
        raise ValueError("--gate-rho-min-growth must be >= 0")
    if int(args.gate_rho_growth_evals) <= 0:
        raise ValueError("--gate-rho-growth-evals must be >= 1")
    if not (0.0 <= float(args.gate_soft_nonzero_rate) <= 1.0):
        raise ValueError("--gate-soft-nonzero-rate must be in [0, 1]")
    if int(args.gate_no_rand_episodes_det) < 0 or int(args.gate_no_rand_episodes_sto) < 0:
        raise ValueError("--gate-no-rand-episodes-det/--gate-no-rand-episodes-sto must be >= 0")
    if bool(args.gate_enable):
        if not bool(args.curriculum_enable):
            raise ValueError("--gate-enable requires --curriculum-enable")
        if int(args.eval_freq) <= 0:
            raise ValueError("--gate-enable requires --eval-freq > 0")
        if int(args.eval_episodes_det) <= 0 or int(args.eval_episodes_sto) <= 0:
            raise ValueError("--gate-enable requires both --eval-episodes-det > 0 and --eval-episodes-sto > 0")
        if str(args.eval_randomization_mode).strip().lower() != "full_range":
            raise ValueError("--gate-enable currently requires --eval-randomization-mode full_range")
        if int(args.gate_no_rand_episodes_det) <= 0 or int(args.gate_no_rand_episodes_sto) <= 0:
            raise ValueError("--gate-enable requires --gate-no-rand-episodes-det > 0 and --gate-no-rand-episodes-sto > 0")
        if str(args.gate_stage).strip().lower() != "stage1":
            print("[WARN] --gate-stage is not stage1; stage1 rule is the only fully implemented rule in this version.")

    xml_path = os.path.expanduser(args.xml)
    outdir = os.path.expanduser(args.outdir)
    checkpoint_dir = os.path.expanduser(args.checkpoint_dir) if args.checkpoint_dir else os.path.join(outdir, "checkpoints")
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(os.path.join(outdir, "tb"), exist_ok=True)
    action_smoothing = not args.no_action_smoothing

    fallback = _parse_int_list(args.net_arch, name="--net-arch")
    pi_arch = _parse_int_list(args.pi_arch, name="--pi-arch") or fallback
    vf_arch = _parse_int_list(args.vf_arch, name="--vf-arch") or fallback
    if pi_arch is None or vf_arch is None:
        raise ValueError("Network arch parsing failed: check --net-arch / --pi-arch / --vf-arch")

    act_fn = _activation_from_name(args.activation)
    msd_scalar = _to_scalar_max_substep_delta(args.max_substep_delta)

    with open(os.path.join(outdir, "train_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False, default=_json_default)

    print("\n[CONFIG]")
    print(f"  xml               : {xml_path}")
    print(f"  outdir            : {outdir}")
    print(f"  n_envs            : {args.n_envs}")
    print(f"  total_timesteps   : {args.total_timesteps}")
    print(f"  max_substep_delta : {args.max_substep_delta} (env uses scalar={msd_scalar})")
    print(f"  pi_arch           : {pi_arch}")
    print(f"  vf_arch           : {vf_arch}")
    print(f"  mocap_collision_penalty : {args.mocap_collision_penalty}")
    print(f"  proximity_penalty_weight: {args.proximity_penalty_weight}")
    print(f"  proximity_threshold     : {args.proximity_threshold}")
    print(f"  action_smoothing        : {action_smoothing}")
    print(f"  action_smoothing_alpha  : {args.action_smoothing_alpha}")
    print(f"  stagnation_penalty_enable : {args.stagnation_penalty_enable}")
    print(f"  stagnation_progress_eps   : {args.stagnation_progress_eps}")
    print(f"  stagnation_mocap_disp_eps : {args.stagnation_mocap_disp_eps}")
    print(f"  stagnation_warmup_steps   : {args.stagnation_warmup_steps}")
    print(f"  stagnation_penalty_slope  : {args.stagnation_penalty_slope}")
    print(f"  stagnation_penalty_max    : {args.stagnation_penalty_max}")
    print(f"  progress_metric           : {args.progress_metric}")
    print(f"  distance_metric           : {args.distance_metric}")
    print(f"  distance_worst_alpha      : {args.distance_worst_alpha}")
    print(f"  near_success_closeness_mode: {args.near_success_closeness_mode}")
    print(f"  near_success_require_both : {args.near_success_require_both}")
    print(f"  near_success_once         : {args.near_success_once}")
    print(f"  imbalance_penalty_weight  : {args.imbalance_penalty_weight}")
    print(f"  resume_mode             : {args.resume_mode}")
    print(f"  resume_override_hparams : {args.resume_override_hparams}")
    print(f"  checkpoint_freq         : {args.checkpoint_freq}")
    print(f"  checkpoint_dir          : {checkpoint_dir}")
    print(f"  checkpoint_prefix       : {args.checkpoint_prefix}")
    print(f"  checkpoint_keep_last    : {args.checkpoint_keep_last}")
    print(f"  curriculum_enable       : {args.curriculum_enable}")
    print(f"  curriculum_update_every : {args.curriculum_update_every}")
    print(f"  curriculum_r_init       : {args.curriculum_r_init}")
    print(f"  curriculum_r_step       : {args.curriculum_r_step}")
    print(f"  curriculum_sr_high      : {args.curriculum_sr_high}")
    print(f"  curriculum_sr_low       : {args.curriculum_sr_low}")
    print(f"  curriculum_smooth_width : {args.curriculum_smooth_width}")
    print(f"  eval_async              : {args.eval_async}")
    print(f"  eval_randomization_mode : {args.eval_randomization_mode}")
    print(f"  eval_async_device       : {args.eval_async_device}")
    print(f"  eval_async_max_pending  : {args.eval_async_max_pending}")
    print(f"  gate_enable             : {args.gate_enable}")
    print(f"  gate_stage              : {args.gate_stage}")
    print(f"  gate_rho_soft_start     : {args.gate_rho_soft_start}")
    print(f"  gate_rho_hard_start     : {args.gate_rho_hard_start}")
    print(f"  gate_rho_min_growth     : {args.gate_rho_min_growth}")
    print(f"  gate_rho_growth_evals   : {args.gate_rho_growth_evals}")
    print(f"  gate_soft_nonzero_rate  : {args.gate_soft_nonzero_rate}")
    print(f"  gate_no_rand_episodes_det : {args.gate_no_rand_episodes_det}")
    print(f"  gate_no_rand_episodes_sto : {args.gate_no_rand_episodes_sto}")
    print(f"  align_rope_on_reset     : {args.align_rope_on_reset}")
    print(f"  reset_settle_steps      : {args.reset_settle_steps}")
    print(f"  max_reset_tries         : {args.max_reset_tries}")
    print(f"  reset_interp_steps      : {args.reset_interp_steps}")
    print(f"  degradation_monitor_enable : {not args.no_degradation_monitor}")
    print(f"  degradation_patience       : {args.degradation_patience}")
    print(f"  degradation_distance_worse_ratio : {args.degradation_distance_worse_ratio}")
    print(f"  degradation_no_improve_limit     : {args.degradation_no_improve_limit}")
    print(f"  degradation_skipped_alert_threshold: {args.degradation_skipped_alert_threshold}")
    print(f"  progress_bar      : {args.progress_bar}\n")

    _smoke_test_env(
        xml_path=xml_path,
        frame_skip=args.frame_skip,
        action_scale=args.action_scale,
        max_steps=args.max_steps,
        max_substep_delta_scalar=msd_scalar,
        mocap_collision_penalty=args.mocap_collision_penalty,
        proximity_penalty_weight=args.proximity_penalty_weight,
        proximity_threshold=args.proximity_threshold,
        align_rope_on_reset=args.align_rope_on_reset,
        success_thresh=args.success_thresh,
        side_consistency_check=args.side_consistency_check,
        side_consistency_penalty=args.side_consistency_penalty,
        side_consistency_expand=args.side_consistency_expand,
        side_consistency_terminate=args.side_consistency_terminate,
        obs_include_mocap_abs=not args.no_obs_mocap_abs,
        action_smoothing=action_smoothing,
        action_smoothing_alpha=args.action_smoothing_alpha,
        stagnation_penalty_enable=args.stagnation_penalty_enable,
        stagnation_progress_eps=args.stagnation_progress_eps,
        stagnation_mocap_disp_eps=args.stagnation_mocap_disp_eps,
        stagnation_warmup_steps=args.stagnation_warmup_steps,
        stagnation_penalty_slope=args.stagnation_penalty_slope,
        stagnation_penalty_max=args.stagnation_penalty_max,
        progress_metric=args.progress_metric,
        distance_metric=args.distance_metric,
        distance_worst_alpha=args.distance_worst_alpha,
        near_success_closeness_mode=args.near_success_closeness_mode,
        near_success_require_both=args.near_success_require_both,
        near_success_once=args.near_success_once,
        imbalance_penalty_weight=args.imbalance_penalty_weight,
        reset_settle_steps=args.reset_settle_steps,
        max_reset_tries=args.max_reset_tries,
        reset_interp_steps=args.reset_interp_steps,
    )

    print("[INFO] Spawning environments... (Windows + many envs may take a while)")
    print(f"[INFO] Randomization flags: goals={args.randomize_goals}, obstacles={args.randomize_obstacles}, mocap_init={args.randomize_mocap_init}")
    print(f"[INFO] Observation flags: mocap_abs={not args.no_obs_mocap_abs}, mocap_kin={not args.no_obs_mocap_kin}")
    print(f"[INFO] Observation clipping: delta_clip={args.obs_delta_clip}")
    env_fns = [
        make_env_fn(
            rank=i,
            seed=args.seed,
            xml_path=xml_path,
            frame_skip=args.frame_skip,
            action_scale=args.action_scale,
            max_steps=args.max_steps,
            max_substep_delta_scalar=msd_scalar,
            randomize_goals=args.randomize_goals,
            randomize_obstacles=args.randomize_obstacles,
            randomize_mocap_init=args.randomize_mocap_init,
            align_rope_on_reset=args.align_rope_on_reset,
            rope_rect_terminate=not args.no_rope_terminate,
            mocap_contact_terminate=not args.no_mocap_terminate,
            obs_include_mocap_abs=not args.no_obs_mocap_abs,
            obs_include_mocap_kin=not args.no_obs_mocap_kin,
            obs_delta_clip=args.obs_delta_clip,
            mocap_collision_penalty=args.mocap_collision_penalty,
            proximity_penalty_weight=args.proximity_penalty_weight,
            proximity_threshold=args.proximity_threshold,
            success_thresh=args.success_thresh,
            side_consistency_check=args.side_consistency_check,
            side_consistency_penalty=args.side_consistency_penalty,
            side_consistency_expand=args.side_consistency_expand,
            side_consistency_terminate=args.side_consistency_terminate,
            action_smoothing=action_smoothing,
            action_smoothing_alpha=args.action_smoothing_alpha,
            stagnation_penalty_enable=args.stagnation_penalty_enable,
            stagnation_progress_eps=args.stagnation_progress_eps,
            stagnation_mocap_disp_eps=args.stagnation_mocap_disp_eps,
            stagnation_warmup_steps=args.stagnation_warmup_steps,
            stagnation_penalty_slope=args.stagnation_penalty_slope,
            stagnation_penalty_max=args.stagnation_penalty_max,
            progress_metric=args.progress_metric,
            distance_metric=args.distance_metric,
            distance_worst_alpha=args.distance_worst_alpha,
            near_success_closeness_mode=args.near_success_closeness_mode,
            near_success_require_both=args.near_success_require_both,
            near_success_once=args.near_success_once,
            imbalance_penalty_weight=args.imbalance_penalty_weight,
            reset_settle_steps=args.reset_settle_steps,
            max_reset_tries=args.max_reset_tries,
            reset_interp_steps=args.reset_interp_steps,
        )
        for i in range(args.n_envs)
    ]

    base_venv = SubprocVecEnv(env_fns, start_method="spawn")

    # VecNormalize handling: prefer loading stats when provided
    if args.load_vecnorm:
        venv = VecNormalize.load(os.path.expanduser(args.load_vecnorm), base_venv)
        venv.training = True
    elif args.norm_obs or args.norm_reward:
        venv = VecNormalize(
            base_venv,
            norm_obs=bool(args.norm_obs),
            norm_reward=bool(args.norm_reward),
            clip_obs=float(args.clip_obs),
        )
    else:
        venv = base_venv

    resume_strategy = "scratch"
    if args.load_model:
        load_model_path = os.path.expanduser(args.load_model)
        if args.resume_mode == "policy_transfer" and args.resume_override_hparams:
            src_model = PPO.load(load_model_path, env=venv, device=args.device)
            model = _build_model_from_args(
                args=args,
                venv=venv,
                act_fn=act_fn,
                pi_arch=pi_arch,
                vf_arch=vf_arch,
                outdir=outdir,
            )
            # Policy-transfer mode should migrate network weights, not optimizer states.
            src_params = src_model.get_parameters()
            transfer_params = {k: v for k, v in src_params.items() if "optimizer" not in k}
            model.set_parameters(transfer_params, exact_match=False)
            model.tensorboard_log = os.path.join(outdir, "tb")
            resume_strategy = "policy_transfer_override"
            del src_model
        elif args.resume_mode == "policy_transfer":
            model = PPO.load(load_model_path, env=venv, device=args.device)
            model.tensorboard_log = os.path.join(outdir, "tb")
            resume_strategy = "policy_transfer_full_load"
        else:
            model = PPO.load(load_model_path, env=venv, device=args.device)
            model.tensorboard_log = os.path.join(outdir, "tb")
            resume_strategy = "full_load"
            if args.resume_override_hparams:
                print("[WARN] --resume-mode full_load ignores CLI PPO hyperparameter overrides. Use policy_transfer to override.")
    else:
        model = _build_model_from_args(
            args=args,
            venv=venv,
            act_fn=act_fn,
            pi_arch=pi_arch,
            vf_arch=vf_arch,
            outdir=outdir,
        )

    log_std_param = getattr(model.policy, "log_std", None)
    if isinstance(log_std_param, th.nn.Parameter):
        if args.log_std_init is not None:
            with th.no_grad():
                log_std_param.fill_(float(args.log_std_init))
        if args.log_std_min is not None or args.log_std_max is not None:
            lo = float(args.log_std_min) if args.log_std_min is not None else -float("inf")
            hi = float(args.log_std_max) if args.log_std_max is not None else float("inf")
            with th.no_grad():
                log_std_param.clamp_(min=lo, max=hi)

    effective = _effective_hparams_snapshot(model, args=args, resume_strategy=resume_strategy)
    effective_path = os.path.join(outdir, "effective_hparams.json")
    with open(effective_path, "w", encoding="utf-8") as f:
        json.dump(effective, f, indent=2, ensure_ascii=False, default=_json_default)
    print("[INFO] Effective PPO hyperparameters:")
    print(f"  resume_strategy : {effective['resume_strategy']}")
    print(f"  learning_rate   : {effective['learning_rate']}")
    print(f"  ent_coef        : {effective['ent_coef']}")
    print(f"  n_epochs        : {effective['n_epochs']}")
    print(f"  clip_range      : {effective['clip_range']}")
    if "policy_log_std_mean" in effective:
        print(
            f"  policy_log_std  : mean={effective['policy_log_std_mean']:.6f}, "
            f"min={effective['policy_log_std_min']:.6f}, max={effective['policy_log_std_max']:.6f}"
        )

    callbacks: list[BaseCallback] = []
    if args.progress_bar:
        callbacks.append(TqdmProgressBarCallback(args.total_timesteps, desc="PPO", color=args.bar_color))
    curriculum_cb: Optional[SuccessRateCurriculumCallback] = None
    if bool(args.curriculum_enable):
        curriculum_cb = SuccessRateCurriculumCallback(
            update_every_episodes=int(args.curriculum_update_every),
            r_init=float(args.curriculum_r_init),
            r_step=float(args.curriculum_r_step),
            sr_high=float(args.curriculum_sr_high),
            sr_low=float(args.curriculum_sr_low),
            smooth_width=float(args.curriculum_smooth_width),
            verbose=int(args.verbose),
        )
        callbacks.append(curriculum_cb)

    use_policy_control = any(
        [
            args.log_std_init is not None,
            args.log_std_min is not None,
            args.log_std_max is not None,
            int(args.freeze_log_std_after) > 0,
            args.ent_coef_final is not None,
        ]
    )
    if use_policy_control:
        callbacks.append(
            LogStdControlCallback(
                total_timesteps=int(args.total_timesteps),
                log_std_init=args.log_std_init,
                log_std_min=args.log_std_min,
                log_std_max=args.log_std_max,
                freeze_log_std_after=int(args.freeze_log_std_after),
                ent_coef_init=float(args.ent_coef),
                ent_coef_final=args.ent_coef_final,
            )
        )

    if int(args.checkpoint_freq) > 0:
        callbacks.append(
            PeriodicCheckpointCallback(
                checkpoint_freq=int(args.checkpoint_freq),
                checkpoint_dir=checkpoint_dir,
                checkpoint_prefix=str(args.checkpoint_prefix),
                checkpoint_keep_last=int(args.checkpoint_keep_last),
            )
        )

    eval_cb: Optional[DeterministicEvalCallback] = None
    use_eval = int(args.eval_freq) > 0 and (int(args.eval_episodes_det) > 0 or int(args.eval_episodes_sto) > 0)
    if use_eval:
        eval_randomization_mode = str(args.eval_randomization_mode).strip().lower()
        if eval_randomization_mode == "follow_curriculum" and curriculum_cb is None:
            eval_randomization_mode = "full_range"
        curriculum_best_select = bool(curriculum_cb is not None)
        no_rand_probe_for_eval = bool(args.gate_enable) or bool(curriculum_best_select)
        no_rand_eps_det = int(args.gate_no_rand_episodes_det)
        no_rand_eps_sto = int(args.gate_no_rand_episodes_sto)
        if no_rand_probe_for_eval:
            if no_rand_eps_det <= 0:
                no_rand_eps_det = int(max(1, args.eval_episodes_det))
            if no_rand_eps_sto <= 0:
                no_rand_eps_sto = int(max(1, args.eval_episodes_sto))
        eval_kwargs: dict[str, Any] = dict(
            outdir=outdir,
            xml_path=xml_path,
            eval_freq=int(args.eval_freq),
            eval_episodes_det=int(args.eval_episodes_det),
            eval_episodes_sto=int(args.eval_episodes_sto),
            eval_n_envs=int(args.eval_n_envs),
            eval_seed=int(args.eval_seed),
            frame_skip=int(args.frame_skip),
            action_scale=float(args.action_scale),
            max_steps=int(args.max_steps),
            max_substep_delta_scalar=float(msd_scalar),
            randomize_goals=bool(args.randomize_goals),
            randomize_obstacles=bool(args.randomize_obstacles),
            randomize_mocap_init=bool(args.randomize_mocap_init),
            align_rope_on_reset=bool(args.align_rope_on_reset),
            rope_rect_terminate=bool(not args.no_rope_terminate),
            mocap_contact_terminate=bool(not args.no_mocap_terminate),
            obs_include_mocap_abs=bool(not args.no_obs_mocap_abs),
            obs_include_mocap_kin=bool(not args.no_obs_mocap_kin),
            obs_delta_clip=float(args.obs_delta_clip),
            mocap_collision_penalty=float(args.mocap_collision_penalty),
            proximity_penalty_weight=float(args.proximity_penalty_weight),
            proximity_threshold=float(args.proximity_threshold),
            success_thresh=float(args.success_thresh),
            side_consistency_check=bool(args.side_consistency_check),
            side_consistency_penalty=float(args.side_consistency_penalty),
            side_consistency_expand=float(args.side_consistency_expand),
            side_consistency_terminate=bool(args.side_consistency_terminate),
            action_smoothing=bool(action_smoothing),
            action_smoothing_alpha=float(args.action_smoothing_alpha),
            stagnation_penalty_enable=bool(args.stagnation_penalty_enable),
            stagnation_progress_eps=float(args.stagnation_progress_eps),
            stagnation_mocap_disp_eps=float(args.stagnation_mocap_disp_eps),
            stagnation_warmup_steps=int(args.stagnation_warmup_steps),
            stagnation_penalty_slope=float(args.stagnation_penalty_slope),
            stagnation_penalty_max=float(args.stagnation_penalty_max),
            progress_metric=str(args.progress_metric),
            distance_metric=str(args.distance_metric),
            distance_worst_alpha=float(args.distance_worst_alpha),
            near_success_closeness_mode=str(args.near_success_closeness_mode),
            near_success_require_both=bool(args.near_success_require_both),
            near_success_once=bool(args.near_success_once),
            imbalance_penalty_weight=float(args.imbalance_penalty_weight),
            reset_settle_steps=int(args.reset_settle_steps),
            max_reset_tries=int(args.max_reset_tries),
            reset_interp_steps=int(args.reset_interp_steps),
            eval_randomization_mode=str(eval_randomization_mode),
            curriculum_callback=curriculum_cb,
            target_det_success=args.target_det_success,
            target_det_consecutive=int(args.target_det_consecutive),
            degradation_monitor_enable=bool(not args.no_degradation_monitor),
            degradation_patience=int(args.degradation_patience),
            degradation_distance_worse_ratio=float(args.degradation_distance_worse_ratio),
            degradation_no_improve_limit=int(args.degradation_no_improve_limit),
            degradation_skipped_alert_threshold=int(args.degradation_skipped_alert_threshold),
            gate_require_no_rand=bool(no_rand_probe_for_eval),
            gate_no_rand_episodes_det=int(no_rand_eps_det),
            gate_no_rand_episodes_sto=int(no_rand_eps_sto),
        )
        if curriculum_best_select:
            print(
                "[INFO] Best-model selection mode: curriculum_rho "
                "(hard no-rand constraints + rho_min primary objective)."
            )
        if bool(args.eval_async):
            eval_kwargs["eval_async_device"] = str(args.eval_async_device)
            eval_kwargs["eval_async_max_pending"] = int(args.eval_async_max_pending)
            eval_cb = AsyncDeterministicEvalCallback(**eval_kwargs)
            callbacks.append(eval_cb)
        else:
            eval_cb = DeterministicEvalCallback(**eval_kwargs)
            callbacks.append(eval_cb)

    if bool(args.gate_enable):
        if curriculum_cb is None:
            raise RuntimeError("Internal error: gate callback requires curriculum callback, but it is missing.")
        if eval_cb is None:
            raise RuntimeError("Internal error: gate callback requires eval callback, but it is missing.")
        callbacks.append(
            RhoGateDecisionCallback(
                outdir=outdir,
                stage=str(args.gate_stage),
                curriculum_callback=curriculum_cb,
                eval_callback=eval_cb,
                rho_soft_start=float(args.gate_rho_soft_start),
                rho_hard_start=float(args.gate_rho_hard_start),
                rho_min_growth=float(args.gate_rho_min_growth),
                rho_growth_evals=int(args.gate_rho_growth_evals),
                soft_nonzero_rate=float(args.gate_soft_nonzero_rate),
                verbose=int(args.verbose),
            )
        )

    callback: Optional[BaseCallback]
    if len(callbacks) == 0:
        callback = None
    elif len(callbacks) == 1:
        callback = callbacks[0]
    else:
        callback = CallbackList(callbacks)

    model.learn(
        total_timesteps=int(args.total_timesteps),
        log_interval=int(args.log_interval),
        callback=callback,
    )

    model_path = os.path.join(outdir, "ppo_rope")
    model.save(model_path)
    if isinstance(venv, VecNormalize):
        venv.save(os.path.join(outdir, "vecnorm.pkl"))

    print(f"\nSaved model: {model_path}.zip")
    try:
        venv.close()
    except Exception:
        pass

if __name__ == "__main__":
    main()

