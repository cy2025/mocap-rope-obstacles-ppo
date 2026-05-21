"""
Evaluate + render a trained PPO policy in MuJoCo viewer (single-env, no VecEnv stepping).

Why this version:
- Avoids DummyVecEnv auto-reset (which causes double-reset and re-randomization).
- Allows clean per-episode seeding and disabling randomization for replay.
- Still supports VecNormalize (obs normalization) via vecnorm.pkl.

Example:
  python eval_render_ppo_rope.py --xml ./simulation_env/world(box_cable).xml --model runs/ppo_rope.zip --vecnorm runs/vecnorm.pkl --no-rand --episodes 5

Notes:
- If you always see the same trajectory:
    1) remove --deterministic (stochastic actions)
    2) or enable varying reset seeds (--reset-seed) IF your env uses randomness on reset
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, Optional, Tuple

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rope_mocap_env import RopeMocapAvoidEnv


def _normalize_vis_flag_name(name: str) -> str:
    return str(name).strip().lower().replace("-", "").replace("_", "")


def _available_vis_flags() -> Dict[str, int]:
    out: Dict[str, int] = {}
    for attr in dir(mujoco.mjtVisFlag):
        if not attr.startswith("mjVIS_"):
            continue
        try:
            out[_normalize_vis_flag_name(attr[len("mjVIS_"):])] = int(getattr(mujoco.mjtVisFlag, attr))
        except Exception:
            continue
    return out


def _parse_viewer_disabled_vis_flags(spec: str | None) -> tuple[int, ...]:
    if spec is None:
        return ()
    text = str(spec).strip()
    if text == "":
        return ()
    if _normalize_vis_flag_name(text) in {"none", "off", "false", "no"}:
        return ()

    available = _available_vis_flags()
    resolved: list[int] = []
    unknown: list[str] = []
    for raw_name in text.split(","):
        key = _normalize_vis_flag_name(raw_name)
        if key == "":
            continue
        flag_idx = available.get(key, None)
        if flag_idx is None:
            unknown.append(str(raw_name).strip())
            continue
        if flag_idx not in resolved:
            resolved.append(int(flag_idx))
    if unknown:
        choices = ", ".join(sorted(available.keys()))
        raise ValueError(
            "Unknown --viewer-disable-vis name(s): "
            + ", ".join(unknown)
            + f". Available names: {choices}"
        )
    return tuple(resolved)


def _force_show_sites(viewer, *, force_all_flags: bool, disabled_vis_flags: tuple[int, ...] = ()) -> None:
    """Keep site visibility; optionally force all vis flags on every frame."""
    if viewer is None:
        return
    if force_all_flags:
        try:
            viewer.opt.flags[:] = 1
        except Exception:
            try:
                for i in range(len(viewer.opt.flags)):
                    viewer.opt.flags[i] = 1
            except Exception:
                pass
        for idx in disabled_vis_flags:
            try:
                viewer.opt.flags[int(idx)] = 0
            except Exception:
                pass
    else:
        # Respect user-chosen viewer flags (e.g. hide force/constraint lines),
        # but keep site visibility for goals and debugging markers.
        try:
            viewer.opt.flags[int(mujoco.mjtVisFlag.mjVIS_SITE)] = 1
        except Exception:
            pass
    try:
        viewer.opt.sitegroup[:] = 1
    except Exception:
        pass


def _parse_max_substep_delta(x: float | None) -> float | None:
    """Treat <=0 as disabled (None)."""
    if x is None:
        return None
    x = float(x)
    return None if x <= 0.0 else x


def _parse_max_substep_delta_from_config(x: Any) -> float | None:
    """Coerce train_config max_substep_delta into eval scalar semantics."""
    if x is None:
        return None
    if isinstance(x, (list, tuple, np.ndarray)):
        vals: list[float] = []
        for v in x:
            try:
                vals.append(float(v))
            except Exception:
                continue
        if len(vals) == 0:
            return None
        return _parse_max_substep_delta(float(np.max(np.asarray(vals, dtype=np.float64))))
    try:
        return _parse_max_substep_delta(float(x))
    except Exception:
        return None


def _to_bool(v: Any, default: bool = False) -> bool:
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return bool(int(v))
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"1", "true", "yes", "y", "on"}:
            return True
        if s in {"0", "false", "no", "n", "off"}:
            return False
    return bool(default)


def _collect_cli_flags(argv: list[str]) -> set[str]:
    flags: set[str] = set()
    for tok in argv:
        if isinstance(tok, str) and tok.startswith("--"):
            flags.add(tok.split("=", 1)[0])
    return flags


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    try:
        af = float(a)
        bf = float(b)
        return bool(np.isclose(af, bf, rtol=1e-6, atol=1e-9))
    except Exception:
        return a == b


def _load_train_config(path: str) -> Dict[str, Any]:
    p = os.path.expanduser(path)
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"--train-config must point to a JSON object file: {p}")
    return data


def _resolve_required_artifact_path(
    raw_path: str,
    *,
    arg_name: str,
    artifact_kind: str,
    train_cfg: Optional[Dict[str, Any]] = None,
) -> str:
    p = os.path.expanduser(str(raw_path))
    if os.path.isfile(p):
        return p

    abs_path = os.path.abspath(p)
    parent = os.path.dirname(abs_path)
    base = os.path.basename(abs_path)
    alt_names = {
        "model": ("best_det_model.zip", "ppo_rope.zip"),
        "vecnorm": ("best_det_vecnorm.pkl", "vecnorm.pkl"),
    }.get(str(artifact_kind), ())

    hints: list[str] = []
    if os.path.isdir(parent):
        existing = [name for name in alt_names if os.path.isfile(os.path.join(parent, name))]
        if existing:
            hints.append(
                "available in the same run folder: "
                + ", ".join(os.path.join(parent, name) for name in existing)
            )
    if (
        isinstance(train_cfg, dict)
        and int(train_cfg.get("eval_freq", 0) or 0) == 0
        and base.startswith("best_det_")
    ):
        hints.append(
            "train_config.json has eval_freq=0, so this run does not auto-save best_det_* artifacts"
        )

    msg = f"{arg_name} file not found: {p}"
    if hints:
        msg += "\nHints:\n- " + "\n- ".join(hints)
    raise FileNotFoundError(msg)


def _summarize_radius_group(
    env: RopeMocapAvoidEnv,
    *,
    enabled: bool,
    get_method: str,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "enabled": bool(enabled),
        "current_r": None,
        "max_r": None,
    }
    if not bool(enabled):
        return out
    try:
        info = getattr(env, get_method)()
    except Exception:
        return out
    if not (isinstance(info, tuple) and len(info) >= 2):
        return out

    r_list = info[0] if isinstance(info[0], list) else []
    r_max_list = info[1] if isinstance(info[1], list) else []
    cur_vals: list[float] = []
    max_vals: list[float] = []
    for v in r_list:
        try:
            fv = float(v)
        except Exception:
            continue
        if np.isfinite(fv):
            cur_vals.append(float(fv))
    for v in r_max_list:
        try:
            fv = float(v)
        except Exception:
            continue
        if np.isfinite(fv):
            max_vals.append(float(fv))

    if len(cur_vals) > 0:
        out["current_r"] = float(min(cur_vals))
    if len(max_vals) > 0:
        out["max_r"] = float(min(max_vals))
    return out


def _is_success(info: Dict[str, Any], env: RopeMocapAvoidEnv) -> bool:
    """
    Decide success using info['d0'], info['d1'] and env.success_thresh.
    Fall back to info['success'] if present.
    """
    if isinstance(info, dict) and ("success" in info):
        return bool(info["success"])

    thr = float(getattr(env, "success_thresh", 0.02))
    d0 = info.get("d0", None) if isinstance(info, dict) else None
    d1 = info.get("d1", None) if isinstance(info, dict) else None
    if d0 is None or d1 is None:
        return False
    try:
        return (float(d0) < thr) and (float(d1) < thr)
    except Exception:
        return False


def _get_failure_reason(
    info: Dict[str, Any],
    truncated: bool,
    *,
    boundary_terminate: bool,
    mocap_contact_terminate: bool,
    rope_rect_terminate: bool,
    rope_len_terminate: bool,
) -> str:
    """
    Determine the reason for episode termination.
    """
    if not isinstance(info, dict):
        return "unknown"
    
    # Check terminating conditions only (respect current eval switches).
    # This avoids reporting non-terminating collisions as failure reasons.
    if bool(boundary_terminate) and info.get("boundary_hit", False):
        return "boundary_collision"
    if bool(mocap_contact_terminate) and info.get("mocap_hit_obstacle", False):
        return "mocap_collision"
    if info.get("rope_break", False):
        return "rope_break"
    if bool(rope_rect_terminate) and info.get("rope_rect_hit", False):
        return "rope_collision"
    if bool(rope_len_terminate) and info.get("rope_len_hard_violation", False):
        return "rope_length_violation"
    if info.get("order_violation", False):
        return "order_violation"
    if truncated:
        return "max_steps_reached"
    if info.get("unstable", False):
        return "unstable_or_invalid_info"
    d0 = info.get("d0", None)
    d1 = info.get("d1", None)
    if d0 is None or d1 is None:
        return "unstable_or_invalid_info"
    try:
        if (not np.isfinite(float(d0))) or (not np.isfinite(float(d1))):
            return "unstable_or_invalid_info"
    except Exception:
        return "unstable_or_invalid_info"
    
    # If terminated but not truncated and no violations, assume success attempt
    return "distance_not_reached"


def _gym_step(env, action):
    """
    Compatible with gymnasium (5-return) and gym (4-return).
    Returns: obs, reward(float), done(bool), info(dict)
    """
    out = env.step(action)
    if isinstance(out, tuple) and len(out) == 5:
        obs, reward, terminated, truncated, info = out
        done = bool(terminated) or bool(truncated)
        return obs, float(reward), done, info
    elif isinstance(out, tuple) and len(out) == 4:
        obs, reward, done, info = out
        return obs, float(reward), bool(done), info
    else:
        raise RuntimeError(f"Unexpected env.step() return format: {type(out)} / len={len(out) if isinstance(out, tuple) else 'NA'}")


def _gym_reset(env, seed: Optional[int] = None):
    """
    Compatible with gymnasium (2-return) and gym (1-return).
    Returns: obs, info(dict)
    """
    try:
        out = env.reset(seed=seed)
    except TypeError:
        out = env.reset()

    if isinstance(out, tuple) and len(out) == 2:
        obs, info = out
        return obs, info
    else:
        # gym classic
        return out, {}


def _append_json_result(path: str, result: Dict[str, Any]) -> None:
    """
    Append result to json file in a compare-friendly layout:
      {"runs": [ {..}, {..}, ... ]}
    """
    payload: Dict[str, Any] = {"runs": [result]}
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                old = json.load(f)
            if isinstance(old, dict) and isinstance(old.get("runs"), list):
                payload = {"runs": old["runs"] + [result]}
            elif isinstance(old, dict):
                payload = {"runs": [old, result]}
        except Exception:
            payload = {"runs": [result]}
    outdir = os.path.dirname(path)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _reward_curve_arrays(
    rows: list[Dict[str, Any]],
    keys: list[str],
    *,
    kind: str,
    normalize: str,
) -> Dict[str, Any]:
    steps = np.asarray([int(r.get("episode_step", i + 1)) for i, r in enumerate(rows)], dtype=np.int64)
    raw: Dict[str, np.ndarray] = {}
    cumulative: Dict[str, np.ndarray] = {}
    base: Dict[str, np.ndarray] = {}
    for key in keys:
        vals = np.asarray([_to_float_safe(r.get(key, 0.0)) for r in rows], dtype=np.float64)
        raw[key] = vals
        cumulative[key] = np.cumsum(vals)
        base[key] = cumulative[key] if str(kind).lower() == "cumulative" else raw[key]

    norm_mode = str(normalize).lower()
    normalized: Dict[str, np.ndarray] = {}
    if norm_mode == "none":
        normalized = {k: v.copy() for k, v in base.items()}
    elif norm_mode == "global":
        global_scale = max([1e-12] + [float(np.nanmax(np.abs(v))) for v in base.values() if v.size > 0])
        normalized = {k: (v / global_scale) for k, v in base.items()}
    elif norm_mode == "per_series":
        for k, v in base.items():
            scale = float(np.nanmax(np.abs(v))) if v.size > 0 else 0.0
            normalized[k] = v / max(scale, 1e-12)
    else:
        raise ValueError(f"Unsupported reward curve normalization mode: {normalize}")

    return {
        "steps": steps,
        "raw": raw,
        "cumulative": cumulative,
        "base": base,
        "normalized": normalized,
    }


def _write_reward_curve_artifacts(
    *,
    rows: list[Dict[str, Any]],
    keys: list[str],
    plot_path: Optional[str],
    csv_path: Optional[str],
    json_path: Optional[str],
    kind: str,
    normalize: str,
    title: str,
) -> Dict[str, Any]:
    if len(rows) == 0:
        return {
            "enabled": True,
            "written": False,
            "reason": "no reward trace rows were collected",
        }

    arrays = _reward_curve_arrays(rows, keys, kind=kind, normalize=normalize)
    steps = arrays["steps"]
    episode_idx = int(rows[0].get("episode", 0))

    if csv_path is None and plot_path is not None:
        root, _ = os.path.splitext(os.path.expanduser(str(plot_path)))
        csv_path = root + ".csv"

    written: Dict[str, Any] = {
        "enabled": True,
        "written": True,
        "episode": episode_idx,
        "steps": int(len(rows)),
        "keys": list(keys),
        "kind": str(kind),
        "normalize": str(normalize),
        "plot_path": None,
        "csv_path": None,
        "json_path": None,
    }

    if csv_path is not None:
        csv_out = os.path.expanduser(str(csv_path))
        csv_dir = os.path.dirname(csv_out)
        if csv_dir:
            os.makedirs(csv_dir, exist_ok=True)
        fieldnames = ["episode", "step"]
        for key in keys:
            fieldnames.extend([f"raw_{key}", f"cumulative_{key}", f"normalized_{key}"])
        with open(csv_out, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for i in range(len(rows)):
                out_row: Dict[str, Any] = {
                    "episode": episode_idx,
                    "step": int(steps[i]),
                }
                for key in keys:
                    out_row[f"raw_{key}"] = float(arrays["raw"][key][i])
                    out_row[f"cumulative_{key}"] = float(arrays["cumulative"][key][i])
                    out_row[f"normalized_{key}"] = float(arrays["normalized"][key][i])
                writer.writerow(out_row)
        written["csv_path"] = csv_out

    if json_path is not None:
        json_out = os.path.expanduser(str(json_path))
        json_dir = os.path.dirname(json_out)
        if json_dir:
            os.makedirs(json_dir, exist_ok=True)
        payload = {
            "episode": episode_idx,
            "kind": str(kind),
            "normalize": str(normalize),
            "keys": list(keys),
            "steps": [int(x) for x in steps.tolist()],
            "raw": {k: [float(x) for x in arrays["raw"][k].tolist()] for k in keys},
            "cumulative": {k: [float(x) for x in arrays["cumulative"][k].tolist()] for k in keys},
            "normalized": {k: [float(x) for x in arrays["normalized"][k].tolist()] for k in keys},
        }
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        written["json_path"] = json_out

    if plot_path is not None:
        plot_out = os.path.expanduser(str(plot_path))
        plot_dir = os.path.dirname(plot_out)
        if plot_dir:
            os.makedirs(plot_dir, exist_ok=True)
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig_width = 12.0
            fig_height = 6.5 if len(keys) <= 11 else 8.0
            fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=160)
            for i, key in enumerate(keys):
                color = REWARD_LINE_COLORS[i % len(REWARD_LINE_COLORS)]
                ax.plot(
                    steps,
                    arrays["normalized"][key],
                    label=key,
                    linewidth=1.7,
                    color=color,
                )
            ax.axhline(0.0, color="0.25", linewidth=0.9)
            ax.set_xlabel("Step within episode")
            if str(normalize).lower() == "none":
                ylabel = f"{kind} reward"
            elif str(normalize).lower() == "global":
                ylabel = f"Normalized {kind} reward (global max-abs)"
            else:
                ylabel = f"Normalized {kind} reward (per-series max-abs)"
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, alpha=0.28, linewidth=0.7)
            ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
            fig.tight_layout()
            fig.savefig(plot_out, bbox_inches="tight")
            plt.close(fig)
            written["plot_path"] = plot_out
        except Exception as exc:
            written["plot_error"] = str(exc)
            print(f"[WARN] Failed to write reward curve plot: {exc}")

    return written


REWARD_BAR_KEYS_MAJOR = [
    "total",
    "progress",
    "distance",
    "step",
    "control",
    "boundary",
    "extra_total",
    "boundary_terminate",
    "rope_len_terminate",
    "near_success",
    "success_terminal",
]

REWARD_BAR_KEYS_FINE = [
    "total",
    "progress",
    "distance",
    "step",
    "control",
    "boundary",
    "boundary_terminate",
    "rope_len_terminate",
    "near_success",
    "success_terminal",
    "extra_rope_len_soft",
    "extra_mocap_collision",
    "extra_rope_site_collision",
    "extra_proximity",
    "extra_order",
    "extra_side_consistency",
    "extra_imbalance",
    "extra_stagnation",
]

REWARD_FIG_ANCHORS = [
    "bottom_left",
    "bottom_center",
    "bottom_right",
    "top_left",
    "top_center",
    "top_right",
]

# High-contrast palette for legend text and bars (avoid near-black colors on dark pane).
REWARD_LINE_COLORS = [
    (1.00, 0.25, 0.25),  # red
    (0.25, 1.00, 0.25),  # green
    (0.25, 0.45, 1.00),  # blue
    (0.95, 0.95, 0.35),  # yellow
    (1.00, 0.45, 0.95),  # magenta
    (0.35, 1.00, 1.00),  # cyan
    (1.00, 0.65, 0.25),  # orange
    (0.65, 1.00, 0.35),  # lime
    (0.65, 0.75, 1.00),  # indigo-ish
    (1.00, 0.55, 0.55),  # salmon
    (0.55, 1.00, 0.55),  # mint
    (0.55, 0.65, 1.00),  # cornflower
    (1.00, 0.90, 0.55),  # warm yellow
    (0.90, 0.55, 1.00),  # violet
    (0.55, 1.00, 0.90),  # aqua-mint
    (1.00, 0.75, 0.40),  # amber
]


def _to_float_safe(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return 0.0


def _extract_reward_terms(info: Dict[str, Any]) -> Dict[str, float]:
    if not isinstance(info, dict):
        return {}
    raw = info.get("reward_terms", None)
    if not isinstance(raw, dict):
        return {}
    return {str(k): _to_float_safe(v) for k, v in raw.items()}


def _reward_bar_keys(granularity: str) -> list[str]:
    return REWARD_BAR_KEYS_FINE if str(granularity).lower() == "fine" else REWARD_BAR_KEYS_MAJOR


def _create_reward_bar_figure(granularity: str) -> tuple[mujoco.MjvFigure, list[str]]:
    keys = _reward_bar_keys(granularity)
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.flg_barplot = 1
    fig.flg_legend = 0
    fig.flg_extend = 0
    fig.linewidth = 3.0
    fig.gridsize[0] = max(1, len(keys))
    fig.gridsize[1] = 8
    fig.title = f"reward terms ({granularity})"
    fig.xlabel = "term index"
    fig.yformat = "%.3f"
    fig.textrgb[0] = 0.95
    fig.textrgb[1] = 0.95
    fig.textrgb[2] = 0.95
    fig.range[0, 0] = -0.5
    fig.range[0, 1] = float(max(0, len(keys) - 1)) + 0.5
    fig.range[1, 0] = -1.0
    fig.range[1, 1] = 1.0
    for i, k in enumerate(keys):
        if i >= len(fig.linename):
            break
        fig.linename[i] = str(k)[:99]
        rgb = REWARD_LINE_COLORS[i % len(REWARD_LINE_COLORS)]
        fig.linergb[i, 0] = float(rgb[0])
        fig.linergb[i, 1] = float(rgb[1])
        fig.linergb[i, 2] = float(rgb[2])
    return fig, keys


def _create_reward_legend_figure(keys: list[str]) -> mujoco.MjvFigure:
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.flg_barplot = 0
    fig.flg_legend = 1
    fig.flg_extend = 0
    fig.flg_ticklabel[0] = 0
    fig.flg_ticklabel[1] = 0
    fig.linewidth = 3.0
    fig.gridwidth = 0.0
    fig.gridsize[0] = 1
    fig.gridsize[1] = 1
    fig.title = "reward names"
    fig.xlabel = ""
    fig.yformat = ""
    fig.textrgb[0] = 0.95
    fig.textrgb[1] = 0.95
    fig.textrgb[2] = 0.95
    fig.panergba[0] = 0.02
    fig.panergba[1] = 0.02
    fig.panergba[2] = 0.02
    fig.panergba[3] = 0.75
    fig.legendrgba[0] = 0.02
    fig.legendrgba[1] = 0.02
    fig.legendrgba[2] = 0.02
    fig.legendrgba[3] = 0.75
    fig.range[0, 0] = 0.0
    fig.range[0, 1] = 1.0
    fig.range[1, 0] = 0.0
    fig.range[1, 1] = 1.0
    for i, k in enumerate(keys):
        if i >= len(fig.linename):
            break
        fig.linename[i] = str(k)[:99]
        rgb = REWARD_LINE_COLORS[i % len(REWARD_LINE_COLORS)]
        fig.linergb[i, 0] = float(rgb[0])
        fig.linergb[i, 1] = float(rgb[1])
        fig.linergb[i, 2] = float(rgb[2])
        # Keep tiny horizontal segment so legend entries remain active.
        fig.linepnt[i] = 2
        fig.linedata[i, 0] = 0.0
        fig.linedata[i, 1] = float(i)
        fig.linedata[i, 2] = 1.0
        fig.linedata[i, 3] = float(i)
    return fig


def _reward_figure_rect(viewport, anchor: str, n_terms: int) -> mujoco.MjrRect:
    vp_w = int(viewport.width)
    vp_h = int(viewport.height)
    w = int(max(560, int(vp_w * 0.46)))
    # Leave enough vertical space for legend entries in fine mode.
    h_min_by_terms = int(180 + max(0, n_terms) * 13)
    h = int(max(260, int(vp_h * 0.32), h_min_by_terms))
    margin = 12
    x_left = margin
    x_center = max(margin, int((vp_w - w) * 0.5))
    x_right = max(margin, vp_w - w - margin)
    y_bottom = margin
    y_top = max(margin, vp_h - h - margin)
    anchor_map = {
        "bottom_left": (x_left, y_bottom),
        "bottom_center": (x_center, y_bottom),
        "bottom_right": (x_right, y_bottom),
        "top_left": (x_left, y_top),
        "top_center": (x_center, y_top),
        "top_right": (x_right, y_top),
    }
    x, y = anchor_map.get(anchor, anchor_map["bottom_center"])
    return mujoco.MjrRect(int(x), int(y), int(w), int(h))


def _split_reward_rect(base_rect: mujoco.MjrRect) -> tuple[mujoco.MjrRect, Optional[mujoco.MjrRect]]:
    gap = 8
    legend_w = max(230, int(base_rect.width * 0.34))
    bar_w = int(base_rect.width - legend_w - gap)
    if bar_w < 220:
        return base_rect, None
    bar_rect = mujoco.MjrRect(int(base_rect.left), int(base_rect.bottom), int(bar_w), int(base_rect.height))
    leg_rect = mujoco.MjrRect(
        int(base_rect.left + bar_w + gap),
        int(base_rect.bottom),
        int(base_rect.width - bar_w - gap),
        int(base_rect.height),
    )
    return bar_rect, leg_rect


def _update_reward_bar_figure(
    viewer,
    fig: mujoco.MjvFigure,
    legend_fig: Optional[mujoco.MjvFigure],
    keys: list[str],
    values: list[float],
    y_abs: float,
    anchor: str,
) -> None:
    if viewer is None:
        return
    y_abs = float(max(1e-3, y_abs))
    fig.range[1, 0] = -y_abs
    fig.range[1, 1] = y_abs
    for i in range(100):
        fig.linepnt[i] = 0
    # flg_barplot uses GL_LINES: each "bar" needs two points (x, y0) and (x, y1).
    for i, val in enumerate(values):
        if i >= 100:
            break
        fig.linepnt[i] = 2
        fig.linedata[i, 0] = float(i)
        fig.linedata[i, 1] = 0.0
        fig.linedata[i, 2] = float(i)
        fig.linedata[i, 3] = float(val)
    base_rect = _reward_figure_rect(viewer.viewport, anchor=anchor, n_terms=len(keys))
    bar_rect, leg_rect = _split_reward_rect(base_rect)
    with viewer.lock():
        if legend_fig is None or leg_rect is None:
            viewer.set_figures((bar_rect, fig))
        else:
            viewer.set_figures([(bar_rect, fig), (leg_rect, legend_fig)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", type=str, required=True)
    parser.add_argument("--model", type=str, required=True, help="Path to SB3 model .zip")
    parser.add_argument("--vecnorm", type=str, default=None, help="Path to vecnorm.pkl (recommended if used in training)")
    parser.add_argument(
        "--train-config",
        type=str,
        default=None,
        help="Optional path to train_config.json. When provided, missing eval args are auto-aligned to training config.",
    )
    parser.add_argument("--episodes", type=int, default=5, help="Total episodes for evaluation statistics.")
    parser.add_argument("--render-episodes", type=int, default=None, help="Number of episodes to render in realtime (default: same as --episodes). Rest will run fast for statistics only.")
    parser.add_argument(
        "--no-render-episodes",
        type=int,
        default=None,
        help="From this episode index onward, disable rendering window entirely (episodes continue without viewer).",
    )
    parser.add_argument("--headless", action="store_true", help="Disable viewer and run evaluation in pure headless mode.")
    parser.add_argument(
        "--viewer-force-all-flags",
        dest="viewer_force_all_flags",
        action="store_true",
        default=True,
        help="Force all MuJoCo viewer vis flags on every frame (includes force/constraint lines).",
    )
    parser.add_argument(
        "--viewer-keep-user-flags",
        dest="viewer_force_all_flags",
        action="store_false",
        help="Do not override viewer flags; you can manually toggle force/constraint lines in MuJoCo UI.",
    )
    parser.add_argument(
        "--viewer-disable-vis",
        type=str,
        default="",
        help=(
            "Comma-separated MuJoCo viewer vis flags to force OFF while keeping the normal viewer style. "
            "Useful for hiding arrows/aux overlays only, e.g. constraint,joint or constraint,joint,contactforce."
        ),
    )
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to append evaluation results as JSON.")
    parser.add_argument("--show-reward-bars", action="store_true", help="Show per-step reward bars in MuJoCo viewer overlay.")
    parser.add_argument(
        "--reward-bars-granularity",
        type=str,
        default="major",
        choices=["major", "fine"],
        help="Reward bar granularity: major or fine (expands extra terms).",
    )
    parser.add_argument(
        "--reward-bars-y-max",
        type=float,
        default=None,
        help="Optional fixed absolute y-limit for reward bars. If omitted, use adaptive scaling.",
    )
    parser.add_argument(
        "--reward-bars-anchor",
        type=str,
        default="bottom_center",
        choices=REWARD_FIG_ANCHORS,
        help="Reward figure anchor in viewer. Runtime keys: 1-6 choose anchor, [ and ] cycle anchors.",
    )
    parser.add_argument(
        "--reward-curve-out",
        type=str,
        default=None,
        help="Optional PNG path for an offline reward-term line plot from one evaluated episode.",
    )
    parser.add_argument(
        "--reward-curve-csv-out",
        type=str,
        default=None,
        help="Optional CSV path for the reward-term trace. Defaults to the PNG path with .csv when --reward-curve-out is set.",
    )
    parser.add_argument(
        "--reward-curve-json-out",
        type=str,
        default=None,
        help="Optional JSON path for the reward-term trace arrays.",
    )
    parser.add_argument(
        "--reward-curve-episode",
        type=int,
        default=0,
        help="Zero-based evaluated episode index to record, or zero-based successful episode index with --reward-curve-success-only.",
    )
    parser.add_argument(
        "--reward-curve-success-only",
        action="store_true",
        help="Record the reward curve from the N-th successful episode instead of the N-th attempted episode.",
    )
    parser.add_argument(
        "--reward-curve-granularity",
        type=str,
        default="major",
        choices=["major", "fine"],
        help="Reward curve granularity: major or fine (expands extra terms).",
    )
    parser.add_argument(
        "--reward-curve-kind",
        type=str,
        default="cumulative",
        choices=["cumulative", "per_step"],
        help="Plot cumulative reward-term sums or per-step reward-term values.",
    )
    parser.add_argument(
        "--reward-curve-normalize",
        type=str,
        default="per_series",
        choices=["per_series", "global", "none"],
        help="Normalize reward curves per series, globally, or not at all.",
    )
    parser.add_argument(
        "--reward-curve-title",
        type=str,
        default=None,
        help="Optional title for the reward curve plot.",
    )
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic actions.")
    parser.add_argument("--frame-skip", type=int, default=8)
    parser.add_argument("--action-scale", type=float, default=0.001)
    parser.add_argument("--no-action-smoothing", action="store_true", help="Disable action smoothing (must match training for fair evaluation).")
    parser.add_argument("--action-smoothing-alpha", type=float, default=0.95, help="EMA alpha for action smoothing (must match training).")
    parser.add_argument("--max-steps", type=int, default=800)
    parser.add_argument("--mocap-collision-penalty", type=float, default=5.0, help="Non-terminating penalty when mocap collides with obstacles.")
    parser.add_argument("--rope-site-collision-penalty", type=float, default=2.0, help="Penalty when rope sites overlap obstacles (capped by mocap penalty).")
    parser.add_argument("--proximity-penalty-weight", type=float, default=1.0, help="Weight for quadratic proximity penalty near obstacles.")
    parser.add_argument("--proximity-threshold", type=float, default=0.1, help="Distance threshold (m) inside which proximity penalty applies.")
    parser.add_argument("--post-obstacle-penalty-scale", type=float, default=1.0, help="Scale obstacle-related penalties after passing obstacles (0 disables, 1 no change).")
    parser.add_argument("--post-obstacle-margin", type=float, default=0.02, help="Margin (m) beyond obstacle xmax to count as passed.")
    parser.add_argument("--success-thresh", type=float, default=0.05, help="Success threshold (m) for each endpoint to reach goal (must match training).")
    parser.add_argument("--progress-metric", type=str, default="sum", choices=["sum", "worst"], help="Metric used by progress term: sum(d0+d1) or worst(max(d0,d1)).")
    parser.add_argument("--distance-metric", type=str, default="sum", choices=["sum", "worst", "hybrid"], help="Metric used by distance penalty.")
    parser.add_argument("--distance-worst-alpha", type=float, default=0.8, help="Hybrid distance blend alpha for worst term.")
    parser.add_argument("--near-success-closeness-mode", type=str, default="avg", choices=["avg", "min"], help="Near-success closeness aggregation.")
    parser.add_argument("--near-success-require-both", action="store_true", help="Require both endpoints inside near-success threshold to grant near-success shaping.")
    parser.add_argument("--near-success-once", action="store_true", help="Grant near-success shaping only once per episode (first valid entry).")
    parser.add_argument("--imbalance-penalty-weight", type=float, default=0.0, help="Penalty weight for endpoint imbalance |d0-d1|.")

    parser.add_argument(
        "--max-substep-delta",
        type=float,
        default=None,
        help="Cap per-substep mocap XY delta norm (meters). None disables. <=0 treated as disabled.",
    )

    parser.add_argument(
        "--only-success",
        action="store_true",
        help="Only count successful episodes toward --episodes (skip failed ones).",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=200,
        help="Maximum attempted episodes when --only-success is used.",
    )

    parser.add_argument(
        "--reset-seed",
        type=int,
        default=None,
        help="Base seed for episode resets. If set, each trial uses seed+trial_id.",
    )

    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Sleep to approximate realtime based on model timestep (optional).",
    )

    # ---- NEW: disable randomization on replay ----
    parser.add_argument(
        "--no-rand",
        action="store_true",
        help="Disable ALL randomization on reset (goals/obstacles/mocap init).",
    )
    parser.add_argument("--no-rand-goals", action="store_true", help="Disable goal randomization.")
    parser.add_argument("--no-rand-obstacles", action="store_true", help="Disable obstacle randomization.")
    parser.add_argument("--no-rand-mocap", action="store_true", help="Disable mocap init randomization.")
    parser.add_argument(
        "--rand-radius",
        type=float,
        default=None,
        help="Optional global randomization radius r for eval (applied to enabled groups: goals/obstacles/mocap).",
    )
    parser.add_argument(
        "--no-align-rope-on-reset",
        action="store_true",
        help="Disable reset-time rope/mocap yaw alignment; keep XML mocap quat.",
    )

    # ---- NEW: disable strict termination conditions for cleaner replay ----
    parser.add_argument(
        "--no-terminate-on-boundary",
        action="store_true",
        help="Disable early termination when endpoint exits boundary (allow out-of-bounds movement).",
    )
    parser.add_argument(
        "--no-terminate-on-mocap-contact",
        action="store_true",
        help="Disable early termination when mocap collides with obstacle.",
    )
    parser.add_argument(
        "--no-terminate-on-rope-contact",
        action="store_true",
        help="Disable early termination when rope intersects obstacle.",
    )
    parser.add_argument(
        "--no-terminate-on-rope-len",
        action="store_true",
        help="Disable early termination when rope exceeds max length.",
    )
    parser.add_argument(
        "--no-strict-termination",
        action="store_true",
        help="Shorthand to disable ALL strict termination conditions (replay failed trajectories gracefully).",
    )
    
    # ---- Observation noise reduction (must match training config) ----
    parser.add_argument("--no-obs-mocap-abs", action="store_true", help="Exclude mocap absolute XY from observation (must match training)")
    parser.add_argument("--obs-delta-clip", type=float, default=1.0, help="Clip normalized delta-pos to [-clip, +clip] (must match training)")

    args = parser.parse_args()
    viewer_disabled_vis_flags = _parse_viewer_disabled_vis_flags(args.viewer_disable_vis)
    cli_flags = _collect_cli_flags(sys.argv[1:])
    train_cfg_path: Optional[str] = None
    train_cfg: Optional[Dict[str, Any]] = None
    train_cfg_applied: list[str] = []
    train_cfg_warnings: list[str] = []

    if args.train_config is not None:
        train_cfg_path = os.path.expanduser(str(args.train_config))
        train_cfg = _load_train_config(train_cfg_path)

        align_items = [
            ("frame_skip", "frame_skip", ("--frame-skip",), int),
            ("action_scale", "action_scale", ("--action-scale",), float),
            ("max_steps", "max_steps", ("--max-steps",), int),
            ("max_substep_delta", "max_substep_delta", ("--max-substep-delta",), _parse_max_substep_delta_from_config),
            ("no_obs_mocap_abs", "no_obs_mocap_abs", ("--no-obs-mocap-abs",), lambda v: _to_bool(v, default=False)),
            ("obs_delta_clip", "obs_delta_clip", ("--obs-delta-clip",), float),
            ("action_smoothing_alpha", "action_smoothing_alpha", ("--action-smoothing-alpha",), float),
            ("progress_metric", "progress_metric", ("--progress-metric",), lambda v: str(v)),
            ("distance_metric", "distance_metric", ("--distance-metric",), lambda v: str(v)),
            ("distance_worst_alpha", "distance_worst_alpha", ("--distance-worst-alpha",), float),
            ("near_success_closeness_mode", "near_success_closeness_mode", ("--near-success-closeness-mode",), lambda v: str(v)),
            ("near_success_require_both", "near_success_require_both", ("--near-success-require-both",), lambda v: _to_bool(v, default=False)),
            ("near_success_once", "near_success_once", ("--near-success-once",), lambda v: _to_bool(v, default=False)),
            ("imbalance_penalty_weight", "imbalance_penalty_weight", ("--imbalance-penalty-weight",), float),
            ("no_action_smoothing", "no_action_smoothing", ("--no-action-smoothing",), lambda v: _to_bool(v, default=False)),
            ("no_align_rope_on_reset", "align_rope_on_reset", ("--no-align-rope-on-reset",), lambda v: not _to_bool(v, default=True)),
            ("no_terminate_on_rope_contact", "no_rope_terminate", ("--no-terminate-on-rope-contact",), lambda v: _to_bool(v, default=False)),
            ("no_terminate_on_mocap_contact", "no_mocap_terminate", ("--no-terminate-on-mocap-contact",), lambda v: _to_bool(v, default=False)),
        ]

        for attr, cfg_key, flags, caster in align_items:
            if cfg_key not in train_cfg:
                continue
            try:
                cfg_val = caster(train_cfg.get(cfg_key))
            except Exception:
                continue
            if cfg_val is None:
                continue

            current_val = getattr(args, attr)
            explicit = any(flag in cli_flags for flag in flags)
            if explicit:
                if not _values_equal(current_val, cfg_val):
                    train_cfg_warnings.append(
                        f"{attr}: cli={current_val!r} differs from train_config[{cfg_key}]={cfg_val!r}; keeping cli value."
                    )
                continue

            if not _values_equal(current_val, cfg_val):
                setattr(args, attr, cfg_val)
                train_cfg_applied.append(f"{attr}={cfg_val!r}")

        if len(train_cfg_applied) > 0:
            print(f"[INFO] Applied {len(train_cfg_applied)} settings from --train-config: {train_cfg_path}")
            for item in train_cfg_applied:
                print(f"[INFO][train-config] {item}")
        if len(train_cfg_warnings) > 0:
            print(f"[WARN] Found {len(train_cfg_warnings)} train-config conflicts with explicit CLI args:")
            for msg in train_cfg_warnings:
                print(f"[WARN][train-config] {msg}")

    if args.reward_bars_y_max is not None and float(args.reward_bars_y_max) <= 0.0:
        raise ValueError("--reward-bars-y-max must be > 0 when provided")
    if int(args.reward_curve_episode) < 0:
        raise ValueError("--reward-curve-episode must be >= 0")
    if not (0.0 <= float(args.distance_worst_alpha) <= 1.0):
        raise ValueError("--distance-worst-alpha must be in [0, 1]")
    if float(args.imbalance_penalty_weight) < 0.0:
        raise ValueError("--imbalance-penalty-weight must be >= 0")
    if args.rand_radius is not None and float(args.rand_radius) < 0.0:
        raise ValueError("--rand-radius must be >= 0 when provided")
    msd = _parse_max_substep_delta(args.max_substep_delta)

    # Set render_episodes to episodes if not specified
    render_episodes = args.render_episodes if args.render_episodes is not None else args.episodes
    # Episode index to stop rendering window entirely
    no_render_after = args.no_render_episodes
    use_reward_curve = bool(args.reward_curve_out or args.reward_curve_csv_out or args.reward_curve_json_out)
    use_reward_bars = bool(args.show_reward_bars and not args.headless)
    if args.show_reward_bars and args.headless:
        print("[INFO] --show-reward-bars is ignored in --headless mode.")

    # Decide randomization switches
    rand_goals = not (args.no_rand or args.no_rand_goals)
    rand_obs = not (args.no_rand or args.no_rand_obstacles)
    rand_mocap = not (args.no_rand or args.no_rand_mocap)

    # Decide termination condition switches
    boundary_term = not (args.no_strict_termination or args.no_terminate_on_boundary)
    mocap_term = not (args.no_strict_termination or args.no_terminate_on_mocap_contact)
    rope_term = not (args.no_strict_termination or args.no_terminate_on_rope_contact)
    rope_len_term = not (args.no_strict_termination or args.no_terminate_on_rope_len)

    # If no randomization, use fixed goal_mode and deterministic reset for reproducibility
    goal_mode = "xml" if rand_goals else "fixed"
    deterministic = not (rand_goals or rand_obs or rand_mocap)

    # Create base env (single env, we step it directly to avoid VecEnv auto-reset)
    env = RopeMocapAvoidEnv(
        args.xml,
        frame_skip=args.frame_skip,
        action_scale=args.action_scale,
        max_steps=args.max_steps,
        max_substep_delta=msd,
        render_mode=None,
        randomize_goals=rand_goals,
        randomize_obstacles=rand_obs,
        randomize_mocap_init=rand_mocap,
        align_rope_on_reset=bool(not args.no_align_rope_on_reset),
        goal_mode=goal_mode,
        deterministic_reset=deterministic,
        # Replay-friendly: disable strict termination by default
        boundary_terminate=boundary_term,
        mocap_contact_terminate=mocap_term,
        rope_rect_terminate=rope_term,
        rope_len_terminate=rope_len_term,
        # Noise reduction settings (must match training)
        obs_include_mocap_abs=bool(not args.no_obs_mocap_abs),
        obs_delta_clip=args.obs_delta_clip,
        mocap_collision_penalty=args.mocap_collision_penalty,
        rope_site_collision_penalty=args.rope_site_collision_penalty,
        proximity_penalty_weight=args.proximity_penalty_weight,
        proximity_threshold=args.proximity_threshold,
        post_obstacle_penalty_scale=args.post_obstacle_penalty_scale,
        post_obstacle_margin=args.post_obstacle_margin,
        success_thresh=args.success_thresh,
        progress_metric=str(args.progress_metric),
        distance_metric=str(args.distance_metric),
        distance_worst_alpha=float(args.distance_worst_alpha),
        near_success_closeness_mode=str(args.near_success_closeness_mode),
        near_success_require_both=bool(args.near_success_require_both),
        near_success_once=bool(args.near_success_once),
        imbalance_penalty_weight=float(args.imbalance_penalty_weight),
        action_smoothing=bool(not args.no_action_smoothing),
        action_smoothing_alpha=float(args.action_smoothing_alpha),
        report_reward_terms=bool(args.show_reward_bars or use_reward_curve),
    )

    rand_radius_mode = "fixed_radius" if args.rand_radius is not None else "full_range"
    rand_radius_requested: Optional[float] = None if args.rand_radius is None else float(args.rand_radius)
    if rand_radius_requested is not None:
        if rand_obs:
            env.set_obstacle_random_radius(float(rand_radius_requested))
        if rand_goals:
            env.set_goals_random_radius(float(rand_radius_requested))
        if rand_mocap:
            env.set_mocaps_random_radius(float(rand_radius_requested))
        if not (rand_obs or rand_goals or rand_mocap):
            print("[WARN] --rand-radius is provided but all randomization groups are disabled; radius is ignored.")

    obs_radius_info = _summarize_radius_group(
        env,
        enabled=bool(rand_obs),
        get_method="get_obstacle_random_radius_info",
    )
    goals_radius_info = _summarize_radius_group(
        env,
        enabled=bool(rand_goals),
        get_method="get_goals_random_radius_info",
    )
    mocap_radius_info = _summarize_radius_group(
        env,
        enabled=bool(rand_mocap),
        get_method="get_mocaps_random_radius_info",
    )

    print("[INFO] Randomization radius mode:")
    print(f"  mode            : {rand_radius_mode}")
    print(f"  requested_r     : {rand_radius_requested}")
    print(
        "  obstacles       : "
        f"enabled={obs_radius_info['enabled']}, current_r={obs_radius_info['current_r']}, max_r={obs_radius_info['max_r']}"
    )
    print(
        "  goals           : "
        f"enabled={goals_radius_info['enabled']}, current_r={goals_radius_info['current_r']}, max_r={goals_radius_info['max_r']}"
    )
    print(
        "  mocap           : "
        f"enabled={mocap_radius_info['enabled']}, current_r={mocap_radius_info['current_r']}, max_r={mocap_radius_info['max_r']}"
    )
    print("[INFO] Viewer flags:")
    print(f"  force_all_flags : {bool(args.viewer_force_all_flags)}")
    print(f"  disable_vis     : {str(args.viewer_disable_vis).strip() or '(none)'}")

    # Optional VecNormalize loader for OBS normalization
    vnorm: Optional[VecNormalize] = None
    if args.vecnorm is not None:
        # We need a VecEnv instance to load, but we won't step it (only use normalize_obs).
        tmp_venv = DummyVecEnv([lambda: env])
        vecnorm_path = _resolve_required_artifact_path(
            args.vecnorm,
            arg_name="--vecnorm",
            artifact_kind="vecnorm",
            train_cfg=train_cfg,
        )
        vnorm = VecNormalize.load(vecnorm_path, tmp_venv)
        vnorm.training = False
        vnorm.norm_reward = False

    # Load PPO model
    model_path = _resolve_required_artifact_path(
        args.model,
        arg_name="--model",
        artifact_kind="model",
        train_cfg=train_cfg,
    )
    model = PPO.load(model_path)

    # Print configuration info
    if args.no_strict_termination or args.no_terminate_on_boundary or args.no_terminate_on_mocap_contact or args.no_terminate_on_rope_contact or args.no_terminate_on_rope_len:
        print("\n[INFO] Termination conditions:")
        print(f"  boundary_terminate:       {boundary_term}")
        print(f"  mocap_contact_terminate:  {mocap_term}")
        print(f"  rope_rect_terminate:      {rope_term}")
        print(f"  rope_len_terminate:       {rope_len_term}")
        print()
    # Viewer uses same model/data
    m = env.model
    d = env.data

    # realtime dt
    dt = None
    try:
        dt = float(m.opt.timestep) * float(args.frame_skip)
    except Exception:
        dt = None

    def obs_for_policy(obs_raw):
        """Apply VecNormalize obs normalization if provided."""
        if vnorm is None:
            return obs_raw
        # VecNormalize expects batch shape (n_envs, ...)
        obs_b = np.asarray(obs_raw)
        obs_b = obs_b[None, ...]
        obs_n = vnorm.normalize_obs(obs_b)
        return obs_n[0]

    def reset_trial(trial_id: int):
        seed = None
        if args.reset_seed is not None:
            seed = int(args.reset_seed) + int(trial_id)
        obs_raw, info = _gym_reset(env, seed=seed)
        return obs_raw, info

    # initial reset
    obs_raw, _ = reset_trial(0)
    obs = obs_for_policy(obs_raw)

    successes = 0
    trials = 0
    ep_ret = 0.0
    ep_len = 0

    # Track success rate
    success_count = 0
    total_episodes = 0
    failure_reason_counts: Dict[str, int] = {}
    d0_values: list[float] = []
    d1_values: list[float] = []
    ep_len_values: list[int] = []
    ep_ret_values: list[float] = []
    reward_fig: Optional[mujoco.MjvFigure] = None
    reward_legend_fig: Optional[mujoco.MjvFigure] = None
    reward_keys: list[str] = []
    reward_y_abs_adaptive = 1.0
    last_reward_values: list[float] = []
    if use_reward_bars:
        reward_fig, reward_keys = _create_reward_bar_figure(args.reward_bars_granularity)
        reward_legend_fig = _create_reward_legend_figure(reward_keys)
        last_reward_values = [0.0 for _ in reward_keys]
    reward_curve_keys = _reward_bar_keys(args.reward_curve_granularity)
    reward_curve_rows: list[Dict[str, Any]] = []
    reward_curve_episode_rows: list[Dict[str, Any]] = []

    viewer_state = {"paused": False}
    reward_anchor_order = list(REWARD_FIG_ANCHORS)
    reward_anchor_idx = reward_anchor_order.index(str(args.reward_bars_anchor))
    viewer_state["reward_anchor"] = reward_anchor_order[reward_anchor_idx]

    def _viewer_key_callback(keycode: int) -> None:
        # Passive viewer disables built-in simulation Pause/Run buttons.
        # Provide a custom pause toggle: SPACE or P.
        nonlocal reward_anchor_idx
        if int(keycode) in (32, ord("p"), ord("P")):
            viewer_state["paused"] = not viewer_state["paused"]
            print(f"[VIEWER] paused={viewer_state['paused']} (toggle with SPACE/P)")
        if not use_reward_bars:
            return
        # 1..6 switch figure anchors directly.
        if int(keycode) in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6")):
            reward_anchor_idx = int(keycode) - ord("1")
            reward_anchor_idx = int(np.clip(reward_anchor_idx, 0, len(reward_anchor_order) - 1))
            viewer_state["reward_anchor"] = reward_anchor_order[reward_anchor_idx]
            print(f"[VIEWER] reward figure anchor -> {viewer_state['reward_anchor']}")
            return
        # [ and ] cycle anchors.
        if int(keycode) == ord("["):
            reward_anchor_idx = (reward_anchor_idx - 1) % len(reward_anchor_order)
            viewer_state["reward_anchor"] = reward_anchor_order[reward_anchor_idx]
            print(f"[VIEWER] reward figure anchor -> {viewer_state['reward_anchor']}")
            return
        if int(keycode) == ord("]"):
            reward_anchor_idx = (reward_anchor_idx + 1) % len(reward_anchor_order)
            viewer_state["reward_anchor"] = reward_anchor_order[reward_anchor_idx]
            print(f"[VIEWER] reward figure anchor -> {viewer_state['reward_anchor']}")
            return

    def _should_stop() -> bool:
        if args.only_success:
            if successes >= args.episodes:
                return True
            if trials >= args.max_trials:
                print(f"[WARN] Reached max trials={args.max_trials} before collecting enough successes.")
                return True
            return False
        return trials >= args.episodes

    def _run_loop(with_viewer: bool, viewer=None, stop_at_trial: Optional[int] = None) -> None:
        nonlocal obs_raw, obs, successes, trials, ep_ret, ep_len, success_count, total_episodes
        nonlocal failure_reason_counts, d0_values, d1_values, ep_len_values, ep_ret_values
        nonlocal reward_y_abs_adaptive, last_reward_values
        nonlocal reward_curve_rows, reward_curve_episode_rows

        while True:
            if _should_stop():
                break
            if with_viewer:
                if stop_at_trial is not None and trials >= stop_at_trial:
                    break
                if viewer is not None and not viewer.is_running():
                    break

            if with_viewer and viewer is not None and viewer_state["paused"]:
                _force_show_sites(
                    viewer,
                    force_all_flags=bool(args.viewer_force_all_flags),
                    disabled_vis_flags=viewer_disabled_vis_flags,
                )
                if use_reward_bars and reward_fig is not None:
                    if args.reward_bars_y_max is not None:
                        y_abs = float(args.reward_bars_y_max)
                    else:
                        frame_abs = max([1e-3] + [abs(v) for v in last_reward_values])
                        reward_y_abs_adaptive = max(frame_abs * 1.2, reward_y_abs_adaptive * 0.92, 1e-3)
                        y_abs = reward_y_abs_adaptive
                    _update_reward_bar_figure(
                        viewer,
                        reward_fig,
                        reward_legend_fig,
                        reward_keys,
                        last_reward_values,
                        y_abs,
                        anchor=str(viewer_state["reward_anchor"]),
                    )
                viewer.sync()
                time.sleep(0.01)
                continue

            # predict action
            action, _ = model.predict(obs, deterministic=args.deterministic)

            # step env directly
            obs_raw, reward, done, info = _gym_step(env, action)

            ep_ret += float(reward)
            ep_len += 1
            step_info = info if isinstance(info, dict) else {}
            if use_reward_curve and (not bool(args.reward_curve_success_only)) and trials == int(args.reward_curve_episode):
                terms = _extract_reward_terms(step_info)
                row: Dict[str, Any] = {
                    "episode": int(trials),
                    "episode_step": int(ep_len),
                    "reward": float(reward),
                }
                for key in reward_curve_keys:
                    row[key] = _to_float_safe(terms.get(key, 0.0))
                reward_curve_rows.append(row)
            elif use_reward_curve and bool(args.reward_curve_success_only):
                terms = _extract_reward_terms(step_info)
                row = {
                    "episode": int(trials),
                    "episode_step": int(ep_len),
                    "reward": float(reward),
                }
                for key in reward_curve_keys:
                    row[key] = _to_float_safe(terms.get(key, 0.0))
                reward_curve_episode_rows.append(row)

            # update viewer
            if with_viewer and viewer is not None:
                _force_show_sites(
                    viewer,
                    force_all_flags=bool(args.viewer_force_all_flags),
                    disabled_vis_flags=viewer_disabled_vis_flags,
                )
                if use_reward_bars and reward_fig is not None:
                    terms = _extract_reward_terms(step_info)
                    values = [_to_float_safe(terms.get(k, 0.0)) for k in reward_keys]
                    last_reward_values = values
                    if args.reward_bars_y_max is not None:
                        y_abs = float(args.reward_bars_y_max)
                    else:
                        frame_abs = max([1e-3] + [abs(v) for v in values])
                        reward_y_abs_adaptive = max(frame_abs * 1.2, reward_y_abs_adaptive * 0.92, 1e-3)
                        y_abs = reward_y_abs_adaptive
                    _update_reward_bar_figure(
                        viewer,
                        reward_fig,
                        reward_legend_fig,
                        reward_keys,
                        values,
                        y_abs,
                        anchor=str(viewer_state["reward_anchor"]),
                    )
                viewer.sync()

            # Only apply realtime rendering for the first render_episodes
            if with_viewer and trials < render_episodes:
                if args.realtime and dt is not None and dt > 0:
                    time.sleep(dt)
                else:
                    time.sleep(0.0)
            else:
                # Fast evaluation mode for statistics
                time.sleep(0.0)

            # prepare next obs
            obs = obs_for_policy(obs_raw)

            if done:
                ok = _is_success(info if isinstance(info, dict) else {}, env)
                # Get truncated status from step result
                truncated = ep_len >= env.max_steps
                failure_reason = _get_failure_reason(
                    info if isinstance(info, dict) else {},
                    truncated,
                    boundary_terminate=bool(boundary_term),
                    mocap_contact_terminate=bool(mocap_term),
                    rope_rect_terminate=bool(rope_term),
                    rope_len_terminate=bool(rope_len_term),
                )

                if (
                    use_reward_curve
                    and bool(args.reward_curve_success_only)
                    and ok
                    and successes == int(args.reward_curve_episode)
                    and len(reward_curve_rows) == 0
                ):
                    reward_curve_rows = [dict(r) for r in reward_curve_episode_rows]

                # Update statistics
                total_episodes += 1
                if ok:
                    success_count += 1
                else:
                    failure_reason_counts[failure_reason] = failure_reason_counts.get(failure_reason, 0) + 1
                if isinstance(info, dict):
                    d0_values.append(float(info.get("d0", np.nan)))
                    d1_values.append(float(info.get("d1", np.nan)))
                else:
                    d0_values.append(float("nan"))
                    d1_values.append(float("nan"))
                ep_len_values.append(int(ep_len))
                ep_ret_values.append(float(ep_ret))

                if args.only_success:
                    if ok:
                        msg = (
                            f"[SUCCESS {successes}] trial={trials} return={ep_ret:.3f}, len={ep_len}, "
                            f"d0={info.get('d0') if isinstance(info, dict) else None}, "
                            f"d1={info.get('d1') if isinstance(info, dict) else None}"
                        )
                        print(msg)
                        successes += 1
                    else:
                        msg = (
                            f"[FAIL] trial={trials} return={ep_ret:.3f}, len={ep_len}, "
                            f"d0={info.get('d0') if isinstance(info, dict) else None}, "
                            f"d1={info.get('d1') if isinstance(info, dict) else None}, "
                            f"reason={failure_reason}"
                        )
                        print(msg)
                else:
                    msg = (
                        f"[Episode {trials}] return={ep_ret:.3f}, len={ep_len}, success={ok}, "
                        f"d0={info.get('d0') if isinstance(info, dict) else None}, "
                        f"d1={info.get('d1') if isinstance(info, dict) else None}, "
                        f"reason={failure_reason if not ok else 'success'}"
                    )
                    print(msg)
                    if with_viewer and trials == render_episodes - 1:
                        print(f"\n[INFO] First {render_episodes} episode(s) rendered in realtime. Continuing evaluation in fast mode for statistics...\n")
                    if with_viewer and stop_at_trial is not None and trials == stop_at_trial - 1:
                        print(f"\n[INFO] Rendering window will close after episode {trials}. Continuing evaluation without rendering...\n")

                trials += 1
                obs_raw, _ = reset_trial(trials)
                obs = obs_for_policy(obs_raw)
                ep_ret = 0.0
                ep_len = 0
                reward_curve_episode_rows = []

    # Phase 1: run with viewer (render window)
    render_stop = None
    if no_render_after is not None:
        render_stop = max(0, int(no_render_after))

    if args.headless:
        _run_loop(with_viewer=False, viewer=None, stop_at_trial=None)
    else:
        with mujoco.viewer.launch_passive(m, d, key_callback=_viewer_key_callback) as viewer:
            _force_show_sites(
                viewer,
                force_all_flags=bool(args.viewer_force_all_flags),
                disabled_vis_flags=viewer_disabled_vis_flags,
            )
            print("[VIEWER] passive mode: built-in Pause button is disabled. Use SPACE/P to pause or resume.")
            if use_reward_bars:
                print(
                    "[VIEWER] reward figure move: 1..6 = BL/BC/BR/TL/TC/TR, [ and ] = cycle anchors."
                )
            viewer.sync()
            _run_loop(with_viewer=True, viewer=viewer, stop_at_trial=render_stop)

        # Phase 2: continue without viewer if requested
        if render_stop is not None and not _should_stop():
            if trials < render_stop:
                # If window closed early by user, do not continue.
                pass
            else:
                _run_loop(with_viewer=False, viewer=None, stop_at_trial=None)

    # Print summary statistics
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    result: Dict[str, Any] = {
        "model": args.model,
        "vecnorm": args.vecnorm,
        "train_config": train_cfg_path,
        "train_config_applied": train_cfg_applied,
        "train_config_conflicts": train_cfg_warnings,
        "rand_radius_requested": rand_radius_requested,
        "rand_radius_mode": rand_radius_mode,
        "effective_random_radius": {
            "obstacles": obs_radius_info,
            "goals": goals_radius_info,
            "mocap": mocap_radius_info,
        },
        "deterministic": bool(args.deterministic),
        "headless": bool(args.headless),
        "viewer_force_all_flags": bool(args.viewer_force_all_flags),
        "viewer_disable_vis": str(args.viewer_disable_vis),
        "show_reward_bars": bool(args.show_reward_bars),
        "reward_bars_granularity": str(args.reward_bars_granularity),
        "reward_bars_anchor": str(args.reward_bars_anchor),
        "reward_curve_requested": bool(use_reward_curve),
        "reward_curve_episode": int(args.reward_curve_episode),
        "reward_curve_success_only": bool(args.reward_curve_success_only),
        "reward_curve_granularity": str(args.reward_curve_granularity),
        "reward_curve_kind": str(args.reward_curve_kind),
        "reward_curve_normalize": str(args.reward_curve_normalize),
        "progress_metric": str(args.progress_metric),
        "distance_metric": str(args.distance_metric),
        "distance_worst_alpha": float(args.distance_worst_alpha),
        "near_success_closeness_mode": str(args.near_success_closeness_mode),
        "near_success_require_both": bool(args.near_success_require_both),
        "near_success_once": bool(args.near_success_once),
        "imbalance_penalty_weight": float(args.imbalance_penalty_weight),
        "episodes_requested": int(args.episodes),
        "total_episodes": int(total_episodes),
    }
    if total_episodes > 0:
        success_rate = (success_count / total_episodes) * 100
        print(f"Total Episodes:   {total_episodes}")
        print(f"Successful:       {success_count}")
        print(f"Failed:           {total_episodes - success_count}")
        print(f"Success Rate:     {success_rate:.1f}% ({success_count}/{total_episodes})")
        ep_len_arr = np.asarray(ep_len_values, dtype=np.float64)
        ep_ret_arr = np.asarray(ep_ret_values, dtype=np.float64)
        d0_arr = np.asarray(d0_values, dtype=np.float64)
        d1_arr = np.asarray(d1_values, dtype=np.float64)
        mean_len = float(np.nanmean(ep_len_arr)) if ep_len_values else float("nan")
        mean_ret = float(np.nanmean(ep_ret_arr)) if ep_ret_values else float("nan")
        mean_d0 = float(np.nanmean(d0_arr)) if d0_values else float("nan")
        mean_d1 = float(np.nanmean(d1_arr)) if d1_values else float("nan")
        std_len = float(np.nanstd(ep_len_arr, ddof=1)) if len(ep_len_values) > 1 else float("nan")
        std_ret = float(np.nanstd(ep_ret_arr, ddof=1)) if len(ep_ret_values) > 1 else float("nan")
        print(f"Mean Ep Len:      {mean_len:.2f}")
        print(f"Std Ep Len:       {std_len:.2f}")
        print(f"Mean Ep Return:   {mean_ret:.3f}")
        print(f"Std Ep Return:    {std_ret:.3f}")
        print(f"Mean Final d0/d1: {mean_d0:.4f} / {mean_d1:.4f}")
        if failure_reason_counts:
            print("Failure Reasons:")
            for k in sorted(failure_reason_counts.keys()):
                print(f"  {k}: {failure_reason_counts[k]}")

        result.update(
            {
                "successful": int(success_count),
                "failed": int(total_episodes - success_count),
                "success_rate": float(success_count / total_episodes),
                "mean_ep_len": mean_len,
                "std_ep_len": std_len,
                "mean_ep_return": mean_ret,
                "std_ep_return": std_ret,
                "mean_final_d0": mean_d0,
                "mean_final_d1": mean_d1,
                "ep_lengths": [int(x) for x in ep_len_values],
                "ep_returns": [float(x) for x in ep_ret_values],
                "final_d0_values": [float(x) for x in d0_values],
                "final_d1_values": [float(x) for x in d1_values],
                "failure_reasons": failure_reason_counts,
            }
        )
    else:
        print("No episodes completed.")
        result.update(
            {
                "successful": 0,
                "failed": 0,
                "success_rate": 0.0,
                "mean_ep_len": None,
                "std_ep_len": None,
                "mean_ep_return": None,
                "std_ep_return": None,
                "mean_final_d0": None,
                "mean_final_d1": None,
                "ep_lengths": [],
                "ep_returns": [],
                "final_d0_values": [],
                "final_d1_values": [],
                "failure_reasons": {},
            }
        )
    print("="*60)
    print("Finished.")

    if use_reward_curve:
        curve_title = args.reward_curve_title
        if curve_title is None:
            curve_title = (
                f"Reward terms, episode {int(args.reward_curve_episode)} "
                f"({args.reward_curve_kind}, {args.reward_curve_normalize})"
            )
        curve_info = _write_reward_curve_artifacts(
            rows=reward_curve_rows,
            keys=reward_curve_keys,
            plot_path=args.reward_curve_out,
            csv_path=args.reward_curve_csv_out,
            json_path=args.reward_curve_json_out,
            kind=str(args.reward_curve_kind),
            normalize=str(args.reward_curve_normalize),
            title=str(curve_title),
        )
        result["reward_curve"] = curve_info
        if curve_info.get("written", False):
            if curve_info.get("plot_path"):
                print(f"[INFO] Wrote reward curve plot to: {curve_info['plot_path']}")
            if curve_info.get("csv_path"):
                print(f"[INFO] Wrote reward curve CSV to: {curve_info['csv_path']}")
            if curve_info.get("json_path"):
                print(f"[INFO] Wrote reward curve JSON to: {curve_info['json_path']}")
        else:
            print(f"[WARN] Reward curve was not written: {curve_info.get('reason', 'unknown reason')}")

    if args.json_out:
        out_path = os.path.expanduser(args.json_out)
        _append_json_result(out_path, result)
        print(f"[INFO] Appended JSON result to: {out_path}")


if __name__ == "__main__":
    main()

#加载训练好的SB3-PPO模型，在MuJoCo可视化viewer回放策略，打印每个episode的回报,只显示成功的episode（可选），realtime渲染
