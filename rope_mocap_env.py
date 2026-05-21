#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rope_mocap_env.py

Rope mocap PPO environment (MuJoCo + Gymnasium)

Task:
- Control rope endpoints (mocap bodies 'box_start' and 'box_end') in XY plane
- Avoid obstacles
- Reach goals (DEFAULT: use XML sites goal0/goal1 world positions)

Extra constraints:
1) Rope length constraint: penalize if ||end-start|| > max_rope_length
2) Penalize if endpoint enters forbidden area OR boundary (clipped by xy_bounds)
3) Success reward larger when fewer steps are used
4) Penalize if endpoints swap order compared to initial (vertical order by Y)
5) Penalize if the segment between endpoints passes through forbidden area
6) (B) mocap/rope-vs-obstacle robust checks using expanded AABB in XY

Assumes XML contains:
- mocap bodies: box_start, box_end
- obstacle geoms: box_geom_0..2
- obstacle bodies: box_0..2
- rope geoms named G0.. (or generally starting with "G")
- goal sites: goal0, goal1

Optional:
- rope shape sites: cable_site_1..4 (if present, included in observation)

Fixes in this version:
- _obstacle_rects_xy(expand=...) is implemented (previously missing -> crash)
- reset() control flow fixed: successful sampling returns inside loop; fallback reachable
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces


DEFAULT_FIXED_GOALS_WORLD = (
    (0.95, 0.0),    # XML中定义的goal0位置
    (0.95, -0.2),   # XML中定义的goal1位置
)


# ---------------- small geometry helpers ----------------
def _safe_name2id(model: mujoco.MjModel, objtype, name: str) -> int:
    try:
        return int(mujoco.mj_name2id(model, objtype, name))
    except Exception:
        return -1


def _point_in_rect(p: np.ndarray, rect: tuple[float, float, float, float]) -> bool:
    x, y = float(p[0]), float(p[1])
    xmin, xmax, ymin, ymax = rect
    return (xmin <= x <= xmax) and (ymin <= y <= ymax)


def _seg_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    cx, cy = float(c[0]), float(c[1])
    dx, dy = float(d[0]), float(d[1])

    def orient(px, py, qx, qy, rx, ry) -> float:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    def on_seg(px, py, qx, qy, rx, ry) -> bool:
        return (min(px, qx) <= rx <= max(px, qx)) and (min(py, qy) <= ry <= max(py, qy))

    o1 = orient(ax, ay, bx, by, cx, cy)
    o2 = orient(ax, ay, bx, by, dx, dy)
    o3 = orient(cx, cy, dx, dy, ax, ay)
    o4 = orient(cx, cy, dx, dy, bx, by)

    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True

    eps = 1e-12
    if abs(o1) < eps and on_seg(ax, ay, bx, by, cx, cy):
        return True
    if abs(o2) < eps and on_seg(ax, ay, bx, by, dx, dy):
        return True
    if abs(o3) < eps and on_seg(cx, cy, dx, dy, ax, ay):
        return True
    if abs(o4) < eps and on_seg(cx, cy, dx, dy, bx, by):
        return True

    return False


def _segment_hits_rect(p0: np.ndarray, p1: np.ndarray, rect: tuple[float, float, float, float]) -> bool:
    xmin, xmax, ymin, ymax = rect

    if _point_in_rect(p0, rect) or _point_in_rect(p1, rect):
        return True

    a = np.array([xmin, ymin], dtype=np.float32)
    b = np.array([xmax, ymin], dtype=np.float32)
    c = np.array([xmax, ymax], dtype=np.float32)
    d = np.array([xmin, ymax], dtype=np.float32)

    if _seg_intersect(p0, p1, a, b):
        return True
    if _seg_intersect(p0, p1, b, c):
        return True
    if _seg_intersect(p0, p1, c, d):
        return True
    if _seg_intersect(p0, p1, d, a):
        return True
    return False


# ---------------- Env ----------------
class RopeMocapAvoidEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: str,
        *,
        frame_skip: int = 8,
        action_scale: float = 0.01,
        max_steps: int = 3000,
        xy_bounds: tuple[float, float, float, float] = (-2.0, 2.0, -2.0, 2.0),
        success_thresh: float = 0.05, # success threshold for each endpoint ,0.10到0.08到到0.06到0.05
        boundary_penalty: float = 0.1,
        boundary_terminate: bool = True,
        boundary_terminate_penalty: float = 5.0,
        # ===== B constraints =====
        mocap_contact_terminate: bool = True,
        mocap_contact_terminate_penalty: float = 20.0,
        rope_len_terminate: bool = False,
        rope_len_terminate_factor: float = 1.5,
        rope_len_terminate_penalty: float = 5.0,
        rope_rect_expand: float = 0.01,
        rope_rect_terminate: bool = True,
        rope_break_terminate: bool | None = None,
        rope_rect_terminate_penalty: float = 25.0,
        # ===== Proximity penalties =====
        proximity_penalty_weight: float = 1.0,
        proximity_threshold: float = 0.1,  # Distance threshold for proximity penalty
        mocap_collision_penalty: float = 5.0,  # Penalty when mocap collides with obstacles
        rope_site_collision_penalty: float = 2.0,  # Rope site collision penalty (should be <= mocap collision penalty)
        post_obstacle_penalty_scale: float = 1.0,  # Scale obstacle-related penalties after passing obstacles
        post_obstacle_margin: float = 0.02,  # Margin (m) beyond obstacle xmax to count as passed
        # ===== Observation extensions =====
        obs_include_mocap_abs: bool = True,
        obs_include_mocap_kin: bool = True,
        obs_include_rope_geoms: bool = True,
        obs_include_goal_abs: bool = True,
        # ===== Observation noise reduction =====
        # Note: vel/acc observation removed; use delta-pos normalized by action_scale
        obs_rope_geom_stride: int = 1,      # Sample every N-th rope geom (1=all, 2=half, 3=1/3)
        obs_delta_clip: float = 1.0,        # Clip normalized delta-pos to [-clip, clip]
        # ===== Reward shaping =====
        progress_weight: float = 100.0,     # Progress reward weight
        dist_weight: float = 0.2,
        ctrl_weight: float = 0.001,         # Control cost weight
        step_penalty: float = 0.001,
        success_reward: float = 400.0,  # Increased to emphasize completion
        success_speed_bonus: float = 50.0,  # Reduced to de-emphasize speed vs completion
        near_success_thresh: float = 0.08,  # Bonus when both endpoints are near goals (but not success)
        near_success_bonus: float = 5.0,    # Small shaping bonus for entering near-success zone
        progress_metric: str = "sum",       # sum|worst
        distance_metric: str = "sum",       # sum|worst|hybrid
        distance_worst_alpha: float = 0.8,  # used when distance_metric=hybrid
        near_success_closeness_mode: str = "avg",  # avg|min
        near_success_require_both: bool = False,
        near_success_once: bool = False,
        imbalance_penalty_weight: float = 0.0,     # penalty on |d0-d1|
        max_rope_length: float | None = None,
        max_rope_length_factor: float = 1.2,
        rope_len_penalty_weight: float = 1.0,
        extra_forbidden_rects: list[tuple[float, float, float, float]] | None = None,
        order_violation_penalty: float = 2.0,
        order_terminate: bool = False,
        order_eps: float = 1e-3,
        rope_site_names: list[str] | None = None,
        require_rope_sites: bool = False,
        qacc_fuse: float = 1e8,
        render_mode: str | None = None,
        goal_mode: str = "xml",
        fixed_goals_world: tuple[tuple[float, float], tuple[float, float]] | None = None,
        # ===== Action smoothing / delta cap =====
        action_smoothing: bool = True,
        action_smoothing_alpha: float = 0.95,
        max_substep_delta: float = 0.0002,
        include_prev_action: bool = True,
        # ===== stop-at-goal =====
        success_check_each_substep: bool = True,
        success_hold_substeps: int = 1,
        order_free_radius: float = 0.12,
        # ===== RANDOMIZATION =====
        randomize_goals: bool = False,
        goal_x_range: tuple[float, float] = (0.9, 1),
        goal_y_range: tuple[float, float] = (-0.30, 0.65),
        goal_pair_dist_range: tuple[float, float] = (0.1, 0.3),
        randomize_obstacles: bool = False,
        obstacle_x_range: tuple[float, float] = (0.30, 0.85),
        obstacle_y_range: tuple[float, float] = (-0.30, 0.65),
        obstacle_min_pair_dist: float = 0.34,
        randomize_mocap_init: bool = False,
        mocap_x_range: tuple[float, float] = (0.0, 0.25),
        mocap_y_range: tuple[float, float] = (-0.30, 0.65),
        mocap_pair_dist_range: tuple[float, float] = (0.16, 0.35),
        # ===== reset stability helpers =====
        align_rope_on_reset: bool = True,
        reset_settle_steps: int = 10,
        max_reset_tries: int = 2000,
        reset_interp_steps: int = 80,
        reset_qacc_fuse: float = 5e6,
        reset_clearance: float = 0.004,
        debug_reset: bool = False,
        deterministic_reset: bool = False,
        # ===== Side consistency check (prevent forking) =====
        side_consistency_check: bool = False,
        side_consistency_penalty: float = 15.0,
        side_consistency_expand: float = 0.02,
        side_consistency_terminate: bool = False,
        report_reward_terms: bool = False,
        # ===== Stagnation penalty (collision-zone stall only) =====
        stagnation_penalty_enable: bool = False,
        stagnation_progress_eps: float = 5e-4,
        stagnation_mocap_disp_eps: float = 2e-5,
        stagnation_warmup_steps: int = 60,
        stagnation_penalty_slope: float = 0.01,
        stagnation_penalty_max: float = 0.5,
    ):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.frame_skip = int(frame_skip)
        self.action_scale = float(action_scale)
        self.max_steps = int(max_steps)

        self.xmin, self.xmax, self.ymin, self.ymax = map(float, xy_bounds)
        self.success_thresh = float(success_thresh)

        self.boundary_penalty = float(boundary_penalty)
        self.boundary_terminate = bool(boundary_terminate)
        self.boundary_terminate_penalty = float(boundary_terminate_penalty)

        self.mocap_contact_terminate = bool(mocap_contact_terminate)
        self.mocap_contact_terminate_penalty = float(mocap_contact_terminate_penalty)

        self.rope_len_terminate = bool(rope_len_terminate)
        self.rope_len_terminate_factor = float(rope_len_terminate_factor)
        self.rope_len_terminate_penalty = float(rope_len_terminate_penalty)

        self.rope_rect_expand = float(rope_rect_expand)
        self.rope_rect_terminate = bool(rope_rect_terminate)
        self.rope_break_terminate = bool(self.rope_rect_terminate if rope_break_terminate is None else rope_break_terminate)
        self.rope_rect_terminate_penalty = float(rope_rect_terminate_penalty)

        self.proximity_penalty_weight = float(proximity_penalty_weight)
        self.proximity_threshold = float(proximity_threshold)
        self.mocap_collision_penalty = float(mocap_collision_penalty)
        self.rope_site_collision_penalty = float(rope_site_collision_penalty)
        self.post_obstacle_penalty_scale = float(max(0.0, post_obstacle_penalty_scale))
        self.post_obstacle_margin = float(max(0.0, post_obstacle_margin))

        self.obs_include_mocap_abs = bool(obs_include_mocap_abs)
        self.obs_include_mocap_kin = bool(obs_include_mocap_kin)
        self.obs_include_rope_geoms = bool(obs_include_rope_geoms)
        self.obs_include_goal_abs = bool(obs_include_goal_abs)

        # Observation settings (use delta-pos normalized by action_scale)
        self.obs_rope_geom_stride = int(max(1, obs_rope_geom_stride))
        self.obs_delta_clip = float(obs_delta_clip) if obs_delta_clip > 0 else None

        # delta-pos buffers (raw and normalized)
        self._mocap_delta_pos_xy = np.zeros((2, 2), dtype=np.float32)
        self._mocap_delta_pos_norm = np.zeros((2, 2), dtype=np.float32)

        self.progress_weight = float(progress_weight)
        self.dist_weight = float(dist_weight)
        self.ctrl_weight = float(ctrl_weight)
        self.step_penalty = float(step_penalty)
        self.success_reward = float(success_reward)
        self.success_speed_bonus = float(success_speed_bonus)
        self.near_success_thresh = float(near_success_thresh)
        self.near_success_bonus = float(near_success_bonus)
        self.progress_metric = str(progress_metric).strip().lower()
        if self.progress_metric not in ("sum", "worst"):
            raise ValueError("progress_metric must be one of: sum, worst")
        self.distance_metric = str(distance_metric).strip().lower()
        if self.distance_metric not in ("sum", "worst", "hybrid"):
            raise ValueError("distance_metric must be one of: sum, worst, hybrid")
        self.distance_worst_alpha = float(np.clip(distance_worst_alpha, 0.0, 1.0))
        self.near_success_closeness_mode = str(near_success_closeness_mode).strip().lower()
        if self.near_success_closeness_mode not in ("avg", "min"):
            raise ValueError("near_success_closeness_mode must be one of: avg, min")
        self.near_success_require_both = bool(near_success_require_both)
        self.near_success_once = bool(near_success_once)
        self.imbalance_penalty_weight = float(max(0.0, imbalance_penalty_weight))

        self.max_rope_length = None if max_rope_length is None else float(max_rope_length)
        self.max_rope_length_factor = float(max_rope_length_factor)
        self.rope_len_penalty_weight = float(rope_len_penalty_weight)

        self.extra_forbidden_rects = extra_forbidden_rects or []

        self.order_violation_penalty = float(order_violation_penalty)
        self.order_terminate = bool(order_terminate)
        self.order_eps = float(order_eps)

        self.side_consistency_check = bool(side_consistency_check)
        self.side_consistency_penalty = float(side_consistency_penalty)
        self.side_consistency_expand = float(side_consistency_expand)
        self.side_consistency_terminate = bool(side_consistency_terminate)
        self.report_reward_terms = bool(report_reward_terms)
        self.stagnation_penalty_enable = bool(stagnation_penalty_enable)
        self.stagnation_progress_eps = float(max(0.0, stagnation_progress_eps))
        self.stagnation_mocap_disp_eps = float(max(0.0, stagnation_mocap_disp_eps))
        self.stagnation_warmup_steps = int(max(1, stagnation_warmup_steps))
        self.stagnation_penalty_slope = float(max(0.0, stagnation_penalty_slope))
        self.stagnation_penalty_max = float(max(0.0, stagnation_penalty_max))

        self.qacc_fuse = float(qacc_fuse)
        self.render_mode = render_mode

        self.goal_mode = str(goal_mode).lower()
        if self.goal_mode not in ("xml", "fixed", "mirror", "auto"):
            raise ValueError("goal_mode must be one of: xml, fixed, mirror, auto")

        # Defer fixed goals init until goal sites are known (so we can default to XML site positions)
        self._fixed_goals_provided = fixed_goals_world
        self.fixed_goals_world = None

        self.action_smoothing = bool(action_smoothing)
        self.action_smoothing_alpha = float(action_smoothing_alpha)

        if max_substep_delta is None:
            self.max_substep_delta = None
        else:
            msd = float(max_substep_delta)
            self.max_substep_delta = None if msd <= 0.0 else msd

        self.include_prev_action = bool(include_prev_action)

        self.success_check_each_substep = bool(success_check_each_substep)
        self.success_hold_substeps = int(max(1, success_hold_substeps))
        self.order_free_radius = float(max(0.0, order_free_radius))
        self._success_hold = 0

        # randomization config
        self.randomize_goals = bool(randomize_goals)
        self.goal_x_range = tuple(map(float, goal_x_range))
        self.goal_y_range = tuple(map(float, goal_y_range))
        self.goal_pair_dist_range = tuple(map(float, goal_pair_dist_range))

        self.randomize_obstacles = bool(randomize_obstacles)
        self.obstacle_x_range = tuple(map(float, obstacle_x_range))
        self.obstacle_y_range = tuple(map(float, obstacle_y_range))
        self.obstacle_min_pair_dist = float(obstacle_min_pair_dist)

        self.randomize_mocap_init = bool(randomize_mocap_init)
        self.mocap_x_range = tuple(map(float, mocap_x_range))
        self.mocap_y_range = tuple(map(float, mocap_y_range))
        self.mocap_pair_dist_range = tuple(map(float, mocap_pair_dist_range))

        self.align_rope_on_reset = bool(align_rope_on_reset)
        self.reset_settle_steps = int(max(0, reset_settle_steps))
        self.max_reset_tries = int(max(10, max_reset_tries))
        self.reset_interp_steps = int(max(1, reset_interp_steps))
        self.reset_qacc_fuse = float(reset_qacc_fuse)
        self.reset_clearance = float(reset_clearance)
        self.debug_reset = bool(debug_reset)
        self.deterministic_reset = bool(deterministic_reset)
        
        # If deterministic_reset=True, limit max_reset_tries to 1 to avoid random retry loops
        if self.deterministic_reset:
            self.max_reset_tries = 1
            self.reset_settle_steps = 0  # Skip settling to ensure determinism

        # ---- bodies ----
        self.body_start = _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box_start")
        self.body_end = _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box_end")
        if self.body_start < 0 or self.body_end < 0:
            raise RuntimeError("XML must contain bodies named 'box_start' and 'box_end'.")

        self.mocap_id_start = int(self.model.body_mocapid[self.body_start])
        self.mocap_id_end = int(self.model.body_mocapid[self.body_end])
        if self.mocap_id_start < 0 or self.mocap_id_end < 0:
            raise RuntimeError("box_start/box_end must be mocap bodies (mocap='true').")

        # Remap mocap ids if out of nmocap range (Windows/subproc robustness)
        if (self.mocap_id_start >= int(self.model.nmocap)) or (self.mocap_id_end >= int(self.model.nmocap)):
            raw_ids = [int(x) for x in self.model.body_mocapid.tolist() if int(x) >= 0]
            uniq = sorted(set(raw_ids))
            if len(uniq) == int(self.model.nmocap) and len(uniq) > 0:
                mapping = {old: new for new, old in enumerate(uniq)}
                self.mocap_id_start = int(mapping.get(self.mocap_id_start, self.mocap_id_start))
                self.mocap_id_end = int(mapping.get(self.mocap_id_end, self.mocap_id_end))
            else:
                nm = max(1, int(self.model.nmocap))
                self.mocap_id_start = int(self.mocap_id_start % nm)
                self.mocap_id_end = int(self.mocap_id_end % nm)

        # ---- mocap geoms (for collision checks) ----
        self.mocap_geom_ids: list[int] = []
        for b in (self.body_start, self.body_end):
            adr = int(self.model.body_geomadr[b])
            num = int(self.model.body_geomnum[b])
            for gid in range(adr, adr + num):
                self.mocap_geom_ids.append(int(gid))

        # rope base body (free joint) for reset alignment (optional)
        self.body_cb0 = _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "CB0")
        if self.body_cb0 < 0:
            self.align_rope_on_reset = False
            self.cb0_jid = -1
        else:
            if int(self.model.body_jntnum[self.body_cb0]) <= 0:
                self.align_rope_on_reset = False
                self.cb0_jid = -1
            else:
                self.cb0_jid = int(self.model.body_jntadr[self.body_cb0])  # first joint index for CB0

        # rope first/last body ids (optional)
        self.body_rope_first = _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "B_first")
        self.body_rope_last = _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "B_last")

        # ---- equality weld relpose (optional) ----
        self.eq_weld_start = _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "grip_box_start")
        self.eq_weld_end = _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "grip_box_end")
        self._weld_relpos_start = np.zeros((3,), dtype=np.float32)
        self._weld_relpos_end = np.zeros((3,), dtype=np.float32)
        if self.eq_weld_start >= 0:
            self._weld_relpos_start = self.model.eq_data[self.eq_weld_start, 0:3].astype(np.float32).copy()
        if self.eq_weld_end >= 0:
            self._weld_relpos_end = self.model.eq_data[self.eq_weld_end, 0:3].astype(np.float32).copy()

        # ---- obstacles ----
        self.obs_geom_ids: list[int] = []
        for name in ["box_geom_0", "box_geom_1", "box_geom_2"]:
            gid = _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid < 0:
                raise RuntimeError(f"Missing obstacle geom '{name}' in XML.")
            self.obs_geom_ids.append(int(gid))

        self.obs_body_ids = [
            _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box_0"),
            _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box_1"),
            _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box_2"),
        ]
        if any(bid < 0 for bid in self.obs_body_ids):
            raise RuntimeError("Missing obstacle bodies box_0/box_1/box_2 in XML.")

        self._default_obs_body_pos = {bid: self.model.body_pos[bid].copy() for bid in self.obs_body_ids}
        self._default_obs_centers_xy = [self._default_obs_body_pos[bid][:2].copy() for bid in self.obs_body_ids]
        self._obstacle_radius_max_per_obs = self._compute_obstacle_radius_max()
        self._obstacle_radius_per_obs = [
            float(r) if self.randomize_obstacles else 0.0 for r in self._obstacle_radius_max_per_obs
        ]

        # ---- rope geoms ----
        self.rope_geom_ids: set[int] = set()
        for gid in range(self.model.ngeom):
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid)
            if gname is not None and gname.startswith("G"):
                self.rope_geom_ids.add(int(gid))
        if len(self.rope_geom_ids) == 0:
            raise RuntimeError("No rope geoms found (expected names starting with 'G').")

        def _rope_gid_key(gid: int) -> int:
            gname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(gid))
            if not gname:
                return 0
            if gname.startswith("G"):
                try:
                    return int(gname[1:])
                except Exception:
                    return 0
            return 0

        self.rope_geom_ids_sorted = sorted(list(self.rope_geom_ids), key=_rope_gid_key)

        # ---- rope sites (optional) ----
        if rope_site_names is None:
            rope_site_names = ["cable_site_1", "cable_site_2", "cable_site_3", "cable_site_4"]
        self.rope_site_names = rope_site_names
        self.rope_site_ids: list[int] = []
        missing = []
        for s in self.rope_site_names:
            sid = _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, s)
            if sid >= 0:
                self.rope_site_ids.append(int(sid))
            else:
                missing.append(s)
        if missing and require_rope_sites:
            raise RuntimeError(f"Missing rope sites in XML: {missing}")

        # ---- goal sites ----
        self.goal_site0 = _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal0")
        self.goal_site1 = _safe_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal1")
        if self.goal_site0 >= 0 and self.goal_site1 >= 0:
            self._default_goal_site_pos0 = self.model.site_pos[self.goal_site0].copy()
            self._default_goal_site_pos1 = self.model.site_pos[self.goal_site1].copy()
        else:
            self._default_goal_site_pos0 = None
            self._default_goal_site_pos1 = None

        # Now finalize fixed_goals_world: prefer user-provided, else XML site positions if available, else fallback constant
        if self._fixed_goals_provided is not None:
            fg = self._fixed_goals_provided
        elif self.goal_site0 >= 0 and self.goal_site1 >= 0:
            mujoco.mj_forward(self.model, self.data)
            fg = self._read_goals_from_xml_sites()
        else:
            fg = DEFAULT_FIXED_GOALS_WORLD
        self.fixed_goals_world = np.array(fg, dtype=np.float32).reshape(2, 2)
        self._goals_radius_max_per_goal = self._compute_goals_radius_max()
        self._goals_radius_per_goal = [
            float(r) if self.randomize_goals else 0.0 for r in self._goals_radius_max_per_goal
        ]

        # ---- spaces ----
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

        # Observation structure:
        # - rel_goal(4) + rel_ends(2): relative position information
        # - mocap_abs(4): absolute mocap positions (2 endpoints × XY)
        # - mocap_kin(4): mocap kinematic info when enabled
        # - rope_sites_rel(24): rope site positions relative to obstacles
        # - mocap_rel(12): mocap positions relative to obstacles
        # - prev_action(4): previous action
        base_dim = 6  # rel_goal(4) + rel_ends(2)
        mocap_abs_dim = 4 if self.obs_include_mocap_abs else 0
        mocap_kin_dim = 4 if self.obs_include_mocap_kin else 0

        rope_geoms_dim = 0  # Rope geoms excluded

        # Rope site relative positions to obstacles: n_site * n_obs * 2
        rope_sites_dim = 2 * len(self.rope_site_ids) * len(self.obs_body_ids)
        
        # Mocap relative positions to obstacles: 2 mocap * n_obs * 2
        mocap_obs_dim = 2 * 2 * len(self.obs_body_ids)
        
        prev_action_dim = 4 if self.include_prev_action else 0

        obs_dim = base_dim + mocap_abs_dim + mocap_kin_dim + rope_geoms_dim + rope_sites_dim + mocap_obs_dim + prev_action_dim
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)

        # ---- runtime state ----
        self.step_count = 0

        self._mocap_prev_pos_xy = np.zeros((2, 2), dtype=np.float32)
        self._mocap_delta_pos_xy = np.zeros((2, 2), dtype=np.float32)
        self._mocap_delta_pos_norm = np.zeros((2, 2), dtype=np.float32)

        self._default_mocap_pos: Optional[np.ndarray] = None
        self._default_mocap_quat: Optional[np.ndarray] = None
        self._episode_mocap_quat: Optional[np.ndarray] = None
        self._fixed_z: Optional[np.ndarray] = None
        self._mocaps_radius_max_per_mocap = [0.0, 0.0]
        self._mocaps_radius_per_mocap = [0.0, 0.0]
        self._mocaps_radius_pending_global: Optional[float] = None
        self._mocaps_curriculum_ready = False
        self._stagnation_counter = 0

        self.goal_xy: Optional[np.ndarray] = None
        self.prev_D: Optional[float] = None
        self._near_success_awarded = False

        self._init_end_xy: Optional[np.ndarray] = None
        self._init_rope_len: Optional[float] = None

        self._lower_ep: int = 0  # endpoint index that should stay "lower" in Y
        # Logical endpoint index (used by obs/action/reward):
        #   endpoint0: higher initial Y at reset
        #   endpoint1: lower initial Y at reset
        # Mapping values: 0 -> physical "start", 1 -> physical "end"
        self._logical_to_physical = np.array([0, 1], dtype=np.int32)
        self._physical_to_logical = np.array([0, 1], dtype=np.int32)
        self._prev_action = np.zeros((4,), dtype=np.float32)

        self._rope_chain_max_len = float(self._compute_rope_chain_length_safe())
        self._mocap_half_xy = self._get_mocap_half_xy()

        # renderer (optional)
        self._renderer = None
        if self.render_mode not in (None, "human", "rgb_array"):
            raise ValueError("render_mode must be None, 'human', or 'rgb_array'.")

    # ---------------- helpers ----------------
    def _compute_rope_chain_length_safe(self) -> float:
        if self.body_rope_first < 0 or self.body_rope_last < 0:
            return float("inf")

        v = np.zeros((3,), dtype=np.float64)
        b = int(self.body_rope_last)
        while b != int(self.body_rope_first):
            parent = int(self.model.body_parentid[b])
            if parent < 0:
                break
            v += self.model.body_pos[b].astype(np.float64)
            b = parent
            if b < 0:
                break
        return float(np.linalg.norm(v[:2]) + abs(v[2]))

    def _get_mocap_half_xy(self) -> np.ndarray:
        half = np.zeros((2, 2), dtype=np.float32)
        for idx, body_id in enumerate([self.body_start, self.body_end]):
            hx, hy = 0.0, 0.0
            for gid in range(self.model.ngeom):
                if int(self.model.geom_bodyid[gid]) == int(body_id):
                    hx = float(self.model.geom_size[gid][0])
                    hy = float(self.model.geom_size[gid][1])
                    break
            half[idx, 0] = float(hx)
            half[idx, 1] = float(hy)
        return half

    def _quat_from_yaw(self, yaw: float) -> np.ndarray:
        h = 0.5 * float(yaw)
        return np.array([np.cos(h), 0.0, 0.0, np.sin(h)], dtype=np.float32)

    def _set_cb0_free_joint_pose(self, start_xyz: np.ndarray, yaw: float) -> None:
        if getattr(self, "cb0_jid", -1) < 0:
            return
        jid = int(self.cb0_jid)
        qadr = int(self.model.jnt_qposadr[jid])
        self.data.qpos[qadr : qadr + 3] = start_xyz.astype(np.float64)
        q = self._quat_from_yaw(yaw)
        self.data.qpos[qadr + 3 : qadr + 7] = q.astype(np.float64)
        dadr = int(self.model.jnt_dofadr[jid])
        self.data.qvel[dadr : dadr + 6] = 0.0

    def _restore_defaults_before_randomize(self) -> None:
        for bid, pos0 in self._default_obs_body_pos.items():
            self.model.body_pos[bid][:] = pos0
        if self.goal_site0 >= 0 and self._default_goal_site_pos0 is not None:
            self.model.site_pos[self.goal_site0][:] = self._default_goal_site_pos0
        if self.goal_site1 >= 0 and self._default_goal_site_pos1 is not None:
            self.model.site_pos[self.goal_site1][:] = self._default_goal_site_pos1

    def _logical_to_body_id(self, ep_idx: int) -> int:
        phys = int(self._logical_to_physical[int(ep_idx)])
        return int(self.body_start if phys == 0 else self.body_end)

    def _logical_to_mocap_id(self, ep_idx: int) -> int:
        phys = int(self._logical_to_physical[int(ep_idx)])
        return int(self.mocap_id_start if phys == 0 else self.mocap_id_end)

    def _logical_half_xy(self, ep_idx: int) -> np.ndarray:
        phys = int(self._logical_to_physical[int(ep_idx)])
        return self._mocap_half_xy[phys]

    def _set_endpoint_order_by_current_y(self, tie_eps: float = 1e-9) -> None:
        """Fix logical endpoint order for the whole episode: higher Y -> endpoint0."""
        p_start = self.data.xpos[self.body_start][:2].copy()
        p_end = self.data.xpos[self.body_end][:2].copy()

        if float(p_start[1]) > float(p_end[1]) + float(tie_eps):
            l2p0, l2p1 = 0, 1
        elif float(p_end[1]) > float(p_start[1]) + float(tie_eps):
            l2p0, l2p1 = 1, 0
        else:
            # Tie-breaker for deterministic indexing when Y is almost equal.
            if float(p_start[0]) >= float(p_end[0]):
                l2p0, l2p1 = 0, 1
            else:
                l2p0, l2p1 = 1, 0

        self._logical_to_physical[0] = int(l2p0)
        self._logical_to_physical[1] = int(l2p1)
        self._physical_to_logical[int(l2p0)] = 0
        self._physical_to_logical[int(l2p1)] = 1

        p = self._get_end_xy()
        self._lower_ep = 0 if float(p[0, 1]) <= float(p[1, 1]) else 1

    def _get_end_xy(self) -> np.ndarray:
        b0 = self._logical_to_body_id(0)
        b1 = self._logical_to_body_id(1)
        p0 = self.data.xpos[b0][:2].copy()
        p1 = self.data.xpos[b1][:2].copy()
        return np.stack([p0, p1], axis=0)

    def _get_rope_sites_xy(self) -> np.ndarray:
        if len(self.rope_site_ids) == 0:
            return np.zeros((0,), dtype=np.float32)
        pts = [self.data.site_xpos[sid][:2].copy() for sid in self.rope_site_ids]
        return np.concatenate(pts, axis=0).astype(np.float32)

    def _distance_metric_value(self, d0: float, d1: float, metric: Optional[str] = None) -> float:
        mode = self.distance_metric if metric is None else str(metric).strip().lower()
        d0f = float(max(0.0, d0))
        d1f = float(max(0.0, d1))
        if mode == "sum":
            return float(d0f + d1f)
        if mode == "worst":
            return float(max(d0f, d1f))
        if mode == "hybrid":
            worst = float(max(d0f, d1f))
            summ = float(d0f + d1f)
            a = float(self.distance_worst_alpha)
            return float(a * worst + (1.0 - a) * summ)
        # Fallback keeps legacy behavior on unexpected values.
        return float(d0f + d1f)

    def _progress_metric_value(self, d0: float, d1: float) -> float:
        if self.progress_metric == "worst":
            return float(max(float(d0), float(d1)))
        return float(float(d0) + float(d1))

    def _get_rope_geoms_xy(self) -> np.ndarray:
        if len(getattr(self, "rope_geom_ids_sorted", [])) == 0:
            return np.zeros((0,), dtype=np.float32)
        pts = [self.data.geom_xpos[gid][:2].copy() for gid in self.rope_geom_ids_sorted]
        return np.concatenate(pts, axis=0).astype(np.float32)

    def _get_mocap_pos_xy(self) -> np.ndarray:
        m0 = self._logical_to_mocap_id(0)
        m1 = self._logical_to_mocap_id(1)
        p0 = self.data.mocap_pos[m0, :2].copy()
        p1 = self.data.mocap_pos[m1, :2].copy()
        return np.stack([p0, p1], axis=0).astype(np.float32)

    def _update_mocap_kinematics(self, dt: float) -> None:
        # Keep signature for compatibility; dt no longer needed when using delta-pos
        cur = self._get_mocap_pos_xy()
        delta = cur - self._mocap_prev_pos_xy

        scale = float(max(1e-8, self.action_scale))
        delta_norm = delta / scale
        if self.obs_delta_clip is not None:
            delta_norm = np.clip(delta_norm, -self.obs_delta_clip, self.obs_delta_clip)

        self._mocap_delta_pos_xy[...] = delta.astype(np.float32)
        self._mocap_delta_pos_norm[...] = delta_norm.astype(np.float32)
        self._mocap_prev_pos_xy[...] = cur.astype(np.float32)

    # --------- FIXED: supports expand=... ----------
    def _obstacle_rects_xy(self, expand: float = 0.0, **kwargs) -> list[tuple[float, float, float, float]]:
        """
        Obstacle AABBs in world XY. rect: (xmin, xmax, ymin, ymax)
        expand: expand each rect by +/- expand in x/y.

        Also accept alias kwargs: rect_expand / pad / margin.
        """
        if "rect_expand" in kwargs:
            expand = float(kwargs["rect_expand"])
        elif "pad" in kwargs:
            expand = float(kwargs["pad"])
        elif "margin" in kwargs:
            expand = float(kwargs["margin"])

        e = float(expand)
        rects: list[tuple[float, float, float, float]] = []
        for gid in self.obs_geom_ids:
            cx = float(self.data.geom_xpos[gid][0])
            cy = float(self.data.geom_xpos[gid][1])
            sx = float(self.model.geom_size[gid][0])
            sy = float(self.model.geom_size[gid][1])
            rects.append((cx - sx - e, cx + sx + e, cy - sy - e, cy + sy + e))
        return rects

    def _passed_obstacles_x(self, points_xy: list[np.ndarray]) -> bool:
        if len(self.obs_geom_ids) == 0:
            return True
        rects = self._obstacle_rects_xy(expand=0.0)
        margin = float(self.post_obstacle_margin)
        for r in rects:
            xmax = float(r[1])
            for p in points_xy:
                if float(p[0]) <= xmax + margin:
                    return False
        return True

    def _has_mocap_obstacle_contact(self, rect_expand: float = 0.0) -> bool:
        obs_set = set(self.obs_geom_ids)
        mocap_set = set(getattr(self, "mocap_geom_ids", []))

        # (1) contact-based
        ncon = int(self.data.ncon)
        for i in range(ncon):
            c = self.data.contact[i]
            g1 = int(c.geom1)
            g2 = int(c.geom2)
            if (g1 in mocap_set and g2 in obs_set) or (g2 in mocap_set and g1 in obs_set):
                return True

        # (2) AABB overlap in XY
        rects = self._obstacle_rects_xy(expand=float(rect_expand))
        for gid in mocap_set:
            cxy = self.data.geom_xpos[gid][:2]
            sxy = self.model.geom_size[gid][:2]
            mrect = (
                float(cxy[0] - sxy[0]),
                float(cxy[0] + sxy[0]),
                float(cxy[1] - sxy[1]),
                float(cxy[1] + sxy[1]),
            )
            for r in rects:
                if (mrect[0] <= r[1] and mrect[1] >= r[0] and mrect[2] <= r[3] and mrect[3] >= r[2]):
                    return True
        return False

    def _rope_polyline_points_xy(self) -> list[np.ndarray]:
        p = self._get_end_xy()
        pts = [p[0].copy()]
        for gid in getattr(self, "rope_geom_ids_sorted", []):
            pts.append(self.data.geom_xpos[gid][:2].copy())
        pts.append(p[1].copy())
        return pts

    def _rope_polyline_hits_obstacles(self, rect_expand: float = 0.0) -> bool:
        rects = self._obstacle_rects_xy(expand=float(rect_expand))
        pts = self._rope_polyline_points_xy()
        if len(pts) < 2:
            return False
        for i in range(len(pts) - 1):
            a = pts[i]
            b = pts[i + 1]
            for r in rects:
                if _point_in_rect(a, r) or _point_in_rect(b, r) or _segment_hits_rect(a, b, r):
                    return True
        return False

    def _has_rope_obstacle_contact(self) -> bool:
        obs_set = set(self.obs_geom_ids)
        for i in range(int(self.data.ncon)):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in self.rope_geom_ids and g2 in obs_set) or (g2 in self.rope_geom_ids and g1 in obs_set):
                return True
        return False

    def _read_goals_from_xml_sites(self) -> np.ndarray:
        if self.goal_site0 < 0 or self.goal_site1 < 0:
            raise RuntimeError("XML must contain sites named 'goal0' and 'goal1' for goal_mode='xml'.")
        g0 = self.data.site_xpos[self.goal_site0][:2].copy()
        g1 = self.data.site_xpos[self.goal_site1][:2].copy()
        return np.stack([g0, g1], axis=0).astype(np.float32)

    # Vertical order assignment by initial Y:
    # endpoint0(goal0) -> upper, endpoint1(goal1) -> lower
    def _assign_goals_by_initial_lr(self, init_xy: np.ndarray, goals_raw: np.ndarray) -> np.ndarray:
        goals = np.array(goals_raw, dtype=np.float32).reshape(2, 2)

        upper_ep = 0 if init_xy[0, 1] >= init_xy[1, 1] else 1
        lower_ep = 1 - upper_ep

        upper_goal = 0 if goals[0, 1] >= goals[1, 1] else 1
        lower_goal = 1 - upper_goal

        g = np.zeros_like(goals)
        g[upper_ep] = goals[upper_goal]
        g[lower_ep] = goals[lower_goal]

        self._lower_ep = int(lower_ep)
        return g

    def _mirror_goals_from_init(self, init_xy: np.ndarray) -> np.ndarray:
        sum_x = self.xmin + self.xmax
        sum_y = self.ymin + self.ymax
        g_raw = init_xy.copy()
        g_raw[:, 0] = sum_x - init_xy[:, 0]
        g_raw[:, 1] = sum_y - init_xy[:, 1]
        return self._assign_goals_by_initial_lr(init_xy, g_raw)

    # ---------------- WORLD<->LOCAL (key fix for randomization) ----------------
    def _world_to_local_of_body(self, body_id: int, wxyz: np.ndarray) -> np.ndarray:
        t = self.data.xpos[body_id].copy()
        R = self.data.xmat[body_id].reshape(3, 3).copy()
        local = R.T @ (wxyz.astype(np.float64) - t.astype(np.float64))
        return local.astype(np.float64)

    def _set_site_world_xy(self, site_id: int, xy_world: np.ndarray) -> None:
        bid = int(self.model.site_bodyid[site_id])
        z = float(self.data.site_xpos[site_id][2])
        w = np.array([float(xy_world[0]), float(xy_world[1]), z], dtype=np.float64)

        if bid == 0:
            self.model.site_pos[site_id, 0] = w[0]
            self.model.site_pos[site_id, 1] = w[1]
            self.model.site_pos[site_id, 2] = w[2]
            return

        local = self._world_to_local_of_body(bid, w)
        self.model.site_pos[site_id, :] = local

    def _set_body_world_xy(self, body_id: int, xy_world: np.ndarray) -> None:
        pid = int(self.model.body_parentid[body_id])
        wz = float(self.data.xpos[body_id][2])
        w = np.array([float(xy_world[0]), float(xy_world[1]), wz], dtype=np.float64)

        if pid == 0:
            self.model.body_pos[body_id, 0] = w[0]
            self.model.body_pos[body_id, 1] = w[1]
            self.model.body_pos[body_id, 2] = w[2]
            return

        local = self._world_to_local_of_body(pid, w)
        self.model.body_pos[body_id, :] = local

    def _update_goal_sites_for_viewer(self) -> None:
        if self.goal_xy is None:
            return
        if self.goal_site0 < 0 or self.goal_site1 < 0:
            return
        mujoco.mj_forward(self.model, self.data)
        self._set_site_world_xy(self.goal_site0, self.goal_xy[0])
        self._set_site_world_xy(self.goal_site1, self.goal_xy[1])
        mujoco.mj_forward(self.model, self.data)

    # ---------------- action helpers ----------------
    def _smooth_action(self, a: np.ndarray) -> np.ndarray:
        if not self.action_smoothing:
            self._prev_action = a.astype(np.float32)
            return a.astype(np.float32)
        alpha = float(np.clip(self.action_smoothing_alpha, 0.0, 0.9999))
        a_s = alpha * self._prev_action + (1.0 - alpha) * a
        self._prev_action = a_s.astype(np.float32)
        return a_s.astype(np.float32)

    def _limit_substep_delta(self, dxy_step: np.ndarray) -> np.ndarray:
        if self.max_substep_delta is None:
            return dxy_step
        cap = float(self.max_substep_delta)
        out = dxy_step.copy()
        for i in range(2):
            n = float(np.linalg.norm(out[i]))
            if n > cap and n > 1e-12:
                out[i] = out[i] * (cap / n)
        return out

    def _is_unstable(self) -> tuple[bool, float]:
        qacc_abs_max = float(np.max(np.abs(self.data.qacc)))
        unstable = (
            (not np.isfinite(self.data.qpos).all())
            or (not np.isfinite(self.data.qvel).all())
            or (not np.isfinite(self.data.qacc).all())
            or (qacc_abs_max > self.qacc_fuse)
        )
        return unstable, qacc_abs_max

    def _is_unstable_reset(self) -> bool:
        if (not np.isfinite(self.data.qpos).all()) or (not np.isfinite(self.data.qvel).all()) or (not np.isfinite(self.data.qacc).all()):
            return True
        if float(np.max(np.abs(self.data.qacc))) > float(self.reset_qacc_fuse):
            return True
        return False

    # ---------------- curriculum helpers ----------------
    def _compute_obstacle_radius_max(self) -> list[float]:
        if not self.randomize_obstacles:
            return [0.0] * len(self.obs_body_ids)

        xmin, xmax = self.obstacle_x_range
        ymin, ymax = self.obstacle_y_range
        out: list[float] = []
        for cxy in self._default_obs_centers_xy:
            cx, cy = float(cxy[0]), float(cxy[1])
            dx_max = max(abs(cx - xmin), abs(xmax - cx))
            dy_max = max(abs(cy - ymin), abs(ymax - cy))
            out.append(float(np.sqrt(dx_max * dx_max + dy_max * dy_max)))
        return out

    def set_obstacle_random_radius(self, r: float) -> None:
        r_global = float(max(0.0, float(r)))
        max_list = self._obstacle_radius_max_per_obs if isinstance(self._obstacle_radius_max_per_obs, list) else []
        if len(max_list) == 0:
            self._obstacle_radius_per_obs = []
            return
        self._obstacle_radius_per_obs = [float(min(r_global, float(r_max))) for r_max in max_list]

    def get_obstacle_random_radius_info(self) -> tuple[list[float], list[float]]:
        r_list = self._obstacle_radius_per_obs if isinstance(self._obstacle_radius_per_obs, list) else []
        r_max_list = self._obstacle_radius_max_per_obs if isinstance(self._obstacle_radius_max_per_obs, list) else []
        return list(r_list), list(r_max_list)

    def _compute_goals_radius_max(self) -> list[float]:
        if not self.randomize_goals:
            return [0.0] * len(self.fixed_goals_world)

        xmin, xmax = self.goal_x_range
        ymin, ymax = self.goal_y_range
        out: list[float] = []
        for gxy in self.fixed_goals_world:
            cx, cy = float(gxy[0]), float(gxy[1])
            dx_max = max(abs(cx - xmin), abs(xmax - cx))
            dy_max = max(abs(cy - ymin), abs(ymax - cy))
            out.append(float(np.sqrt(dx_max * dx_max + dy_max * dy_max)))
        return out

    def set_goals_random_radius(self, r: float) -> None:
        r_global = float(max(0.0, float(r)))
        max_list = self._goals_radius_max_per_goal if isinstance(self._goals_radius_max_per_goal, list) else []
        if len(max_list) == 0:
            self._goals_radius_per_goal = []
            return
        self._goals_radius_per_goal = [float(min(r_global, float(r_max))) for r_max in max_list]

    def get_goals_random_radius_info(self) -> tuple[list[float], list[float]]:
        r_list = self._goals_radius_per_goal if isinstance(self._goals_radius_per_goal, list) else []
        r_max_list = self._goals_radius_max_per_goal if isinstance(self._goals_radius_max_per_goal, list) else []
        return list(r_list), list(r_max_list)

    def _ensure_mocaps_curriculum_initialized(self) -> None:
        if self._mocaps_curriculum_ready:
            return
        if self._default_mocap_pos is None:
            self._default_mocap_pos = self.data.mocap_pos.copy()
        self._mocaps_radius_max_per_mocap = self._compute_mocaps_radius_max()
        if self.randomize_mocap_init:
            self._mocaps_radius_per_mocap = [float(r) for r in self._mocaps_radius_max_per_mocap]
        else:
            self._mocaps_radius_per_mocap = [0.0] * len(self._mocaps_radius_max_per_mocap)
        self._mocaps_curriculum_ready = True
        if self._mocaps_radius_pending_global is not None:
            self.set_mocaps_random_radius(float(self._mocaps_radius_pending_global))
            self._mocaps_radius_pending_global = None

    def _compute_mocaps_radius_max(self) -> list[float]:
        if self._default_mocap_pos is None:
            return [0.0, 0.0]
        if not self.randomize_mocap_init:
            return [0.0, 0.0]

        xmin, xmax = self.mocap_x_range
        ymin, ymax = self.mocap_y_range
        bases = [
            self._default_mocap_pos[self.mocap_id_start, :2].copy(),
            self._default_mocap_pos[self.mocap_id_end, :2].copy(),
        ]
        out: list[float] = []
        for b in bases:
            cx, cy = float(b[0]), float(b[1])
            dx_max = max(abs(cx - xmin), abs(xmax - cx))
            dy_max = max(abs(cy - ymin), abs(ymax - cy))
            out.append(float(np.sqrt(dx_max * dx_max + dy_max * dy_max)))
        return out

    def set_mocaps_random_radius(self, r: float) -> None:
        r_global = float(max(0.0, float(r)))
        if not self._mocaps_curriculum_ready:
            self._mocaps_radius_pending_global = r_global
            return
        max_list = self._mocaps_radius_max_per_mocap if isinstance(self._mocaps_radius_max_per_mocap, list) else []
        if len(max_list) == 0:
            self._mocaps_radius_per_mocap = []
            return
        self._mocaps_radius_per_mocap = [float(min(r_global, float(r_max))) for r_max in max_list]

    def get_mocaps_random_radius_info(self) -> tuple[list[float], list[float]]:
        if not self._mocaps_curriculum_ready:
            self._ensure_mocaps_curriculum_initialized()
        r_list = self._mocaps_radius_per_mocap if isinstance(self._mocaps_radius_per_mocap, list) else []
        r_max_list = self._mocaps_radius_max_per_mocap if isinstance(self._mocaps_radius_max_per_mocap, list) else []
        return list(r_list), list(r_max_list)

    # ---------------- random samplers ----------------
    def _rand_uniform(self, lo: float, hi: float) -> float:
        return float(self.np_random.uniform(lo, hi))

    def _sample_point_within_radius(
        self,
        *,
        base_xy: np.ndarray,
        radius: float,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        tries: int,
    ) -> Optional[np.ndarray]:
        xmin, xmax = float(x_range[0]), float(x_range[1])
        ymin, ymax = float(y_range[0]), float(y_range[1])
        r = float(max(0.0, radius))
        bx, by = float(base_xy[0]), float(base_xy[1])

        if r <= 0.0:
            if (xmin <= bx <= xmax) and (ymin <= by <= ymax):
                return np.array([bx, by], dtype=np.float32)
            return None

        xmin_l = max(xmin, bx - r)
        xmax_l = min(xmax, bx + r)
        ymin_l = max(ymin, by - r)
        ymax_l = min(ymax, by + r)
        if xmin_l > xmax_l or ymin_l > ymax_l:
            return None

        for _ in range(max(1, int(tries))):
            cand = np.array(
                [self._rand_uniform(float(xmin_l), float(xmax_l)), self._rand_uniform(float(ymin_l), float(ymax_l))],
                dtype=np.float32,
            )
            if float(np.linalg.norm(cand - base_xy)) <= r + 1e-9:
                return cand
        return None

    def _sample_pair_in_rect_with_dist(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        dist_range: tuple[float, float],
        tries: int,
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        xmin, xmax = x_range
        ymin, ymax = y_range
        dmin, dmax = dist_range

        for _ in range(int(tries)):
            p0 = np.array([self._rand_uniform(xmin, xmax), self._rand_uniform(ymin, ymax)], dtype=np.float32)
            p1 = np.array([self._rand_uniform(xmin, xmax), self._rand_uniform(ymin, ymax)], dtype=np.float32)
            d = float(np.linalg.norm(p1 - p0))
            if (dmin <= d <= dmax):
                return p0, p1

        return None

    def _in_bounds_with_half(self, p: np.ndarray, half_xy: np.ndarray) -> bool:
        hx, hy = float(half_xy[0]), float(half_xy[1])
        x, y = float(p[0]), float(p[1])
        eps = 1e-6
        return (self.xmin + hx + eps <= x <= self.xmax - hx - eps) and (self.ymin + hy + eps <= y <= self.ymax - hy - eps)

    def _expanded_rect(self, rect: tuple[float, float, float, float], expand: float) -> tuple[float, float, float, float]:
        xmin, xmax, ymin, ymax = rect
        e = float(expand)
        return (xmin - e, xmax + e, ymin - e, ymax + e)

    def _obstacle_rects_from_centers(self, centers_xy: list[np.ndarray], expand: float) -> list[tuple[float, float, float, float]]:
        rects = []
        for gid, cxy in zip(self.obs_geom_ids, centers_xy):
            sx, sy = float(self.model.geom_size[gid][0]), float(self.model.geom_size[gid][1])
            cx, cy = float(cxy[0]), float(cxy[1])
            rect = (cx - sx, cx + sx, cy - sy, cy + sy)
            rects.append(self._expanded_rect(rect, expand))
        return rects

    def _sample_obstacles_avoiding(self, p0: np.ndarray, p1: np.ndarray, tries: int) -> list[np.ndarray] | None:
        if not self.randomize_obstacles:
            return None

        xmin, xmax = self.obstacle_x_range
        ymin, ymax = self.obstacle_y_range
        min_d = float(self.obstacle_min_pair_dist)
        r_list = self._obstacle_radius_per_obs if isinstance(self._obstacle_radius_per_obs, list) else []

        expand = float(max(self._mocap_half_xy.max(), 0.0) + self.reset_clearance)

        for _ in range(int(tries)):
            pts = []
            valid = True
            for k in range(len(self.obs_body_ids)):
                base = self._default_obs_centers_xy[k]
                r_k = float(r_list[k]) if k < len(r_list) else 0.0
                pt = self._sample_point_within_radius(
                    base_xy=base,
                    radius=r_k,
                    x_range=(float(xmin), float(xmax)),
                    y_range=(float(ymin), float(ymax)),
                    tries=32,
                )
                if pt is None:
                    valid = False
                    break
                pts.append(pt)
            if not valid:
                continue

            ok = True
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    if float(np.linalg.norm(pts[i] - pts[j])) < min_d:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                continue

            rects = self._obstacle_rects_from_centers(pts, expand)

            if any(_point_in_rect(p0, r) for r in rects) or any(_point_in_rect(p1, r) for r in rects):
                continue
            if any(_segment_hits_rect(p0, p1, r) for r in rects):
                continue

            return pts

        return None

    def _apply_obstacles_centers(self, centers_xy: list[np.ndarray]) -> None:
        mujoco.mj_forward(self.model, self.data)
        for bid, cxy in zip(self.obs_body_ids, centers_xy):
            self._set_body_world_xy(bid, cxy)

    def _sample_goals_raw(self, tries: int) -> np.ndarray | None:
        if not self.randomize_goals:
            return None
        if self.goal_site0 < 0 or self.goal_site1 < 0:
            raise RuntimeError("To randomize goals, XML must contain sites named 'goal0' and 'goal1'.")
        r_list = self._goals_radius_per_goal if isinstance(self._goals_radius_per_goal, list) else []
        r0 = float(r_list[0]) if len(r_list) >= 1 else 0.0
        r1 = float(r_list[1]) if len(r_list) >= 2 else 0.0
        base0 = self.fixed_goals_world[0].copy()
        base1 = self.fixed_goals_world[1].copy()

        if r0 <= 0.0 and r1 <= 0.0:
            return self.fixed_goals_world.copy()

        dmin, dmax = self.goal_pair_dist_range
        for _ in range(int(tries)):
            g0 = self._sample_point_within_radius(
                base_xy=base0,
                radius=r0,
                x_range=self.goal_x_range,
                y_range=self.goal_y_range,
                tries=24,
            )
            g1 = self._sample_point_within_radius(
                base_xy=base1,
                radius=r1,
                x_range=self.goal_x_range,
                y_range=self.goal_y_range,
                tries=24,
            )
            if g0 is None or g1 is None:
                continue
            d = float(np.linalg.norm(g1 - g0))
            if float(dmin) <= d <= float(dmax):
                return np.stack([g0, g1], axis=0).astype(np.float32)
        return self.fixed_goals_world.copy()

    def _place_goal_sites_raw(self, goals_raw: np.ndarray) -> None:
        if goals_raw is None:
            return
        if self.goal_site0 < 0 or self.goal_site1 < 0:
            return
        mujoco.mj_forward(self.model, self.data)
        self._set_site_world_xy(self.goal_site0, goals_raw[0])
        self._set_site_world_xy(self.goal_site1, goals_raw[1])

    def _sample_mocap_pair_desired(self, tries: int) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.randomize_mocap_init:
            return None
        self._ensure_mocaps_curriculum_initialized()

        dmin_user, dmax_user = self.mocap_pair_dist_range
        if np.isfinite(self._rope_chain_max_len):
            dmax_feasible = float(self._rope_chain_max_len * 0.98)
            dmax = float(min(dmax_user, dmax_feasible))
        else:
            dmax = float(dmax_user)
        dmin = float(min(dmin_user, dmax - 1e-6))
        if self._default_mocap_pos is None:
            return None

        base0 = self._default_mocap_pos[self.mocap_id_start, :2].copy()
        base1 = self._default_mocap_pos[self.mocap_id_end, :2].copy()
        r_list = self._mocaps_radius_per_mocap if isinstance(self._mocaps_radius_per_mocap, list) else []
        r0 = float(r_list[0]) if len(r_list) >= 1 else 0.0
        r1 = float(r_list[1]) if len(r_list) >= 2 else 0.0

        for _ in range(int(tries)):
            p0 = self._sample_point_within_radius(
                base_xy=base0,
                radius=r0,
                x_range=self.mocap_x_range,
                y_range=self.mocap_y_range,
                tries=24,
            )
            p1 = self._sample_point_within_radius(
                base_xy=base1,
                radius=r1,
                x_range=self.mocap_x_range,
                y_range=self.mocap_y_range,
                tries=24,
            )
            if p0 is None or p1 is None:
                continue
            d = float(np.linalg.norm(p1 - p0))
            if dmin <= d <= dmax:
                return p0, p1
        return None

    def _weld_target_mocap_xyz(self, body_id: int, relpos: np.ndarray) -> np.ndarray:
        pos = self.data.xpos[body_id].copy()
        mat = self.data.xmat[body_id].reshape(3, 3).copy()
        t = mat @ relpos.astype(np.float64)
        out = pos + t
        return out.astype(np.float32)

    # ---------------- obs ----------------
    def _get_obs(self) -> np.ndarray:
        p = self._get_end_xy()
        g = self.goal_xy
        if g is None:
            # should not happen after reset; provide safe fallback
            g = np.zeros((2, 2), dtype=np.float32)

        rel_goal = (g - p).reshape(-1)
        rel_ends = (p[1] - p[0]).reshape(-1)

        parts = [rel_goal, rel_ends]  # rel goal (4), rel ends (2)
        if self.obs_include_mocap_abs:
            mocap_abs = p.reshape(-1)  # absolute mocap positions (2 endpoints x XY = 4 dims)
            parts.append(mocap_abs)

        if self.obs_include_mocap_kin:
            # Use normalized delta-pos; already clipped in _update_mocap_kinematics
            delta_obs = self._mocap_delta_pos_norm.copy()
            if self.obs_delta_clip is not None:
                delta_obs = np.clip(delta_obs, -self.obs_delta_clip, self.obs_delta_clip)
            parts.append(delta_obs.reshape(-1).astype(np.float32))  # normalized delta-pos (4)

        # Rope geoms are excluded from observation

        # Rope site relative positions to obstacles (n_site * n_obs * 2)
        if len(self.rope_site_ids) > 0 and len(self.obs_body_ids) > 0:
            obs_centers = [self.data.xpos[bid][:2].copy() for bid in self.obs_body_ids]
            rel_list = []
            for sid in self.rope_site_ids:
                sxy = self.data.site_xpos[sid][:2].copy()
                for cxy in obs_centers:
                    rel_list.append(sxy - cxy)
            rel_arr = np.concatenate(rel_list, axis=0).astype(np.float32)
            parts.append(rel_arr)
        else:
            parts.append(np.zeros((0,), dtype=np.float32))

        # Mocap relative positions to obstacles (2 mocap * n_obs * 2)
        if len(self.obs_body_ids) > 0:
            obs_centers = [self.data.xpos[bid][:2].copy() for bid in self.obs_body_ids]
            mocap_rel_list = []
            mocap_positions = self._get_mocap_pos_xy()
            for mpos in mocap_positions:
                for cxy in obs_centers:
                    mocap_rel_list.append(mpos - cxy)
            mocap_rel_arr = np.concatenate(mocap_rel_list, axis=0).astype(np.float32)
            parts.append(mocap_rel_arr)
        else:
            parts.append(np.zeros((0,), dtype=np.float32))

        if self.include_prev_action:
            parts.append(self._prev_action.astype(np.float32))  # previous action (4)

        obs = np.concatenate(parts, axis=0).astype(np.float32)
        if obs.shape != self.observation_space.shape:
            raise RuntimeError(f"Observation shape mismatch: got {obs.shape}, expected {self.observation_space.shape}")
        return obs

    # ---------------- boundary handling ----------------
    def _apply_mocap_xy_delta(self, dxy: np.ndarray) -> tuple[float, bool]:
        mpos = self.data.mocap_pos.copy()
        m0 = self._logical_to_mocap_id(0)
        m1 = self._logical_to_mocap_id(1)
        mpos[m0, 0:2] += dxy[0]
        mpos[m1, 0:2] += dxy[1]

        half0 = self._logical_half_xy(0)
        half1 = self._logical_half_xy(1)
        hx0, hy0 = float(half0[0]), float(half0[1])
        hx1, hy1 = float(half1[0]), float(half1[1])

        x0_min, x0_max = self.xmin + hx0, self.xmax - hx0
        y0_min, y0_max = self.ymin + hy0, self.ymax - hy0
        x1_min, x1_max = self.xmin + hx1, self.xmax - hx1
        y1_min, y1_max = self.ymin + hy1, self.ymax - hy1

        mpos[m0, 0] = np.clip(mpos[m0, 0], x0_min, x0_max)
        mpos[m0, 1] = np.clip(mpos[m0, 1], y0_min, y0_max)
        mpos[m1, 0] = np.clip(mpos[m1, 0], x1_min, x1_max)
        mpos[m1, 1] = np.clip(mpos[m1, 1], y1_min, y1_max)

        eps = 1e-9
        x0, y0 = float(mpos[m0, 0]), float(mpos[m0, 1])
        x1, y1 = float(mpos[m1, 0]), float(mpos[m1, 1])

        hit0 = (x0 <= x0_min + eps) or (x0 >= x0_max - eps) or (y0 <= y0_min + eps) or (y0 >= y0_max - eps)
        hit1 = (x1 <= x1_min + eps) or (x1 >= x1_max - eps) or (y1 <= y1_min + eps) or (y1 >= y1_max - eps)
        boundary_hit = bool(hit0 or hit1)

        self.data.mocap_pos[:] = mpos

        if boundary_hit:
            return float(self.boundary_penalty), True
        return 0.0, False

    # ---------------- Gym API ----------------
    def reset(self, *, seed: int | None = None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self._stagnation_counter = 0
        self._near_success_awarded = False

        self._mocap_prev_pos_xy = np.zeros((2, 2), dtype=np.float32)
        self._mocap_delta_pos_xy = np.zeros((2, 2), dtype=np.float32)
        self._mocap_delta_pos_norm = np.zeros((2, 2), dtype=np.float32)

        self._success_hold = 0

        # Try many times to sample a feasible + stable initial state
        for attempt in range(self.max_reset_tries):
            mujoco.mj_resetData(self.model, self.data)

            self._restore_defaults_before_randomize()
            mujoco.mj_forward(self.model, self.data)

            if self._default_mocap_pos is None:
                self._default_mocap_pos = self.data.mocap_pos.copy()
                self._ensure_mocaps_curriculum_initialized()
            if self._default_mocap_quat is None:
                self._default_mocap_quat = self.data.mocap_quat.copy()

            self.data.mocap_pos[:] = self._default_mocap_pos
            self.data.mocap_quat[:] = self._default_mocap_quat
            self._episode_mocap_quat = self.data.mocap_quat.copy()
            mujoco.mj_forward(self.model, self.data)

            self._fixed_z = np.array(
                [self.data.mocap_pos[self.mocap_id_start, 2], self.data.mocap_pos[self.mocap_id_end, 2]],
                dtype=np.float32,
            )

            # 1) desired mocap endpoints (WORLD XY)
            if self.randomize_mocap_init:
                pair = self._sample_mocap_pair_desired(self.max_reset_tries)
                if pair is None:
                    continue
                p0_des, p1_des = pair
            else:
                p0_des = self.data.mocap_pos[self.mocap_id_start, 0:2].astype(np.float32).copy()
                p1_des = self.data.mocap_pos[self.mocap_id_end, 0:2].astype(np.float32).copy()

            if (not self._in_bounds_with_half(p0_des, self._mocap_half_xy[0])) or (not self._in_bounds_with_half(p1_des, self._mocap_half_xy[1])):
                continue

            # 2) obstacles
            if self.randomize_obstacles:
                centers = self._sample_obstacles_avoiding(p0_des, p1_des, self.max_reset_tries)
                if centers is not None:
                    self._apply_obstacles_centers(centers)

            mujoco.mj_forward(self.model, self.data)

            # 3) goals (raw WORLD)
            goals_raw = self._sample_goals_raw(self.max_reset_tries)
            if goals_raw is not None:
                self._place_goal_sites_raw(goals_raw)

            mujoco.mj_forward(self.model, self.data)

            # 4) align rope base + mocap quat
            if self.align_rope_on_reset:
                v = (p1_des - p0_des).astype(np.float32)
                yaw = float(np.arctan2(float(v[1]), float(v[0]))) if float(np.linalg.norm(v)) > 1e-8 else 0.0
                q = self._quat_from_yaw(yaw)

                self.data.mocap_quat[self.mocap_id_start] = q
                self.data.mocap_quat[self.mocap_id_end] = q

                start_xyz = np.array([float(p0_des[0]), float(p0_des[1]), float(self._fixed_z[0])], dtype=np.float64)
                self._set_cb0_free_joint_pose(start_xyz, yaw)

                self._episode_mocap_quat = self.data.mocap_quat.copy()

            mujoco.mj_forward(self.model, self.data)

            # 5) init mocap consistent with rope endpoints (reduce weld shock)
            if (self.body_rope_first >= 0) and (self.body_rope_last >= 0):
                init_start_xyz = self._weld_target_mocap_xyz(self.body_rope_first, self._weld_relpos_start)
                init_end_xyz = self._weld_target_mocap_xyz(self.body_rope_last, self._weld_relpos_end)
            else:
                init_start_xyz = self.data.mocap_pos[self.mocap_id_start, :].astype(np.float32).copy()
                init_end_xyz = self.data.mocap_pos[self.mocap_id_end, :].astype(np.float32).copy()

            init_start_xyz[2] = float(self._fixed_z[0])
            init_end_xyz[2] = float(self._fixed_z[1])

            self.data.mocap_pos[self.mocap_id_start, :] = init_start_xyz
            self.data.mocap_pos[self.mocap_id_end, :] = init_end_xyz
            mujoco.mj_forward(self.model, self.data)

            # 6) interpolate to desired + stability check
            ok = True
            for k in range(self.reset_interp_steps):
                a = float(k + 1) / float(self.reset_interp_steps)

                self.data.mocap_pos[self.mocap_id_start, 0] = (1 - a) * float(init_start_xyz[0]) + a * float(p0_des[0])
                self.data.mocap_pos[self.mocap_id_start, 1] = (1 - a) * float(init_start_xyz[1]) + a * float(p0_des[1])
                self.data.mocap_pos[self.mocap_id_end, 0] = (1 - a) * float(init_end_xyz[0]) + a * float(p1_des[0])
                self.data.mocap_pos[self.mocap_id_end, 1] = (1 - a) * float(init_end_xyz[1]) + a * float(p1_des[1])

                self.data.mocap_pos[self.mocap_id_start, 2] = float(self._fixed_z[0])
                self.data.mocap_pos[self.mocap_id_end, 2] = float(self._fixed_z[1])

                if self._episode_mocap_quat is not None:
                    self.data.mocap_quat[:] = self._episode_mocap_quat

                mujoco.mj_step(self.model, self.data)

                if self._is_unstable_reset():
                    ok = False
                    break

            if not ok:
                continue

            # 7) settle
            for _ in range(self.reset_settle_steps):
                if self._episode_mocap_quat is not None:
                    self.data.mocap_quat[:] = self._episode_mocap_quat
                mujoco.mj_step(self.model, self.data)
                if self._is_unstable_reset():
                    ok = False
                    break

            if not ok:
                continue

            mujoco.mj_forward(self.model, self.data)

            # avoid starting with rope colliding (often causes huge qacc)
            if self._has_rope_obstacle_contact():
                continue

            # 8) finalize episode init
            self._set_endpoint_order_by_current_y()
            init_xy = self._get_end_xy()
            self._init_end_xy = init_xy.copy()

            self._init_rope_len = float(np.linalg.norm(init_xy[1] - init_xy[0]))
            if self.max_rope_length is None:
                self.max_rope_length = float(self._init_rope_len * self.max_rope_length_factor)

            self._prev_action[:] = 0.0

            if self.randomize_goals and (goals_raw is not None):
                self.goal_xy = self._assign_goals_by_initial_lr(init_xy, goals_raw)
                self._update_goal_sites_for_viewer()
            else:
                mode = self.goal_mode
                if mode == "auto":
                    if self.goal_site0 >= 0 and self.goal_site1 >= 0:
                        mode = "xml"
                    else:
                        mode = "fixed" if self.fixed_goals_world is not None else "mirror"

                if mode == "xml":
                    goals_xml = self._read_goals_from_xml_sites()
                    self.goal_xy = self._assign_goals_by_initial_lr(init_xy, goals_xml)
                    self._update_goal_sites_for_viewer()
                elif mode == "fixed":
                    self.goal_xy = self._assign_goals_by_initial_lr(init_xy, self.fixed_goals_world)
                    self._update_goal_sites_for_viewer()
                elif mode == "mirror":
                    self.goal_xy = self._mirror_goals_from_init(init_xy)
                    self._update_goal_sites_for_viewer()
                else:
                    raise RuntimeError(f"Unsupported goal mode: {mode}")

            d0_init = float(np.linalg.norm(init_xy[0] - self.goal_xy[0]))
            d1_init = float(np.linalg.norm(init_xy[1] - self.goal_xy[1]))
            self.prev_D = self._progress_metric_value(d0_init, d1_init)

            if self.debug_reset and (attempt % 50 == 0):
                g0w = self.data.site_xpos[self.goal_site0][:2].copy() if self.goal_site0 >= 0 else np.array([np.nan, np.nan])
                g1w = self.data.site_xpos[self.goal_site1][:2].copy() if self.goal_site1 >= 0 else np.array([np.nan, np.nan])
                mxy = self._get_mocap_pos_xy()
                print(
                    f"[reset ok] attempt={attempt} "
                    f"mocap0={mxy[0]} mocap1={mxy[1]} "
                    f"(logical_to_physical={self._logical_to_physical.tolist()}) "
                    f"goal0={g0w} goal1={g1w} "
                    f"obs0={self.data.xpos[self.obs_body_ids[0],:2]} obs1={self.data.xpos[self.obs_body_ids[1],:2]} obs2={self.data.xpos[self.obs_body_ids[2],:2]}"
                )

            # reset mocap kinematics
            self._mocap_prev_pos_xy[...] = self._get_mocap_pos_xy()
            self._mocap_delta_pos_xy[...] = 0.0
            self._mocap_delta_pos_norm[...] = 0.0

            return self._get_obs(), {}

        # ---- fallback if too many failures ----
        mujoco.mj_resetData(self.model, self.data)
        self._restore_defaults_before_randomize()
        mujoco.mj_forward(self.model, self.data)

        if self._default_mocap_pos is None:
            self._default_mocap_pos = self.data.mocap_pos.copy()
            self._ensure_mocaps_curriculum_initialized()
        if self._default_mocap_quat is None:
            self._default_mocap_quat = self.data.mocap_quat.copy()

        self.data.mocap_pos[:] = self._default_mocap_pos
        self.data.mocap_quat[:] = self._default_mocap_quat
        self._episode_mocap_quat = self.data.mocap_quat.copy()
        mujoco.mj_forward(self.model, self.data)

        self._fixed_z = np.array(
            [self.data.mocap_pos[self.mocap_id_start, 2], self.data.mocap_pos[self.mocap_id_end, 2]],
            dtype=np.float32,
        )

        self._set_endpoint_order_by_current_y()
        init_xy = self._get_end_xy()
        goals_xml = self._read_goals_from_xml_sites() if (self.goal_site0 >= 0 and self.goal_site1 >= 0) else self.fixed_goals_world
        self.goal_xy = self._assign_goals_by_initial_lr(init_xy, goals_xml)
        self._update_goal_sites_for_viewer()
        d0_init = float(np.linalg.norm(init_xy[0] - self.goal_xy[0]))
        d1_init = float(np.linalg.norm(init_xy[1] - self.goal_xy[1]))
        self.prev_D = self._progress_metric_value(d0_init, d1_init)
        self._prev_action[:] = 0.0

        self._mocap_prev_pos_xy[...] = self._get_mocap_pos_xy()
        self._mocap_delta_pos_xy[...] = 0.0
        self._mocap_delta_pos_norm[...] = 0.0

        return self._get_obs(), {}

    def step(self, action):
        self.step_count += 1

        a_raw = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        a = self._smooth_action(a_raw)

        dxy = a.reshape(2, 2) * self.action_scale
        dxy_step = dxy / float(self.frame_skip)
        dxy_step = self._limit_substep_delta(dxy_step)

        boundary_pen = 0.0
        boundary_hit_any = False
        terminated_early = False
        qacc_abs_max = 0.0
        success_at_substep = -1
        boundary_at_substep = -1

        mocap_hit_any = False
        rope_rect_hit_any = False
        mocap_hit_at_substep = -1
        rope_rect_hit_at_substep = -1

        if self._episode_mocap_quat is not None:
            self.data.mocap_quat[:] = self._episode_mocap_quat

        # per-substep stepping + fuse + success check
        sub_i = 0
        for sub_i in range(self.frame_skip):
            pen_i, hit_i = self._apply_mocap_xy_delta(dxy_step)
            boundary_pen += pen_i
            if hit_i:
                boundary_hit_any = True
                boundary_at_substep = int(sub_i)
                if self.boundary_terminate:
                    terminated_early = True
                    break

            if self._episode_mocap_quat is not None:
                self.data.mocap_quat[:] = self._episode_mocap_quat

            mujoco.mj_step(self.model, self.data)

            # B: mocap collision / overlap check (robust)
            if self._has_mocap_obstacle_contact(rect_expand=self.rope_rect_expand):
                mocap_hit_any = True
                mocap_hit_at_substep = int(sub_i)
                if self.mocap_contact_terminate:
                    terminated_early = True
                    break

            # B: rope polyline vs obstacle AABB check
            if self._rope_polyline_hits_obstacles(rect_expand=self.rope_rect_expand):
                rope_rect_hit_any = True
                rope_rect_hit_at_substep = int(sub_i)
                if self.rope_rect_terminate:
                    terminated_early = True
                    break

            unstable, qacc_abs_max = self._is_unstable()
            if unstable:
                obs = self._get_obs()
                info = {
                    "unstable": True,
                    "qacc_abs_max": qacc_abs_max,
                    "boundary_penalty": boundary_pen,
                    "unstable_substep": int(sub_i),
                    "step_count": int(self.step_count),
                    "frame_skip": int(self.frame_skip),
                    "a_raw": a_raw.copy(),
                    "a_smooth": a.copy(),
                    "dxy_step": dxy_step.copy(),
                }
                if self.report_reward_terms:
                    info["reward_terms"] = {
                        "total": -50.0,
                        "progress": 0.0,
                        "distance": 0.0,
                        "step": 0.0,
                        "control": 0.0,
                        "boundary": 0.0,
                        "extra_total": -50.0,
                        "boundary_terminate": 0.0,
                        "rope_len_terminate": 0.0,
                        "near_success": 0.0,
                        "success_terminal": 0.0,
                        "extra_rope_len_soft": 0.0,
                        "extra_mocap_collision": 0.0,
                        "extra_rope_site_collision": 0.0,
                        "extra_proximity": 0.0,
                        "extra_order": 0.0,
                        "extra_side_consistency": 0.0,
                        "extra_imbalance": 0.0,
                        "extra_stagnation": 0.0,
                    }
                return obs, -50.0, True, False, info

            if self.success_check_each_substep and (self.goal_xy is not None):
                p_now = self._get_end_xy()
                d0_now = float(np.linalg.norm(p_now[0] - self.goal_xy[0]))
                d1_now = float(np.linalg.norm(p_now[1] - self.goal_xy[1]))
                if (d0_now < self.success_thresh) and (d1_now < self.success_thresh):
                    self._success_hold += 1
                else:
                    self._success_hold = 0
                if self._success_hold >= self.success_hold_substeps:
                    terminated_early = True
                    success_at_substep = int(sub_i)
                    break

        # update mocap kinematics for observation
        substeps_done = int(sub_i + 1)
        dt_step = float(self.model.opt.timestep) * float(max(1, substeps_done))
        self._update_mocap_kinematics(dt_step)
        mocap_step_disp = np.linalg.norm(self._mocap_delta_pos_xy.astype(np.float64), axis=1)
        mocap_avg_disp = float(np.mean(mocap_step_disp))

        p = self._get_end_xy()
        p0, p1 = p[0], p[1]

        if self.goal_xy is None or self.prev_D is None:
            # safety fallback (should not happen)
            self.goal_xy = np.zeros((2, 2), dtype=np.float32) if self.goal_xy is None else self.goal_xy
            self.prev_D = 0.0 if self.prev_D is None else self.prev_D

        d0 = float(np.linalg.norm(p0 - self.goal_xy[0]))
        d1 = float(np.linalg.norm(p1 - self.goal_xy[1]))
        D_progress = self._progress_metric_value(d0, d1)
        D_distance = self._distance_metric_value(d0, d1)
        progress = float(self.prev_D - D_progress)
        self.prev_D = D_progress

        penalty_extra = 0.0
        rope_len_soft_pen = 0.0
        mocap_collision_pen = 0.0
        rope_site_collision_pen = 0.0
        proximity_pen_scaled = 0.0
        order_pen = 0.0
        side_consistency_pen = 0.0
        imbalance_pen = 0.0
        stagnation_pen = 0.0

        points_xy = [p0, p1]
        for sid in self.rope_site_ids:
            points_xy.append(self.data.site_xpos[sid][:2].copy())
        penalty_scale = self.post_obstacle_penalty_scale if self._passed_obstacles_x(points_xy) else 1.0

        # Check rope length: use endpoint distance as approximation
        # (chain length is more accurate but expensive to compute each step)
        rope_len_euclid = float(np.linalg.norm(p1 - p0))
        
        # Use chain length limit (allow some stretch beyond relaxed length)
        rope_chain_limit = float(self._rope_chain_max_len) if np.isfinite(self._rope_chain_max_len) else float('inf')
        
        # Soft penalty when rope is near taut (more sensitive)
        rope_len_violation = rope_len_euclid > rope_chain_limit * 0.95
        # Hard threshold is penalty-only (no termination).
        rope_len_hard_violation = bool(rope_len_euclid > rope_chain_limit * 1.05)
        # Rope break threshold: force terminate when severely overstretched.
        # By default this follows rope_rect_terminate (so --no-rope-terminate also disables rope break).
        rope_break_violation = bool(self.rope_break_terminate and (rope_len_euclid > rope_chain_limit * 1.20))
        if rope_len_violation:
            excess = rope_len_euclid - rope_chain_limit
            rope_len_soft_pen = self.rope_len_penalty_weight * (excess * excess)
            penalty_extra += rope_len_soft_pen

        # Mocap collision penalty
        if self._has_mocap_obstacle_contact(rect_expand=0.0):
            mocap_collision_pen = self.mocap_collision_penalty * penalty_scale
            penalty_extra += mocap_collision_pen

        # Rope site collision penalty
        # Trigger precedence:
        # 1) MuJoCo contact between rope geoms and obstacle geoms (most reliable)
        # 2) Rope polyline/AABB hit from substep detection
        # 3) Rope site point enters expanded obstacle AABB
        rope_site_hit = False
        rope_geom_contact_hit = self._has_rope_obstacle_contact()
        if rope_geom_contact_hit:
            rope_site_hit = True
        if (not rope_site_hit) and rope_rect_hit_any:
            rope_site_hit = True
        if (not rope_site_hit) and len(self.rope_site_ids) > 0:
            rects = self._obstacle_rects_xy(expand=self.rope_rect_expand)
            for sid in self.rope_site_ids:
                sxy = self.data.site_xpos[sid][:2].copy()
                if any(_point_in_rect(sxy, r) for r in rects):
                    rope_site_hit = True
                    break
        if rope_site_hit:
            rope_site_collision_pen = min(self.rope_site_collision_penalty, self.mocap_collision_penalty) * penalty_scale
            penalty_extra += rope_site_collision_pen

        # Proximity penalties: mocap and site to obstacles
        proximity_pen = 0.0
        obs_centers = [self.data.xpos[bid][:2].copy() for bid in self.obs_body_ids]
        
        # Check mocap endpoints proximity
        mocap_positions = self._get_mocap_pos_xy()
        for mpos in mocap_positions:
            for obs_xy in obs_centers:
                dist = float(np.linalg.norm(mpos - obs_xy))
                if dist < self.proximity_threshold:
                    # Quadratic penalty that increases as distance decreases
                    proximity_pen += self.proximity_penalty_weight * ((self.proximity_threshold - dist) ** 2)
        
        # Check rope site proximity
        for sid in self.rope_site_ids:
            sxy = self.data.site_xpos[sid][:2].copy()
            for obs_xy in obs_centers:
                dist = float(np.linalg.norm(sxy - obs_xy))
                if dist < self.proximity_threshold:
                    proximity_pen += self.proximity_penalty_weight * ((self.proximity_threshold - dist) ** 2)
        
        proximity_pen_scaled = proximity_pen * penalty_scale
        penalty_extra += proximity_pen_scaled

        eps = self.order_eps
        if D_progress < self.order_free_radius:
            order_violation = False
        else:
            if self._lower_ep == 0:
                order_violation = (p0[1] > p1[1] + eps)
            else:
                order_violation = (p1[1] > p0[1] + eps)

        if order_violation:
            order_pen = self.order_violation_penalty
            penalty_extra += order_pen

        # Side consistency check (prevent forking)
        side_violation = False
        if self.side_consistency_check and len(self.obs_body_ids) > 0:
            # Check if endpoints are on opposite sides of any obstacle
            for bid in self.obs_body_ids:
                obs_center = self.data.xpos[bid][:2].copy()
                
                # Get obstacle size (half-extents)
                gid = self.model.body_geomadr[bid]  # First geom of this body
                obs_half_x = float(self.model.geom_size[gid][0])
                obs_half_y = float(self.model.geom_size[gid][1])
                
                # Expand obstacle for checking (add expand margin)
                expand = float(self.side_consistency_expand)
                obs_half_x_exp = obs_half_x + expand
                obs_half_y_exp = obs_half_y + expand
                
                # Check X-axis separation (left/right sides)
                p0_left_of_obs = (p0[0] < obs_center[0] - obs_half_x_exp)
                p0_right_of_obs = (p0[0] > obs_center[0] + obs_half_x_exp)
                p1_left_of_obs = (p1[0] < obs_center[0] - obs_half_x_exp)
                p1_right_of_obs = (p1[0] > obs_center[0] + obs_half_x_exp)
                
                # Check Y-axis separation (top/bottom sides)
                p0_below_obs = (p0[1] < obs_center[1] - obs_half_y_exp)
                p0_above_obs = (p0[1] > obs_center[1] + obs_half_y_exp)
                p1_below_obs = (p1[1] < obs_center[1] - obs_half_y_exp)
                p1_above_obs = (p1[1] > obs_center[1] + obs_half_y_exp)
                
                # Check if endpoints are on opposite sides (forking detected)
                x_forking = (p0_left_of_obs and p1_right_of_obs) or (p0_right_of_obs and p1_left_of_obs)
                y_forking = (p0_below_obs and p1_above_obs) or (p0_above_obs and p1_below_obs)
                
                if x_forking or y_forking:
                    side_violation = True
                    break
            
            if side_violation:
                side_consistency_pen = self.side_consistency_penalty
                penalty_extra += side_consistency_pen
                if self.side_consistency_terminate:
                    terminated_early = True

        imbalance_pen = self.imbalance_penalty_weight * abs(d0 - d1)
        if imbalance_pen > 0.0:
            penalty_extra += float(imbalance_pen)

        # Rope-obstacle contact penalty removed (no obstacle observation)

        dist_penalty = self.dist_weight * D_distance

        progress_term = self.progress_weight * progress
        distance_term = -dist_penalty
        step_term = -self.step_penalty
        control_term = -self.ctrl_weight * float(np.dot(a, a))
        boundary_term = -boundary_pen
        extra_rope_len_soft_term = -rope_len_soft_pen
        extra_mocap_collision_term = -mocap_collision_pen
        extra_rope_site_collision_term = -rope_site_collision_pen
        extra_proximity_term = -proximity_pen_scaled
        extra_order_term = -order_pen
        extra_side_consistency_term = -side_consistency_pen
        extra_imbalance_term = -imbalance_pen
        extra_stagnation_term = 0.0
        extra_total_term = (
            extra_rope_len_soft_term
            + extra_mocap_collision_term
            + extra_rope_site_collision_term
            + extra_proximity_term
            + extra_order_term
            + extra_side_consistency_term
            + extra_imbalance_term
            + extra_stagnation_term
        )

        reward = (
            progress_term
            + distance_term
            + step_term
            + control_term
            + boundary_term
            + extra_total_term
        )

        boundary_terminate_term = 0.0
        if boundary_hit_any and self.boundary_terminate:
            boundary_terminate_term = -float(self.boundary_terminate_penalty)
            reward += boundary_terminate_term

        rope_len_terminate_term = 0.0
        if rope_len_hard_violation:
            rope_len_terminate_term = -float(self.rope_len_terminate_penalty)
            reward += rope_len_terminate_term
        # Obstacle-related termination penalties removed

        # Check if both mocap endpoints are within their respective goal thresholds
        is_success = (d0 < self.success_thresh) and (d1 < self.success_thresh)

        # Stagnation penalty: only when collision zone is active and motion/progress are both tiny.
        if self.stagnation_penalty_enable and rope_site_hit and (not is_success):
            progress_small = abs(progress) < self.stagnation_progress_eps
            disp_small = mocap_avg_disp < self.stagnation_mocap_disp_eps
            if progress_small and disp_small:
                self._stagnation_counter += 1
            else:
                self._stagnation_counter = 0
            if self._stagnation_counter >= self.stagnation_warmup_steps:
                over_steps = int(self._stagnation_counter - self.stagnation_warmup_steps + 1)
                stagnation_pen = min(self.stagnation_penalty_max, float(over_steps) * self.stagnation_penalty_slope)
        else:
            self._stagnation_counter = 0
        if stagnation_pen > 0.0:
            extra_stagnation_term = -float(stagnation_pen)
            extra_total_term += extra_stagnation_term
            reward += extra_stagnation_term

        # Near-success shaping with optional anti-exploitation gates.
        near_success_bonus = 0.0
        if (not is_success) and (self.near_success_thresh > self.success_thresh):
            c0 = float(np.clip(1.0 - (d0 / self.near_success_thresh), 0.0, 1.0))
            c1 = float(np.clip(1.0 - (d1 / self.near_success_thresh), 0.0, 1.0))
            if self.near_success_closeness_mode == "min":
                closeness = min(c0, c1)
            else:
                closeness = 0.5 * (c0 + c1)

            near_gate = True
            if self.near_success_require_both:
                near_gate = (d0 < self.near_success_thresh) and (d1 < self.near_success_thresh)

            if near_gate:
                near_val = self.near_success_bonus * closeness
                if self.near_success_once:
                    if (not self._near_success_awarded) and near_val > 0.0:
                        near_success_bonus = near_val
                        self._near_success_awarded = True
                else:
                    near_success_bonus = near_val
            reward += near_success_bonus
        near_success_term = float(near_success_bonus)

        terminated = bool(
            terminated_early
            or is_success
            or (boundary_hit_any and self.boundary_terminate)
            or rope_break_violation
        )

        truncated = self.step_count >= self.max_steps

        def _reward_terms_payload(total_reward: float, success_terminal_term: float) -> dict[str, float]:
            return {
                "total": float(total_reward),
                "progress": float(progress_term),
                "distance": float(distance_term),
                "step": float(step_term),
                "control": float(control_term),
                "boundary": float(boundary_term),
                "extra_total": float(extra_total_term),
                "boundary_terminate": float(boundary_terminate_term),
                "rope_len_terminate": float(rope_len_terminate_term),
                "near_success": float(near_success_term),
                "success_terminal": float(success_terminal_term),
                "extra_rope_len_soft": float(extra_rope_len_soft_term),
                "extra_mocap_collision": float(extra_mocap_collision_term),
                "extra_rope_site_collision": float(extra_rope_site_collision_term),
                "extra_proximity": float(extra_proximity_term),
                "extra_order": float(extra_order_term),
                "extra_side_consistency": float(extra_side_consistency_term),
                "extra_imbalance": float(extra_imbalance_term),
                "extra_stagnation": float(extra_stagnation_term),
            }

        success_terminal_term = 0.0

        if self.order_terminate and order_violation:
            info = {
                "D": D_progress, "distance_metric_value": D_distance, "d0": d0, "d1": d1,
                "progress": progress,
                "rope_len": rope_len_euclid, "max_rope_length": rope_chain_limit,
                "rope_len_violation": rope_len_violation,
                "order_violation": bool(order_violation), "order_eps": float(self.order_eps),
                "side_violation": bool(side_violation),
                "boundary_penalty": boundary_pen,
                "boundary_hit": bool(boundary_hit_any),
                "boundary_at_substep": int(boundary_at_substep),
                "mocap_hit_obstacle": bool(mocap_hit_any),
                "mocap_hit_at_substep": int(mocap_hit_at_substep),
                "rope_rect_hit": bool(rope_rect_hit_any),
                "rope_rect_hit_at_substep": int(rope_rect_hit_at_substep),
                "rope_geom_contact_hit": bool(rope_geom_contact_hit),
                "rope_site_hit": bool(rope_site_hit),
                "mocap_avg_disp": float(mocap_avg_disp),
                "stagnation_counter": int(self._stagnation_counter),
                "stagnation_penalty_applied": float(stagnation_pen),
                "p_xy": p, "g_xy": self.goal_xy.copy(),
                "goal_mode": self.goal_mode,
                "action_smoothing": self.action_smoothing,
                "action_smoothing_alpha": float(self.action_smoothing_alpha),
                "max_substep_delta": self.max_substep_delta,
                "include_prev_action": self.include_prev_action,
                "success_hold": int(self._success_hold),
                "terminated_early": bool(terminated_early),
                "success_at_substep": int(success_at_substep),
                "rope_chain_max_len": float(self._rope_chain_max_len),
                "rope_len_hard_violation": bool(rope_len_hard_violation),
                "rope_break": bool(rope_break_violation),
                "is_success": bool(is_success),
                "near_success_bonus": float(near_success_bonus),
            }
            if self.report_reward_terms:
                info["reward_terms"] = _reward_terms_payload(total_reward=reward, success_terminal_term=success_terminal_term)
            return self._get_obs(), float(reward), True, False, info

        # Only give success reward when both mocap endpoints reach their goals
        if terminated and is_success:
            speed = 1.0 - (float(self.step_count) / float(self.max_steps))
            success_terminal_term = float(self.success_reward + self.success_speed_bonus * speed)
            reward += success_terminal_term

        info = {
            "D": D_progress, "distance_metric_value": D_distance, "d0": d0, "d1": d1,
            "progress": progress,
            "rope_len": rope_len_euclid, "max_rope_length": rope_chain_limit,
            "rope_len_violation": rope_len_violation,
            "order_violation": bool(order_violation), "order_eps": float(self.order_eps),
            "side_violation": bool(side_violation),
            "boundary_penalty": boundary_pen,
            "boundary_hit": bool(boundary_hit_any),
            "boundary_at_substep": int(boundary_at_substep),
            "mocap_hit_obstacle": bool(mocap_hit_any),
            "mocap_hit_at_substep": int(mocap_hit_at_substep),
            "rope_rect_hit": bool(rope_rect_hit_any),
            "rope_rect_hit_at_substep": int(rope_rect_hit_at_substep),
            "rope_geom_contact_hit": bool(rope_geom_contact_hit),
            "rope_site_hit": bool(rope_site_hit),
            "mocap_avg_disp": float(mocap_avg_disp),
            "stagnation_counter": int(self._stagnation_counter),
            "stagnation_penalty_applied": float(stagnation_pen),
            "p_xy": p,
            "g_xy": self.goal_xy.copy(),
            "goal_mode": self.goal_mode,
            "action_smoothing": self.action_smoothing,
            "action_smoothing_alpha": float(self.action_smoothing_alpha),
            "max_substep_delta": self.max_substep_delta,
            "include_prev_action": self.include_prev_action,
            "success_hold": int(self._success_hold),
            "terminated_early": bool(terminated_early),
            "success_at_substep": int(success_at_substep),
            "order_free_radius": float(self.order_free_radius),
            "rope_chain_max_len": float(self._rope_chain_max_len),
            "rope_len_hard_violation": bool(rope_len_hard_violation),
            "rope_break": bool(rope_break_violation),
            "is_success": bool(is_success),
            "near_success_bonus": float(near_success_bonus),
        }
        if self.report_reward_terms:
            info["reward_terms"] = _reward_terms_payload(total_reward=reward, success_terminal_term=success_terminal_term)

        return self._get_obs(), float(reward), bool(terminated), bool(truncated), info

    # ---------------- render/close (optional) ----------------
    def render(self):
        if self.render_mode is None:
            return None
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                # default size; change if you want
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()
        if self.render_mode == "human":
            # Minimal: rely on your own viewer script; keep env clean for SubprocVecEnv.
            # If you want an interactive viewer, do it in a separate eval/render script.
            return None
        return None

    def close(self):
        try:
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None
        except Exception:
            pass
