# Rope Mocap PPO Technical Documentation (Code Snapshot)

## 0. Scope And Version
- Purpose: describe the current repository snapshot, including the algorithm, task objective, environment model, reward design, training/evaluation scripts, and CLI interfaces.
- Code baseline:
  - `rope_mocap_env.py`
  - `train_ppo_rope.py`
  - `eval_render_ppo_rope.py`
  - `simulation_env/world(box_cable).xml`
- Unit convention: length is measured in `m`, environment interaction count is measured in `step`, and training budget is measured in `timesteps`.
- This document follows the current code snapshot. It does not attempt to reconstruct every historical experiment described in older README files.
- No physical `MODEL_TB_EVAL_REPORT.md` file was found in the repository; this update does not create or overwrite that file.

### 0.1 Public API / Interface Changes
- This update synchronizes code and documentation for two features: live reward bar visualization during evaluation and periodic training checkpoints.
- New environment parameter:
  - `report_reward_terms` (default `False`), used to expose per-step reward decomposition through `info`.
- New evaluation CLI options:
  - `--show-reward-bars`
  - `--reward-bars-granularity`
  - `--reward-bars-y-max`
  - `--reward-bars-anchor`
- New training CLI options:
  - `--checkpoint-freq`
  - `--checkpoint-dir`
  - `--checkpoint-prefix`
  - `--checkpoint-keep-last`
- The mocap-obstacle collision field name is unified as `mocap_hit_obstacle` in both the environment and evaluation script.

### 0.2 Change Summary
- Goal:
  - Visualize per-step reward decomposition while running the evaluation script, making it easier to diagnose whether the reward design is behaving as intended.
- Scope:
  - Evaluation visualization through a MuJoCo viewer overlay.
  - Extension of environment `info` with reward decomposition.
  - Periodic checkpoint support during training.
- Non-goals:
  - Do not change default training behavior.
  - Do not enable reward bars or periodic checkpoints by default; both require explicit CLI options.

## 1. Algorithm And Task Objective

### 1.1 Algorithm
- Reinforcement learning algorithm: Stable-Baselines3 `PPO` (Proximal Policy Optimization).
- Policy type: continuous-action `MlpPolicy`; actions are sampled from a Gaussian policy.
- Action space: `Box(-1, 1, shape=(4,))`, corresponding to incremental XY control of two mocap endpoints.

### 1.2 Task Objective
- Control two mocap endpoints (`box_start`, `box_end`) to move a rope.
- Avoid obstacles in the scene.
- Drive both rope endpoints to their assigned target sites; success requires both endpoints to satisfy the success threshold.

### 1.3 Current Default Observation Dimension (54)
- With the current XML and default observation switches, the observation dimension is `54` (`env.observation_space.shape == (54,)` in the current snapshot).
- Components:
  - `rel_goal`: 4 dimensions.
  - `rel_ends`: 2 dimensions.
  - `mocap_abs`: 4 dimensions.
  - `mocap_kin(delta norm)`: 4 dimensions, enabled by default.
  - `rope_sites_rel_to_obstacles`: `2 * n_sites * n_obs = 2 * 4 * 3 = 24` dimensions.
  - `mocap_rel_to_obstacles`: `2 * 2 * n_obs = 12` dimensions.
  - `prev_action`: 4 dimensions, enabled by default.

## 2. Environment Model

### 2.1 Static Scene Entities (XML + Initial `mj_forward` State)

#### 2.1.1 Mocap Endpoints
| Entity | Type | Initial world coordinate `(x,y,z)` | Size (half extents) |
|---|---|---|---|
| `box_start` | mocap body + box geom | `(0.25, 0.25, 0.01)` | `(0.01, 0.01, 0.01)` |
| `box_end` | mocap body + box geom | `(0.20, 0.55, 0.01)` | `(0.01, 0.01, 0.01)` |

#### 2.1.2 Goals
| Entity | Type | Initial world coordinate `(x,y,z)` | Size |
|---|---|---|---|
| `goal0` | site sphere | `(0.95, 0.00, 0.01)` | radius `0.015` |
| `goal1` | site sphere | `(0.95, -0.20, 0.01)` | radius `0.015` |

#### 2.1.3 Obstacles
| Entity | Type | Center coordinate `(x,y,z)` | Size (box half extents) |
|---|---|---|---|
| `box_geom_0` (`box_0`) | box geom | `(0.35, 0.10, 0.15)` | `(0.025, 0.025, 0.15)` |
| `box_geom_1` (`box_1`) | box geom | `(0.40, 0.55, 0.05)` | `(0.025, 0.025, 0.05)` |
| `box_geom_2` (`box_2`) | box geom | `(0.45, 0.35, 0.05)` | `(0.025, 0.025, 0.05)` |

#### 2.1.4 Rope Sites
These sites are commonly used for observations and evaluation.

| Site name | Initial world coordinate `(x,y,z)` | Site size |
|---|---|---|
| `S_first` | `(0.25, 0.25, 0.05)` | `0.005` |
| `cable_site_1` | `(0.25, 0.3342104, 0.05)` | `0.01` |
| `cable_site_2` | `(0.25, 0.4184208, 0.05)` | `0.01` |
| `cable_site_3` | `(0.25, 0.5026312, 0.05)` | `0.01` |
| `cable_site_4` | `(0.25, 0.5868417, 0.05)` | `0.01` |
| `S_last` | `(0.25, 0.6499995, 0.05)` | `0.005` |

#### 2.1.5 Rope Geometry Statistics
- Rope geom names: `G0..G18`, for `19` capsule segments.
- Each capsule segment in the current XML uses:
  - Radius: `0.008 m`.
  - Half length: `0.0105263 m`.
  - Approximate cylinder length: `2 * 0.0105263 = 0.0210526 m`.
- The environment initialization computes a structural upper bound for the chain length: `_rope_chain_max_len ~= 0.3789469 m`.

### 2.2 Reset And Randomization Model

#### 2.2.1 Randomization Switches
- `randomize_goals`: randomize target locations.
- `randomize_obstacles`: randomize obstacle centers.
- `randomize_mocap_init`: randomize initial mocap endpoints.

#### 2.2.2 Default Randomization Ranges
- Goals:
  - `goal_x_range=(0.9, 1.0)`
  - `goal_y_range=(-0.30, 0.65)`
  - `goal_pair_dist_range=(0.1, 0.3)`
- Obstacles:
  - `obstacle_x_range=(0.30, 0.85)`
  - `obstacle_y_range=(-0.30, 0.65)`
  - `obstacle_min_pair_dist=0.34`
- Mocap initialization:
  - `mocap_x_range=(0.0, 0.2)`
  - `mocap_y_range=(-0.30, 0.65)`
  - `mocap_pair_dist_range=(0.16, 0.35)`

#### 2.2.3 Goal Assignment Rule
- Rule function: `_assign_goals_by_initial_lr(init_xy, goals_raw)`.
- Logic: sort initial endpoints by their `Y` coordinate. Assign the lower endpoint to the lower goal and the higher endpoint to the higher goal.
- Consequence: assignment is not a fixed `endpoint0 -> goal0` mapping; it is determined dynamically from the initial geometry in each episode.

#### 2.2.4 Deterministic Reset Conditions
- When `randomize_goals=False`, `randomize_obstacles=False`, and `randomize_mocap_init=False`:
  - `goal_mode` uses `fixed` in the training factory logic.
  - `deterministic_reset=True` in the training factory logic.
- This configuration is used for reproducible experiments and deterministic baselines.

## 3. Reward Function Design
This section follows the current `step()` implementation.

### 3.1 Variables
Parameters:
- Endpoint positions: \(p_0, p_1 \in \mathbb{R}^2\)
- Goal positions: \(g_0, g_1 \in \mathbb{R}^2\)
- Smoothed action: \(a_t \in \mathbb{R}^4\)

Definitions:
\[
D_t = \|p_0-g_0\|_2 + \|p_1-g_1\|_2
\]
\[
\Delta D_t = D_{t-1} - D_t
\]

Notes:
- \(D_t\) is the total distance from both endpoints to their assigned goals.
- \(\Delta D_t\) is the distance improvement relative to the previous step. A positive value means the endpoints moved closer to the goals.

### 3.2 Main Reward Formula
Parameters:
- \(w_p=\texttt{progress\_weight}\)
- \(w_d=\texttt{dist\_weight}\)
- \(w_s=\texttt{step\_penalty}\)
- \(w_c=\texttt{ctrl\_weight}\)

Formula:
\[
r_t
=
w_p \Delta D_t
- w_d D_t
- w_s
- w_c\|a_t\|_2^2
- P_{\text{boundary}}
- P_{\text{extra}}
\]

Notes:
- The first four terms represent progress reward, distance shaping, time cost, and control cost.
- \(P_{\text{boundary}}\) aggregates boundary-related penalties.
- \(P_{\text{extra}}\) aggregates obstacle, rope-length, ordering, and side-consistency penalties.

### 3.3 Reward And Penalty Terms

#### 1) Progress Reward
Parameter: `progress_weight = 100.0`

```python
progress = prev_D - D  # Positive when D decreases.
reward += progress_weight * progress
```

Notes:
- \(D=\|p_0-g_0\|_2+\|p_1-g_1\|_2\).
- This is the main driving term and encourages the policy to reduce total goal distance at each step.

#### 2) Distance Penalty
Parameter: `dist_weight = 0.2`

```python
dist_penalty = dist_weight * D
reward -= dist_penalty
```

Notes:
- This prevents the policy from only optimizing instantaneous progress and keeps the full trajectory biased toward the target region.

#### 3) Step Penalty
Parameter: `step_penalty = 0.001`

```python
reward -= step_penalty
```

Notes:
- This discourages unnecessary delay and encourages faster completion.

#### 4) Control Cost
Parameter: `ctrl_weight = 0.001`

```python
reward -= ctrl_weight * np.dot(a, a)  # a is the smoothed action.
```

Notes:
- This discourages large actions and reduces jitter or impact-like motion.

#### 5) Boundary Penalty
Parameters: `boundary_penalty = 0.1`, `boundary_terminate_penalty = 5.0`

```python
# Accumulate boundary_penalty for every substep that touches the boundary.
boundary_pen += pen_i
reward -= boundary_pen

# If boundary termination is enabled, add a terminal penalty.
if boundary_hit_any and boundary_terminate:
    reward -= boundary_terminate_penalty
```

Notes:
- `boundary_penalty` is a process penalty and may accumulate.
- `boundary_terminate_penalty` is an additional terminal penalty.

#### 6) Extra Penalty Aggregate
Parameter: `penalty_extra`, composed of the terms below.

```python
penalty_extra = (
    rope_len_soft_pen
    + mocap_collision_pen
    + rope_site_collision_pen
    + proximity_pen
    + order_pen
    + side_consistency_pen
)
reward -= penalty_extra
```

Notes:
- This corresponds to \(P_{\text{extra}}\) in the main formula.
- Obstacle-related subterms may be multiplied by the post-obstacle scale `penalty_scale`.

#### 7) Rope Length Soft Penalty, Hard Threshold Penalty, And Rope Break Termination
Parameters: `rope_len_penalty_weight = 1.0`, `rope_len_terminate_penalty = 5.0`

```python
rope_len_euclid = np.linalg.norm(p1 - p0)
rope_chain_limit = _rope_chain_max_len

rope_len_violation = rope_len_euclid > rope_chain_limit * 0.95
if rope_len_violation:
    excess = rope_len_euclid - rope_chain_limit
    penalty_extra += rope_len_penalty_weight * (excess * excess)

rope_len_hard_violation = (rope_len_euclid > rope_chain_limit * 1.05)
if rope_len_hard_violation:
    reward -= rope_len_terminate_penalty

rope_break = rope_break_terminate and (rope_len_euclid > rope_chain_limit * 1.20)
if rope_break:
    terminated = True
```

Notes:
- At `0.95 * chain_limit`, the soft rope-length penalty region begins.
- At `1.05 * chain_limit`, the hard threshold penalty is applied; it is only a penalty and does not terminate the episode by itself.
- At `1.20 * chain_limit`, `rope_break` is triggered and the episode terminates.
- `rope_break_terminate` follows `rope_rect_terminate` by default. Therefore, using `--no-rope-terminate` in the trainer also disables rope-break termination.

#### 8) Mocap Collision Penalty
Parameter: `mocap_collision_penalty = 5.0`

```python
if _has_mocap_obstacle_contact(rect_expand=0.0):
    penalty_extra += mocap_collision_penalty * penalty_scale
```

Notes:
- `penalty_scale` defaults to 1. If `post_obstacle_penalty_scale < 1` is configured and the agent has already passed the obstacle region, the penalty is reduced.

#### 9) Rope Site Collision Penalty
Parameter: `rope_site_collision_penalty = 2.0`

```python
if rope_site_hit:
    penalty_extra += min(rope_site_collision_penalty, mocap_collision_penalty) * penalty_scale
```

Notes:
- The penalty is explicitly capped and does not exceed `mocap_collision_penalty`.
- `rope_site_hit` covers two triggers:
  - A rope site enters an obstacle AABB with `expand=rope_rect_expand`.
  - The rope polyline intersects an obstacle and the step subloop has detected `rope_rect_hit_any=True`.

#### 10) Proximity Penalty (Mocap + Rope Sites)
Parameters: `proximity_penalty_weight = 1.0`, `proximity_threshold = 0.1`

```python
if dist < proximity_threshold:
    proximity_pen += proximity_penalty_weight * ((proximity_threshold - dist) ** 2)
penalty_extra += proximity_pen * penalty_scale
```

Notes:
- This is a quadratic penalty. The closer the controlled object is to the obstacle center, the larger the penalty.

#### 11) Order Violation Penalty
Parameters: `order_violation_penalty = 2.0`, `order_free_radius = 0.12`, `order_eps = 1e-3`

```python
if D >= order_free_radius and order_violation:
    penalty_extra += order_violation_penalty
```

Notes:
- Far from the goals, the policy is encouraged to preserve the initial vertical ordering of the endpoints. Near the target area, this constraint is relaxed.

#### 12) Side Consistency Penalty
Parameter: `side_consistency_penalty = 15.0`; the check is disabled by default.

```python
if side_consistency_check and side_violation:
    penalty_extra += side_consistency_penalty
    if side_consistency_terminate:
        terminated_early = True
```

Notes:
- This discourages forked paths where the two endpoints pass on different sides of an obstacle.

#### 13) Near-Success Bonus
Parameters: `near_success_thresh = 0.08`, `near_success_bonus = 5.0`

```python
if (not is_success) and (near_success_thresh > success_thresh):
    c0 = np.clip(1 - d0 / near_success_thresh, 0.0, 1.0)
    c1 = np.clip(1 - d1 / near_success_thresh, 0.0, 1.0)
    closeness = 0.5 * (c0 + c1)
    reward += near_success_bonus * closeness
```

Notes:
- The term uses average closeness over both endpoints to provide a smooth gradient. This is less strict than requiring both endpoints to be close at the same time.

#### 14) Success Terminal Reward
Parameters: `success_reward = 400.0`, `success_speed_bonus = 50.0`

```python
if terminated and is_success:
    speed = 1.0 - (step_count / max_steps)
    reward += success_reward + success_speed_bonus * speed
```

Notes:
- This is only granted when both endpoints reach the success threshold.
- The earlier the success occurs, the larger the speed bonus.

### 3.7 Reward-Term Observability
- Entry switch: `RopeMocapAvoidEnv(..., report_reward_terms=False)`.
- When `report_reward_terms=True`, the `info` returned by `step()` includes a `reward_terms` dictionary.
- `major` granularity terms, used by the evaluation reward bar in `major` mode:
  - `total`
  - `progress`
  - `distance`
  - `step`
  - `control`
  - `boundary`
  - `extra_total`
  - `boundary_terminate`
  - `rope_len_terminate`
  - `near_success`
  - `success_terminal`
- `fine` granularity terms, used by the evaluation reward bar in `fine` mode to expand `extra_total`:
  - `extra_rope_len_soft`
  - `extra_mocap_collision`
  - `extra_rope_site_collision`
  - `extra_proximity`
  - `extra_order`
  - `extra_side_consistency`
  - `extra_imbalance` (added in v5)
- Numerical consistency requirement:
  - The sum of `major` subterms should equal `total` within floating-point tolerance, for example `1e-6`.
  - Fine-grained terms are represented as signed contributions to the final reward; penalty terms are negative.

### 3.8 Removed Historical Parameters
A set of historical parameters that were no longer connected to the main reward path has been removed from `RopeMocapAvoidEnv.__init__`.

The current `step()` implementation no longer reads those historical parameters.

## 4. Training Script Design (`train_ppo_rope.py`)

### 4.1 Main Flow (`main()`)
1. Parse CLI arguments and validate consistency, such as `log_std_min <= log_std_max` and valid evaluation settings.
2. Parse the network architecture and activation function, then compute the scalar form of `max_substep_delta`.
3. Save the run configuration to `train_config.json`.
4. Run a smoke test (`reset + one step`) to verify that the environment can execute.
5. Build the parallel environment factory `make_env_fn` and create `SubprocVecEnv`.
6. Restore or create `VecNormalize` according to the CLI configuration.
7. Initialize PPO according to the selected resume strategy:
   - `policy_transfer_override`
   - `policy_transfer_full_load`
   - `full_load`
   - training from scratch
8. Save the effective hyperparameter snapshot to `effective_hparams.json`.
9. Build the callback chain:
   - Progress-bar callback.
   - `LogStdControlCallback`.
   - `PeriodicCheckpointCallback`, which saves checkpoints by timestep.
   - `DeterministicEvalCallback`, which performs periodic evaluation, best-checkpoint updates, and optional early stopping.
10. Execute `model.learn(...)`.
11. Save the model as `ppo_rope.zip`; if normalization is used, save `vecnorm.pkl`.

### 4.2 Parallel Environment Logic
- Default vector environment: `SubprocVecEnv(start_method="spawn")`.
- Each worker uses `seed + rank`.
- If all three randomization switches are disabled, the environment uses deterministic reset for reproducible experiments.

### 4.3 VecNormalize Logic
- Prefer `--load-vecnorm` when restoring historical normalization statistics.
- Otherwise, create `VecNormalize` when `--norm-obs` or `--norm-reward` is enabled.
- Save the final statistics to `vecnorm.pkl` after training.

### 4.4 Resume Strategies
- `policy_transfer` + `resume_override_hparams=True`:
  - Load old model parameters.
  - Create a new PPO instance using the current CLI.
  - Transfer non-optimizer parameters so policy weights are reused while new hyperparameters take effect.
- `policy_transfer` + `resume_override_hparams=False`:
  - Directly call `PPO.load`, preserving the old model hyperparameter state.
- `full_load`:
  - Fully load the old model. Even if `resume_override_hparams=True`, the script only warns and does not override core PPO hyperparameters.

### 4.5 Periodic Evaluation And Early Stopping
- `DeterministicEvalCallback` runs deterministic and stochastic evaluation.
- It records `success_rate`, `mean_ep_len`, `mean_ep_ret`, `mean_d0`, and `mean_d1`.
- When deterministic success rate improves, it saves:
  - `best_det_model.zip`
  - `best_det_vecnorm.pkl`
  - `best_det_summary.json`
- Training can stop early after `target_det_success` is reached for the required number of consecutive evaluations.

### 4.6 Periodic Checkpointing
- Implemented by `PeriodicCheckpointCallback`; the trigger is `num_timesteps`, not episode count.
- Enabled through `--checkpoint-freq`; `0` disables periodic checkpoints.
- Each trigger saves:
  - `<prefix>_step_<timesteps>.zip`
  - `<prefix>_step_<timesteps>.vecnorm.pkl`, when `VecNormalize` is active.
- `--checkpoint-keep-last` keeps only the most recent N checkpoints and removes older files. `0` means no cleanup.

## 5. Evaluation Script Design (`eval_render_ppo_rope.py`)

### 5.1 Core Design
- Uses a single environment and calls `env.step()` directly. This avoids double-randomization issues caused by automatic `DummyVecEnv` reset.
- Supports two-stage execution:
  - Stage 1: viewer rendering, optionally in real time.
  - Stage 2: fast headless statistics collection.
- Supports pure headless evaluation through `--headless`.

### 5.2 Observation Normalization
- If `--vecnorm` is provided, it is used only for `normalize_obs`.
- The script explicitly sets `vnorm.training=False` and `vnorm.norm_reward=False`; evaluation does not update reward normalization statistics.

### 5.3 Episode Control
- Normal mode: collect exactly `--episodes` episodes.
- `--only-success` mode: count only successful trajectories, with at most `--max-trials` attempts.
- `--reset-seed` enables reproducible reset sequences with trial-index increments.

### 5.4 Statistics Output
- Per episode, the script prints return, length, success flag, final distances, and failure reason.
- The final summary includes:
  - `success_rate`
  - `mean_ep_len`
  - `mean_ep_return`
  - `mean_final_d0/d1`
  - `failure_reasons` counts
- `--json-out` appends results in this structure:
  - `{"runs":[...]}`
- Common failure reason keys include `boundary_collision`, `mocap_collision`, `rope_collision`, `rope_break`, `rope_length_violation`, and `max_steps_reached`.

### 5.5 Field Consistency
- The evaluation script uses `mocap_hit_obstacle` when deriving failure reasons.
- The environment `info` output uses the same key.
- This keeps the "mocap collision" count in `_get_failure_reason()` aligned with environment output.
- Additional consistency rule: if `info["rope_break"] == True`, the evaluator maps the failure reason to `rope_break`.

### 5.6 Live Reward Bars In The Viewer
- Display method: MuJoCo viewer overlay; no matplotlib dependency is required for the live display.
- Switches and modes:
  - `--show-reward-bars`: enable reward bars.
  - `--reward-bars-granularity {major,fine}`: choose granularity, default `major`.
  - `--reward-bars-y-max`: optional fixed absolute y-axis bound; omitted means adaptive scaling.
  - `--reward-bars-anchor`: set the overlay anchor, default `bottom_center`; runtime hotkeys can change it.
- Applicability:
  - Only active in viewer mode.
  - If `--headless` and `--show-reward-bars` are both set, the script disables plotting and prints an explanatory message.
- Passive viewer controls:
  - `Space` / `P`: pause and resume.
  - `1..6`: switch reward bar location (BL/BC/BR/TL/TC/TR).
  - `[` / `]`: cycle through reward bar locations.
- Data source:
  - The evaluation environment enables `report_reward_terms=True` and reads `info["reward_terms"]` at every step.

### 5.7 Manual Radius Evaluation Mode
- New CLI: `--rand-radius <r>`.
- If omitted, full-range randomization semantics are preserved, subject to `--no-rand*` toggles.
- If provided, the evaluator calls the environment radius setters for each enabled randomization group and relies on environment-side clipping with `min(r, r_max)`.
- If provided while all randomization groups are disabled, the evaluator prints a warning and continues.
- JSON output includes:
  - `rand_radius_requested`
  - `rand_radius_mode`
  - `effective_random_radius`

## 6. CLI Summary

### 6.1 Training Script CLI (Primary Groups)

#### A) Paths, Resume, And Basic Configuration
| Option | Default | Purpose |
|---|---|---|
| `--xml` | required | MuJoCo XML path. |
| `--outdir` | `./runs/exp` | Training output directory. |
| `--seed` | `0` | Training seed. |
| `--load-model` | `None` | Model path for continued training. |
| `--load-vecnorm` | `None` | Restore observation/reward normalization statistics. |
| `--resume-mode` | `policy_transfer` | Resume mode: `policy_transfer` or `full_load`. |
| `--resume-override-hparams` | `True` | Override hyperparameters with current CLI under policy transfer. |
| `--no-resume-override-hparams` | `False` | Disable hyperparameter override when resuming. |

#### B) Environment Dynamics And Reward
| Option | Default | Purpose |
|---|---|---|
| `--n-envs` | `8` | Number of parallel environments. |
| `--frame-skip` | `8` | Number of physics substeps per decision step. |
| `--action-scale` | `0.001` | Scale from normalized action to XY displacement. |
| `--max-steps` | `3000` | Maximum steps per episode. |
| `--max-substep-delta` | `0.02` | Maximum displacement per substep; scalar or 2/3D input is supported. |
| `--mocap-collision-penalty` | `5.0` | Mocap collision penalty. |
| `--proximity-penalty-weight` | `1.0` | Proximity penalty weight. |
| `--proximity-threshold` | `0.1` | Proximity penalty threshold. |
| `--success-thresh` | `0.05` | Success radius threshold for both endpoints. |
| `--side-consistency-check` | `False` | Enable anti-forking side-consistency check. |
| `--side-consistency-penalty` | `15.0` | Side-consistency penalty. |
| `--side-consistency-expand` | `0.02` | Obstacle expansion used by the side-consistency check. |
| `--side-consistency-terminate` | `False` | Terminate on side-consistency violation. |
| `--randomize-goals` | `False` | Enable goal randomization. |
| `--randomize-obstacles` | `False` | Enable obstacle randomization. |
| `--randomize-mocap-init` | `False` | Enable random initial mocap endpoints. |
| `--no-rope-terminate` | `False` | Disable early termination on rope contact; also disables rope-break termination. |
| `--no-mocap-terminate` | `False` | Disable early termination on mocap contact. |
| `--no-obs-mocap-kin` | `False` | Remove mocap kinematics from observations. |
| `--obs-delta-clip` | `1.0` | Clip range for normalized delta-position observations. |
| `--no-action-smoothing` | `False` | Disable action smoothing. |
| `--action-smoothing-alpha` | `0.95` | EMA coefficient for action smoothing. |

#### C) Normalization
| Option | Default | Purpose |
|---|---|---|
| `--norm-reward` | `False` | Enable reward normalization. |
| `--norm-obs` | `False` | Enable observation normalization. |
| `--clip-obs` | `10.0` | Clip range for normalized observations. |

#### D) PPO Core Hyperparameters
| Option | Default | Purpose |
|---|---|---|
| `--total-timesteps` | `1000000` | Total training timesteps. |
| `--n-steps` | `2048` | Rollout length. |
| `--batch-size` | `64` | Mini-batch size. |
| `--n-epochs` | `10` | Optimization epochs per rollout. |
| `--gamma` | `0.99` | Discount factor. |
| `--gae-lambda` | `0.95` | GAE parameter. |
| `--learning-rate` | `3e-4` | Learning rate. |
| `--ent-coef` | `0.0` | Entropy coefficient. |
| `--ent-coef-final` | `None` | Final entropy coefficient for linear scheduling. |
| `--clip-range` | `0.2` | PPO clipping range. |
| `--vf-coef` | `0.5` | Value loss weight. |
| `--max-grad-norm` | `0.5` | Gradient clipping threshold. |
| `--target-kl` | `None` | KL early-stop threshold. |

#### E) Policy Variance Control
| Option | Default | Purpose |
|---|---|---|
| `--log-std-init` | `None` | Initial policy `log_std`. |
| `--log-std-min` | `None` | Lower bound for `log_std`. |
| `--log-std-max` | `None` | Upper bound for `log_std`. |
| `--freeze-log-std-after` | `0` | Freeze `log_std` after the specified timestep. |

#### F) Periodic Evaluation And Early Stopping
| Option | Default | Purpose |
|---|---|---|
| `--eval-freq` | `0` | Evaluation frequency in timesteps. |
| `--eval-episodes-det` | `0` | Number of deterministic episodes per evaluation. |
| `--eval-episodes-sto` | `0` | Number of stochastic episodes per evaluation. |
| `--eval-n-envs` | `1` | Number of parallel environments used for evaluation. |
| `--target-det-success` | `None` | Early-stop threshold for deterministic success rate. |
| `--target-det-consecutive` | `1` | Number of consecutive hits required for early stopping. |
| `--eval-seed` | `12345` | Base seed for evaluation. |

#### G) Periodic Checkpointing
| Option | Default | Purpose |
|---|---|---|
| `--checkpoint-freq` | `0` | Checkpoint frequency in timesteps; `0` disables it. |
| `--checkpoint-dir` | `None` | Checkpoint output directory; default is `<outdir>/checkpoints`. |
| `--checkpoint-prefix` | `ppo_ckpt` | Checkpoint filename prefix. |
| `--checkpoint-keep-last` | `0` | Keep only the newest N checkpoints; `0` disables cleanup. |

#### H) Network Architecture And Runtime
| Option | Default | Purpose |
|---|---|---|
| `--policy` | `MlpPolicy` | SB3 policy type. |
| `--net-arch` | `256,256` | Default shared architecture used as fallback. |
| `--pi-arch` | `None` | Policy-branch architecture; takes precedence over `net-arch`. |
| `--vf-arch` | `None` | Value-branch architecture; takes precedence over `net-arch`. |
| `--activation` | `relu` | Activation function. |
| `--device` | `auto` | Training device. |
| `--verbose` | `1` | SB3 logging verbosity. |
| `--log-interval` | `1` | Learning log interval. |
| `--progress-bar` | `False` | Enable the custom progress-bar callback. |
| `--bar-color` | `magenta` | Progress-bar color: `magenta`, `green`, `cyan`, or `none`. |

Later sections document additional v3, v5, curriculum, and gate options.

### 6.2 Evaluation Script CLI (41 Items)

#### A) Paths And I/O
| Option | Default | Purpose |
|---|---|---|
| `--xml` | required | Environment XML. |
| `--model` | required | Model `.zip`. |
| `--vecnorm` | `None` | Observation normalization statistics file. |
| `--json-out` | `None` | Append evaluation results to this JSON path. |
| `--headless` | `False` | Run without a viewer window. |

#### B) Episode, Rendering, And Sampling Control
| Option | Default | Purpose |
|---|---|---|
| `--episodes` | `5` | Target number of episodes to collect. |
| `--render-episodes` | `None` | Number of episodes to render live; default equals `episodes`. |
| `--no-render-episodes` | `None` | Disable the viewer starting from this episode and continue headless. |
| `--deterministic` | `False` | Use deterministic actions. |
| `--only-success` | `False` | Count only successful trajectories. |
| `--max-trials` | `200` | Maximum attempts in `only-success` mode. |
| `--reset-seed` | `None` | Base reset seed, incremented by trial index. |
| `--realtime` | `False` | Sleep according to simulation timestep for near-real-time playback. |

#### C) Environment Dynamics And Observation Alignment
| Option | Default | Purpose |
|---|---|---|
| `--frame-skip` | `8` | Physics substeps per decision step. |
| `--action-scale` | `0.001` | Action scale. |
| `--max-steps` | `800` | Maximum episode length. |
| `--max-substep-delta` | `None` | Maximum substep displacement; `<=0` is treated as disabled. |
| `--no-action-smoothing` | `False` | Disable action smoothing. |
| `--action-smoothing-alpha` | `0.95` | Action smoothing coefficient. |
| `--obs-delta-clip` | `1.0` | Observation delta clip, which should match training. |

#### D) Reward And Success Criteria
| Option | Default | Purpose |
|---|---|---|
| `--mocap-collision-penalty` | `5.0` | Mocap collision penalty. |
| `--rope-site-collision-penalty` | `2.0` | Rope-site collision penalty. |
| `--proximity-penalty-weight` | `1.0` | Proximity penalty weight. |
| `--proximity-threshold` | `0.1` | Proximity threshold. |
| `--post-obstacle-penalty-scale` | `1.0` | Penalty scale after passing the obstacle region. |
| `--post-obstacle-margin` | `0.02` | Margin used to determine whether the obstacle has been passed. |
| `--success-thresh` | `0.05` | Success threshold; should match training. |

#### E) Randomization Switches
| Option | Default | Purpose |
|---|---|---|
| `--no-rand` | `False` | Disable all randomization. |
| `--no-rand-goals` | `False` | Disable goal randomization. |
| `--no-rand-obstacles` | `False` | Disable obstacle randomization. |
| `--no-rand-mocap` | `False` | Disable mocap-initialization randomization. |
| `--rand-radius` | `None` | Optional fixed evaluation randomization radius `r`; enabled groups apply `min(r, r_max)` in a curriculum-consistent way. |

#### F) Termination Switches
| Option | Default | Purpose |
|---|---|---|
| `--no-terminate-on-boundary` | `False` | Disable boundary termination. |
| `--no-terminate-on-mocap-contact` | `False` | Disable mocap-contact termination. |
| `--no-terminate-on-rope-contact` | `False` | Disable rope-contact termination; also disables rope-break termination by default. |
| `--no-terminate-on-rope-len` | `False` | Backward-compatible switch; the current implementation treats the hard rope-length threshold as a penalty, not a standalone termination trigger. |
| `--no-strict-termination` | `False` | Disable all strict termination conditions in one switch. |

#### G) Reward Bar Visualization
| Option | Default | Purpose |
|---|---|---|
| `--show-reward-bars` | `False` | Display live reward bars in the viewer. |
| `--reward-bars-granularity` | `major` | Reward bar granularity: `major` or `fine`. |
| `--reward-bars-y-max` | `None` | Fixed y-axis bound; omitted means adaptive scaling. |
| `--reward-bars-anchor` | `bottom_center` | Reward bar anchor position, with runtime hotkey switching. |

## 7. Training-Evaluation Alignment Matrix
| Parameter group | Category | Reason |
|---|---|---|
| `--xml` | Must match | The model is tied to environment structure; different XML changes observations and dynamics. |
| `--frame-skip` | Must match | Affects single-step integration and trajectory behavior. |
| `--action-scale` | Must match | Determines physical displacement magnitude. |
| `--max-substep-delta` | Must match, or the difference must be recorded | Directly changes the per-substep movement limit. |
| `--obs-delta-clip` | Must match | Changes the input distribution seen by the policy. |
| `--no-action-smoothing` / `--action-smoothing-alpha` | Must match | Acts on the action channel and changes the control spectrum. |
| `--success-thresh` | Must match | Directly changes success classification. |
| `--mocap-collision-penalty` / `--proximity-*` / `--post-obstacle-*` / `--rope-site-collision-penalty` | Recommended to match | Affects reward values and interpretation of failure statistics during evaluation. |
| Randomization switches `--randomize-*` vs `--no-rand*` | Set according to evaluation intent | Reproducible tests usually disable randomization; generalization tests usually enable it. |
| `--rand-radius` | Recommended by evaluation intent | Use it to probe fixed-radius capability; omit it for the full-range evaluation baseline. |
| Termination switches `--no-terminate-*` / `--no-strict-termination` | Set according to evaluation intent | Useful for replaying failure trajectories; not always expected to match training. `--no-terminate-on-rope-contact` also disables rope-break termination. |
| `--episodes` / `--render-episodes` / `--headless` / `--json-out` | Independent | Only affects the evaluation process and output. |
| PPO-only training hyperparameters | Independent | They do not apply during evaluation. |

## 8. Appendix

### 8.1 Minimal Command Templates

#### 8.1.1 Minimal Training Example
```powershell
python .\train_ppo_rope.py `
  --xml ".\simulation_env\world(box_cable).xml" `
  --outdir ".\runs\exp_minimal" `
  --total-timesteps 1000000 `
  --n-envs 8 `
  --frame-skip 8 `
  --action-scale 0.001 `
  --max-steps 3000 `
  --obs-delta-clip 1.0 `
  --success-thresh 0.05 `
  --norm-obs
```

#### 8.1.2 Minimal Evaluation Example
```powershell
python .\eval_render_ppo_rope.py `
  --xml ".\simulation_env\world(box_cable).xml" `
  --model ".\runs\exp_minimal\ppo_rope.zip" `
  --vecnorm ".\runs\exp_minimal\vecnorm.pkl" `
  --episodes 20 `
  --headless `
  --frame-skip 8 `
  --action-scale 0.001 `
  --obs-delta-clip 1.0 `
  --success-thresh 0.05
```

#### 8.1.2b Fixed-Radius Evaluation Example
```powershell
python .\eval_render_ppo_rope.py `
  --xml ".\simulation_env\world(box_cable).xml" `
  --model ".\runs\exp_minimal\ppo_rope.zip" `
  --vecnorm ".\runs\exp_minimal\vecnorm.pkl" `
  --episodes 20 `
  --headless `
  --rand-radius 0.2
```

#### 8.1.3 Fixed Environment + `log_std<=0` + Periodic Checkpointing, Without Training-Time Evaluation
```powershell
python .\train_ppo_rope.py `
  --xml ".\simulation_env\world(box_cable).xml" `
  --outdir ".\runs\exp_fixed_norand_logstd_le0_ckpt" `
  --total-timesteps 3000000 `
  --n-envs 24 `
  --n-steps 2048 `
  --batch-size 512 `
  --n-epochs 8 `
  --learning-rate 5e-5 `
  --ent-coef 0.01 `
  --ent-coef-final 0.002 `
  --clip-range 0.12 `
  --gae-lambda 0.95 `
  --gamma 0.99 `
  --max-grad-norm 0.5 `
  --vf-coef 0.5 `
  --pi-arch "512,512,256" `
  --vf-arch "256,256" `
  --frame-skip 8 `
  --action-scale 0.0025 `
  --max-steps 3000 `
  --max-substep-delta 0.00015 `
  --obs-delta-clip 1.0 `
  --norm-obs `
  --clip-obs 10.0 `
  --seed 42 `
  --no-mocap-terminate `
  --no-rope-terminate `
  --mocap-collision-penalty 20.0 `
  --proximity-penalty-weight 8.0 `
  --proximity-threshold 0.10 `
  --target-kl 0.01 `
  --log-std-init -1.0 `
  --log-std-min -4.0 `
  --log-std-max 0.0 `
  --checkpoint-freq 200000 `
  --checkpoint-prefix "stage1_ckpt" `
  --checkpoint-keep-last 0 `
  --eval-freq 0 `
  --device cuda `
  --log-interval 1 `
  --progress-bar
```

### 8.2 Source Files And Maintenance Index
- Environment main class and core logic:
  - `rope_mocap_env.py:122` (`RopeMocapAvoidEnv`)
  - `rope_mocap_env.py:125` (`__init__`)
  - `rope_mocap_env.py:746` (goal assignment by initial Y ordering)
  - `rope_mocap_env.py:986` (observation construction)
  - `rope_mocap_env.py:1077` (`reset`)
  - `rope_mocap_env.py:1296` (`step` and reward)
- Training script:
  - `train_ppo_rope.py:306` (`DeterministicEvalCallback`)
  - `train_ppo_rope.py:811` (`make_env_fn`)
  - `train_ppo_rope.py:882` (argument parsing)
  - `train_ppo_rope.py:995` (PPO construction)
  - `train_ppo_rope.py:1066` (`main`)
- Evaluation script:
  - `eval_render_ppo_rope.py:139` (JSON append writing)
  - `eval_render_ppo_rope.py:162` (argument parsing and main flow)
  - `eval_render_ppo_rope.py:393` (main loop)
- Key XML definitions:
  - `simulation_env/world(box_cable).xml:56` (`goal0`)
  - `simulation_env/world(box_cable).xml:57` (`goal1`)
  - `simulation_env/world(box_cable).xml:61` (`box_geom_0`)
  - `simulation_env/world(box_cable).xml:65` (`box_geom_1`)
  - `simulation_env/world(box_cable).xml:69` (`box_geom_2`)
  - `simulation_env/world(box_cable).xml:73` (`box_start`)
  - `simulation_env/world(box_cable).xml:76` (`box_end`)

## 9. Document Acceptance Checklist
- Covered: algorithm and task objective, environment model, reward equations, training-script design, evaluation-script design, training CLI, and evaluation CLI.
- Covered: field-name consistency between environment and evaluation (`mocap_hit_obstacle`).
- Covered: training-evaluation alignment matrix and minimal command templates.

## 10. Test And Acceptance Scenarios
1. Completeness check:
   - Acceptance target: cover seven themes: algorithm objective, environment model, reward equations, training logic and parameters, evaluation logic and parameters, training CLI, and evaluation CLI.
   - Document status: passed.
2. CLI consistency check:
   - Acceptance target: AST-based counting verifies the training and evaluation argument sets, and the document does not omit active parameters in the documented groups and delta sections.
   - Document status: passed for the documented snapshot.
3. Numerical consistency check:
   - Acceptance target: initial positions and sizes of `mocap`, `goal`, `obstacle`, and `rope site` match XML plus `mj_forward`.
   - Document status: passed; tables follow the measured code/XML values.
4. Reward consistency check:
   - Acceptance target: every term in the main formula maps to a branch in `step()`, and termination conditions match additional penalties.
   - Document status: passed; Section 3 maps each implemented branch.
5. Reusability check:
   - Acceptance target: the minimal training/evaluation commands can be used directly with the current repository layout.
   - Document status: passed; command templates use current relative paths.

## 11. v3 Sync: Stagnation Penalty And True Asynchronous Evaluation

### 11.1 Reward Addition: Stagnation Penalty For Collision-Zone Stalling
- Goal: penalize persistent stalling in the collision zone, not every collision.
- Trigger conditions, all required:
  - `rope_site_hit == True`
  - `abs(progress) < stagnation_progress_eps`
  - `mocap_avg_disp < stagnation_mocap_disp_eps`
  - `not is_success`
- Counter definition:
  - `stagnation_counter` is the number of consecutive steps within the current episode that satisfy the conditions above.
  - It increments by `+1` when conditions hold; otherwise it resets to zero. It also resets on `reset` or episode end.
- Penalty function with default medium strength:
  - `stagnation_warmup_steps = 60`
  - `stagnation_penalty_slope = 0.01`
  - `stagnation_penalty_max = 0.5`
  - `extra_stagnation = -min(stagnation_penalty_max, (counter - warmup + 1) * slope)`, and it is zero before warmup.
- Decomposition consistency:
  - Include `extra_stagnation` in `extra_total`.
  - Add `extra_stagnation` to `reward_terms`.
  - Preserve consistency between summed terms and `total`, within floating-point tolerance.

### 11.2 Training Architecture Addition: True Asynchronous Evaluation
- Main process:
  - At `eval-freq`, it saves an evaluation snapshot and enqueues it; it does not run rollout evaluation inside the training thread.
- Background evaluation process:
  - Consumes snapshots, independently runs deterministic and stochastic evaluation, then returns results.
- Main process polling:
  - Updates the logger.
  - Updates `eval_history.json`.
  - Updates `best_det_model.zip`, `best_det_vecnorm.pkl`, and `best_det_summary.json`.
- Semantics:
  - The training main loop is not blocked by evaluation.
  - Asynchronous mode does not trigger early stopping; even if a target is configured, hits are recorded only as information.

### 11.3 Public API / CLI Changes In v3
1. New `RopeMocapAvoidEnv.__init__` parameters:
- `stagnation_penalty_enable: bool=False`
- `stagnation_progress_eps: float=5e-4`
- `stagnation_mocap_disp_eps: float=2e-5`
- `stagnation_warmup_steps: int=60`
- `stagnation_penalty_slope: float=0.01`
- `stagnation_penalty_max: float=0.5`

2. New `train_ppo_rope.py` CLI options:
- `--stagnation-penalty-enable`
- `--stagnation-progress-eps`
- `--stagnation-mocap-disp-eps`
- `--stagnation-warmup-steps`
- `--stagnation-penalty-slope`
- `--stagnation-penalty-max`
- `--eval-async`
- `--eval-async-device`
- `--eval-async-max-pending`

3. New reward-observability key:
- `extra_stagnation`

### 11.4 v3 Test And Acceptance Additions
1. Stagnation penalty behavior:
- Construct two trajectory types: collision plus stalling, and collision with progress. Only the first should trigger the stagnation penalty.
- Verify counter reset logic when conditions fail, on episode reset, and on episode done.
- Verify that the penalty increases with the counter and caps at the configured maximum.

2. Reward decomposition consistency:
- Check `sum(terms_except_total) ~= total`.

3. Asynchronous evaluation does not block training:
- When `eval-freq > 0`, training timesteps continue increasing.
- Evaluation results are asynchronously written back to `eval_history` and the logger.

4. Best-model update and regression behavior:
- When deterministic metrics improve, update the `best_det_*` artifacts.
- With `--stagnation-penalty-enable` and `--eval-async` disabled, behavior remains consistent with the previous synchronous path.

- CLI count update: the training-script argument count increased from 71 to 80 (+9); the evaluator count increased from 40 to 41 (+1).
- Current note: evaluator CLI count is **41** after adding `--rand-radius` (see Section 6.2).

## 12. v5 Sync: Worst-Endpoint Priority And Near-Success Anti-Exploitation

### 12.1 Environment Parameter Interface
The following `RopeMocapAvoidEnv.__init__` parameters were added while preserving v4 defaults:

- `progress_metric: str = "sum"` (`sum|worst`)
- `distance_metric: str = "sum"` (`sum|worst|hybrid`)
- `distance_worst_alpha: float = 0.8` (only active for `hybrid`)
- `near_success_closeness_mode: str = "avg"` (`avg|min`)
- `near_success_require_both: bool = False`
- `near_success_once: bool = False`
- `imbalance_penalty_weight: float = 0.0`

Validity constraints:
- `progress_metric in {sum, worst}`
- `distance_metric in {sum, worst, hybrid}`
- `distance_worst_alpha in [0, 1]`
- `near_success_closeness_mode in {avg, min}`
- `imbalance_penalty_weight >= 0`

### 12.2 v5 Reward Definition
Definitions:
\[
d_0=\|p_0-g_0\|_2,\quad d_1=\|p_1-g_1\|_2
\]

Progress metric:
\[
D_{\text{prog}}=
\begin{cases}
d_0+d_1, & \texttt{progress\_metric=sum}\\
\max(d_0,d_1), & \texttt{progress\_metric=worst}
\end{cases}
\]
\[
\Delta D = D_{\text{prog,prev}} - D_{\text{prog}}
\]

Distance penalty metric:
\[
D_{\text{dist}}=
\begin{cases}
d_0+d_1, & \texttt{distance\_metric=sum}\\
\max(d_0,d_1), & \texttt{distance\_metric=worst}\\
\alpha\max(d_0,d_1)+(1-\alpha)(d_0+d_1), & \texttt{distance\_metric=hybrid}
\end{cases}
\]

Corresponding main terms:
\[
r_{\text{progress}}=w_p\Delta D,\quad
r_{\text{distance}}=-w_dD_{\text{dist}}
\]

New endpoint imbalance penalty:
\[
P_{\text{imb}}=w_{\text{imb}}\cdot |d_0-d_1|,\quad
r_{\text{extra\_imbalance}}=-P_{\text{imb}}
\]

This term is included in `extra_total` and contributes to final `total`.

### 12.3 New Near-Success Rules
Base closeness:
\[
c_0=\text{clip}(1-d_0/t_{near}, 0, 1),\quad
c_1=\text{clip}(1-d_1/t_{near}, 0, 1)
\]

Aggregation:
\[
\text{closeness}=
\begin{cases}
0.5(c_0+c_1), & \texttt{near\_success\_closeness\_mode=avg}\\
\min(c_0,c_1), & \texttt{near\_success\_closeness\_mode=min}
\end{cases}
\]

Gating and payment:
- When `near_success_require_both=True`, the bonus is paid only if `d0<near_success_thresh && d1<near_success_thresh`.
- When `near_success_once=True`, the bonus is paid only the first time the episode validly enters the near-success region. The state flag `_near_success_awarded` is cleared in `reset()`.

### 12.4 Implementation Mapping
- Distance/progress metric functions:
  - `_distance_metric_value(d0, d1, metric=None)`
  - `_progress_metric_value(d0, d1)`
- Episode state:
  - `_near_success_awarded`
- New `reward_terms` key:
  - `extra_imbalance`
- New debug field in `info`:
  - `distance_metric_value`

The evaluation script's `fine` reward-bar granularity has been updated to include `extra_imbalance`.

### 12.5 Training And Evaluation CLI Additions In v5
New `train_ppo_rope.py` options:
- `--progress-metric {sum,worst}`
- `--distance-metric {sum,worst,hybrid}`
- `--distance-worst-alpha`
- `--near-success-closeness-mode {avg,min}`
- `--near-success-require-both`
- `--near-success-once`
- `--imbalance-penalty-weight`

`eval_render_ppo_rope.py` adds options with the same names and identical semantics.

Training-side propagation covers:
- Training environment factory `make_env_fn`.
- Smoke test `_smoke_test_env`.
- Synchronous evaluation callback `DeterministicEvalCallback`.
- Asynchronous evaluation worker configuration and snapshot evaluation logic in `AsyncDeterministicEvalCallback`.

### 12.6 Compatibility Conclusion
- Without v5 options, the system preserves v4 behavior: `D=d0+d1`, `near_success=avg`, stepwise near-success payment, and no imbalance penalty.
- v5 "worst-endpoint priority + near-success anti-exploitation" semantics are enabled only when explicitly requested through CLI options.

## 13. Curriculum Learning: Success-Rate-Driven Randomization Radius

### 13.1 Design Goals
- Start from deterministic or low-randomization difficulty, then dynamically adjust randomization ranges according to training success rate.
- Curriculum progress is driven by training-episode success rate, not evaluation success rate.

### 13.2 New Environment Interfaces (`rope_mocap_env.py`)
- `set_obstacle_random_radius(r)` / `get_obstacle_random_radius_info()`
- `set_goals_random_radius(r)` / `get_goals_random_radius_info()`
- `set_mocaps_random_radius(r)` / `get_mocaps_random_radius_info()`

Return convention:
- `get_*_random_radius_info()` returns `(current_r_list, max_r_list)`.
- `set_*_random_radius(r)` applies the global radius `r` after clipping it by each object's `r_max`.

Backward-compatible default:
- When curriculum is disabled, if a corresponding `randomize_*` switch is enabled, the current radius defaults to `r_max`, preserving full-range randomization semantics.

### 13.3 Sampling Constraints And Hard-Constraint Semantics
- `obstacles` still enforce:
  - Distance between obstacles `>= obstacle_min_pair_dist`.
  - Endpoints do not start inside obstacles.
  - The endpoint segment does not pass through an obstacle.
- `goals` still enforce:
  - Target-pair distance satisfies `goal_pair_dist_range`.
- `mocap init` still enforces:
  - Endpoint distance satisfies `mocap_pair_dist_range`, clipped by the feasible rope-length upper bound.

Implementation adjustment:
- `_sample_pair_in_rect_with_dist` no longer returns an unconstrained fallback pair on failure; it returns `None`.
- The caller handles this through resampling or safe fallback, preventing constraints from being silently broken.

### 13.4 New Training Script Options (`train_ppo_rope.py`)
- `--curriculum-enable`
- `--curriculum-update-every` (default `200`)
- `--curriculum-r-init` (default `0.0`)
- `--curriculum-r-step` (default `0.02`)
- `--curriculum-sr-high` (default `0.85`)
- `--curriculum-sr-low` (default `0.15`)
- `--curriculum-smooth-width` (default `0.03`, must be `> 0`)
- `--eval-randomization-mode {full_range,deterministic,follow_curriculum}` (default `full_range`)

### 13.5 Curriculum Callback Logic
- Callback: `SuccessRateCurriculumCallback`.
- Every `update_every_episodes` episodes, compute the window success rate `sr` and update with a soft step:
  - `sigma(z, s) = 1 / (1 + exp(-z / s))`
  - `delta(sr) = -r_step + r_step*sigma(sr - sr_low, s) + r_step*sigma(sr - sr_high, s)`
  - `s = curriculum_smooth_width`
- `delta` is applied directly to the absolute radius `r`, then clipped by each group's `r_max`.
- Obstacle, goal, and mocap radii increase or decrease together, each clipped by its own `r_max`.
- Additional diagnostics recorded by the callback:
  - `rollout/curriculum_delta_smooth`
  - `rollout/curriculum_sigma_low`
  - `rollout/curriculum_sigma_high`

### 13.6 Evaluation Distribution Modes
- `full_range`: preserve original full-range randomization semantics.
- `deterministic`: disable goal, obstacle, and mocap randomization during evaluation.
- `follow_curriculum`: evaluate using a snapshot of the current curriculum radius.
  - Synchronous evaluation: read the curriculum callback radius directly.
  - Asynchronous evaluation: write the radius snapshot into the eval job and apply it in the worker.

Note:
- `follow_curriculum` affects only the evaluation distribution; it does not participate in curriculum update decisions.

### 13.7 Offline Evaluation Consistency (`eval_render_ppo_rope.py`)
- New option: `--train-config <run/train_config.json>`, used to automatically align key training parameters and avoid inconsistent re-evaluation.
- Automatically aligned items include:
  - `frame_skip`, `action_scale`, `max_steps`, `max_substep_delta`
  - `obs_delta_clip`, `action_smoothing_alpha`
  - `progress_metric`, `distance_metric`, `distance_worst_alpha`
  - `near_success_*`, `imbalance_penalty_weight`
  - `align_rope_on_reset`, rope/mocap termination switches
- If explicit CLI values conflict with `train_config`, the script prints a warning and keeps the CLI values.
- If terminal `info` lacks `d0/d1` or has `unstable=True`, the failure reason is recorded as `unstable_or_invalid_info` instead of being mixed into `distance_not_reached`.

Default environment ranges, from `rope_mocap_env.py`:
- Goals: `x in [0.9, 1.0]`, `y in [-0.30, 0.65]`, target-pair distance in `[0.1, 0.3]`.
- Obstacles: `x in [0.30, 0.85]`, `y in [-0.30, 0.65]`, minimum obstacle distance `>= 0.34`.
- Mocap initialization: `x in [0.0, 0.2]`, `y in [-0.30, 0.65]`, endpoint distance in `[0.16, 0.35]`, subject to feasible rope-length constraints.

## 14. Gate (Stage1) Implementation Sync (2026-03-19)

### 14.1 Effective Scope In Current Code
- Gate callback class: `RhoGateDecisionCallback` in `train_ppo_rope.py`.
- Gate outputs are decision/record only; there is no automatic stop or stage-switch execution in the trainer.
- The fully implemented rule set is `--gate-stage stage1`; other stages currently return `stage_rule_not_implemented`.

### 14.2 CLI Constraints When `--gate-enable` Is On
- Requires: `--curriculum-enable`.
- Requires: `--eval-freq > 0`.
- Requires: `--eval-episodes-det > 0` and `--eval-episodes-sto > 0`.
- Requires: `--eval-randomization-mode full_range`.
- Requires: `--gate-no-rand-episodes-det > 0` and `--gate-no-rand-episodes-sto > 0`.

### 14.3 Online Signals Used By Gate
- The main online evaluation signal comes from full-range periodic evaluation events (`det` and `sto`).
- Gate internally runs an additional no-rand probe at each eval event; deterministic and stochastic episode counts are controlled by `--gate-no-rand-episodes-*`.
- No-rand probe summaries are written as `no_rand_det` and `no_rand_sto` in eval events, then consumed by gate.

### 14.4 Stage1 Decision Logic
- Phase split by `rho_min`:
  - Phase A: `rho_min < gate_rho_soft_start` (default `0.45`).
  - Phase B: `gate_rho_soft_start <= rho_min < gate_rho_hard_start` (default `0.75`).
  - Phase C: `rho_min >= gate_rho_hard_start`.
- Layer 1, no-rand anti-forgetting hard check:
  - `no_rand_det_sr >= 0.95` and `no_rand_sto_sr >= 0.95`.
- Common constraint, no-rand deterministic distance:
  - `no_rand_det_dsum <= 0.90`.
- Layer 2, full-range check:
  - Phase A: record only (`layer2_pass=true`), with no hard full-range success-rate gate.
  - Phase B: `full_range_det_sr >= gate_soft_nonzero_rate` OR `full_range_sto_sr >= gate_soft_nonzero_rate` (default `0.01`).
  - Phase C: `full_range_det_sr >= 0.05` AND `full_range_sto_sr >= 0.05`.

### 14.5 `rho_min` Growth Calculation
- The window is step-based: `rho_growth_window_steps = eval_freq`.
- Reference step: `step_ref = step_now - eval_freq`.
- `rho_growth = rho_min(step_now) - rho_min(step_ref)`.
- `rho_min(step_ref)` is estimated from historical points by `exact`, `interp`, `floor`, or `ceil`.
- `rho_growth_ok = (rho_growth >= gate_rho_min_growth)` is recorded in gate output.
- In the current Stage1 logic, Phase A does not block on `rho_growth_ok`; it is record-only.

### 14.6 Gate Output Artifacts And Key Fields
- Files:
  - `runs/<outdir>/gate_history.json`
  - `runs/<outdir>/gate_latest.json`
- Key fields in `gate_latest.json`:
  - `step`, `stage`, `rho_obs`, `rho_goals`, `rho_mocap`, `rho_min`, `phase`
  - `full_range_det_sr`, `full_range_sto_sr`
  - `no_rand_det_sr`, `no_rand_sto_sr`, `no_rand_det_dsum`
  - `layer1_available`, `layer1_pass`, `common_available`, `common_ok`, `full_range_available`, `layer2_pass`, `gate_pass`
  - `recommended_action`, `reason`
  - `rho_growth`, `rho_growth_ok`, `rho_growth_reference_step`, `rho_growth_reference_rho`, `rho_growth_reference_method`, `rho_growth_window_steps`

### 14.7 Recommended Manual Interpretation Order
1. If `recommended_action=enter_repair`, run the repair branch first.
2. If `recommended_action=collect_no_rand_eval` or `collect_full_range_eval`, supplement the missing signals before deciding.
3. Use `gate_pass`, `recommended_action`, and `reason` as the primary online gate decision.
4. Keep offline four-way re-evaluation (full-range DET/STO + no-rand DET/STO) for post-run verification and documentation.
