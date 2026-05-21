# Core Evaluation Commands

## Replay Window And Viewer Options
- The commands below use fixed/no-rand evaluation by default because they include `--no-rand`.
- To evaluate in the full random environment, remove the `--no-rand` line. The evaluator will randomize goals, obstacles, and mocap initial positions.
- Full randomization ranges used by `eval_render_ppo_rope.py` when `--no-rand` is removed:
  - goals: `x in [0.9, 1.0]`, `y in [-0.30, 0.65]`, goal pair distance in `[0.1, 0.3]`.
  - obstacles: `x in [0.30, 0.85]`, `y in [-0.30, 0.65]`, minimum obstacle pair distance `>= 0.34`.
  - mocap init: `x in [0.0, 0.25]`, `y in [-0.30, 0.65]`, mocap endpoint pair distance in `[0.16, 0.35]`, also constrained by feasible rope length.
- To make a random evaluation reproducible, add a fixed reset seed:
```powershell
  --reset-seed 12345 `
```
- To evaluate a fixed randomization radius instead of the full random range, remove `--no-rand` and add:
```powershell
  --rand-radius 0.2 `
```
- `--rand-radius` accepts values `>= 0`. The requested value is clipped per object by its full-range maximum radius:
  - goals: `[0.6519, 0.8515]`; the whole goals group is saturated when `r >= 0.8515`.
  - obstacles: `[0.7433, 0.9618, 0.7632]`; the whole obstacles group is saturated when `r >= 0.9618`.
  - mocap init: `[0.6042, 0.8732]`; the whole mocap group is saturated when `r >= 0.8732`.
  - all groups are saturated when `r >= 0.9618`.
- The commands below also run in headless mode by default because they include `--headless`.
- To open the MuJoCo replay window, remove the `--headless` line. Optionally add:
```powershell
  --render-episodes 1 `
  --realtime `
```
- In the replay window, press `Space` or `P` to pause/resume the current episode.
- To hide force/contact/constraint helper lines in the replay window, add:
```powershell
  --viewer-disable-vis "constraint,joint,contactforce,pertforce" `
```
- To hide only contact force lines, add:
```powershell
  --viewer-disable-vis "contactforce" `
```
- To keep the MuJoCo viewer's manual visualization toggles instead of forcing all flags on every frame, add:
```powershell
  --viewer-keep-user-flags `
```
- To show live reward bars in the replay window, remove `--headless` and add:
```powershell
  --show-reward-bars `
  --reward-bars-granularity fine `
```
- Optional reward-bar controls:
```powershell
  --reward-bars-y-max 10 `
  --reward-bars-anchor bottom_center `
```
- When reward bars are shown, press number keys `1` to `6` to move the bar overlay position; `[` and `]` cycle through the same positions.

## 50D Baseline DET
Default command: fixed/no-rand. For random evaluation, remove `--no-rand`; the full randomization ranges are listed above.

```powershell
.\.venv\Scripts\python.exe .\eval_render_ppo_rope.py `
  --xml ".\simulation_env\world(box_cable).xml" `
  --model ".\model\50d_baseline\best_det_model.zip" `
  --vecnorm ".\model\50d_baseline\best_det_vecnorm.pkl" `
  --train-config ".\model\50d_baseline\train_config.json" `
  --episodes 50 `
  --headless `
  --deterministic `
  --no-rand `
  --json-out ".\model\50d_baseline\core_eval_50d_baseline_det.json"
```

## 50D Baseline STO
Default command: fixed/no-rand. For random evaluation, remove `--no-rand`; the full randomization ranges are listed above.

```powershell
.\.venv\Scripts\python.exe .\eval_render_ppo_rope.py `
  --xml ".\simulation_env\world(box_cable).xml" `
  --model ".\model\50d_baseline\best_det_model.zip" `
  --vecnorm ".\model\50d_baseline\best_det_vecnorm.pkl" `
  --train-config ".\model\50d_baseline\train_config.json" `
  --episodes 50 `
  --headless `
  --no-rand `
  --json-out ".\model\50d_baseline\core_eval_50d_baseline_sto.json"
```

## 54D Baseline DET
Default command: fixed/no-rand. For random evaluation, remove `--no-rand`; the full randomization ranges are listed above.

```powershell
.\.venv\Scripts\python.exe .\eval_render_ppo_rope.py `
  --xml ".\simulation_env\world(box_cable).xml" `
  --model ".\model\54d_baseline\best_det_model.zip" `
  --vecnorm ".\model\54d_baseline\best_det_vecnorm.pkl" `
  --train-config ".\model\54d_baseline\train_config.json" `
  --episodes 50 `
  --headless `
  --deterministic `
  --no-rand `
  --json-out ".\model\54d_baseline\core_eval_54d_baseline_det.json"
```

## 54D Baseline STO
Default command: fixed/no-rand. For random evaluation, remove `--no-rand`; the full randomization ranges are listed above.

```powershell
.\.venv\Scripts\python.exe .\eval_render_ppo_rope.py `
  --xml ".\simulation_env\world(box_cable).xml" `
  --model ".\model\54d_baseline\best_det_model.zip" `
  --vecnorm ".\model\54d_baseline\best_det_vecnorm.pkl" `
  --train-config ".\model\54d_baseline\train_config.json" `
  --episodes 50 `
  --headless `
  --no-rand `
  --json-out ".\model\54d_baseline\core_eval_54d_baseline_sto.json"
```

## 50D Final DET
Default command: fixed/no-rand. For random evaluation, remove `--no-rand`; the full randomization ranges are listed above.

```powershell
.\.venv\Scripts\python.exe .\eval_render_ppo_rope.py `
  --xml ".\simulation_env\world(box_cable).xml" `
  --model ".\model\50d_final\ppo_rope.zip" `
  --vecnorm ".\model\50d_final\vecnorm.pkl" `
  --train-config ".\model\50d_final\train_config.json" `
  --episodes 100 `
  --headless `
  --deterministic `
  --no-rand `
  --json-out ".\model\50d_final\core_eval_50d_final_det.json"
```

## 50D Final STO
Default command: fixed/no-rand. For random evaluation, remove `--no-rand`; the full randomization ranges are listed above.

```powershell
.\.venv\Scripts\python.exe .\eval_render_ppo_rope.py `
  --xml ".\simulation_env\world(box_cable).xml" `
  --model ".\model\50d_final\ppo_rope.zip" `
  --vecnorm ".\model\50d_final\vecnorm.pkl" `
  --train-config ".\model\50d_final\train_config.json" `
  --episodes 100 `
  --headless `
  --no-rand `
  --json-out ".\model\50d_final\core_eval_50d_final_sto.json"
```

## 54D Final DET
Default command: fixed/no-rand. For random evaluation, remove `--no-rand`; the full randomization ranges are listed above.

```powershell
.\.venv\Scripts\python.exe .\eval_render_ppo_rope.py `
  --xml ".\simulation_env\world(box_cable).xml" `
  --model ".\model\54d_final\ppo_rope.zip" `
  --vecnorm ".\model\54d_final\vecnorm.pkl" `
  --train-config ".\model\54d_final\train_config.json" `
  --episodes 100 `
  --headless `
  --deterministic `
  --no-rand `
  --json-out ".\model\54d_final\core_eval_54d_final_det.json"
```

## 54D Final STO
Default command: fixed/no-rand. For random evaluation, remove `--no-rand`; the full randomization ranges are listed above.

```powershell
.\.venv\Scripts\python.exe .\eval_render_ppo_rope.py `
  --xml ".\simulation_env\world(box_cable).xml" `
  --model ".\model\54d_final\ppo_rope.zip" `
  --vecnorm ".\model\54d_final\vecnorm.pkl" `
  --train-config ".\model\54d_final\train_config.json" `
  --episodes 100 `
  --headless `
  --no-rand `
  --json-out ".\model\54d_final\core_eval_54d_final_sto.json"
```
