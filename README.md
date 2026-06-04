# Rope Manipulation With PPO And MuJoCo

This project implements a rope manipulation environment using MuJoCo and
Stable-Baselines3 PPO. The agent controls two mocap endpoints attached to a rope
and learns to move the rope endpoints toward target regions while avoiding
obstacles in the scene.

The repository contains the core training script, evaluation script, MuJoCo
environment file, technical documentation, and the 50D/54D baseline and final
models. `CORE_EVAL_COMMANDS.md` provides the main evaluation commands for both
fixed and randomized environments, including deterministic and stochastic
evaluation modes.

## Repository Contents

- `rope_mocap_env.py`: MuJoCo/Gymnasium environment definition.
- `train_ppo_rope.py`: PPO training script.
- `eval_render_ppo_rope.py`: model evaluation and replay visualization script.
- `simulation_env/`: MuJoCo XML environment files.
- `model/`: 50D/54D baseline and final models.
- `TECHNICAL_DOC.md`: technical documentation for the environment, reward
  design, training logic, and evaluation interface.
- `CORE_EVAL_COMMANDS.md`: core evaluation commands for the retained models.
- `requirements.txt`: Python runtime dependencies.

## Environment Setup

The project was tested with Python 3.12. A virtual environment is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quick Evaluation

The complete evaluation commands are listed in:

```text
CORE_EVAL_COMMANDS.md
```

Example command for the 54D final model in deterministic fixed-environment
evaluation:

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

## Evaluation Notes

- The commands in `CORE_EVAL_COMMANDS.md` use fixed-environment evaluation by
  default through `--no-rand`.
- For full randomized evaluation, remove `--no-rand`.
- For controlled randomization around the fixed scene, use `--rand-radius`.
  The valid radius ranges and per-group maximum values are documented in
  `CORE_EVAL_COMMANDS.md`.
- To open the MuJoCo replay window, remove `--headless`.
- During replay, press `Space` or `P` to pause and resume the current episode.
- To show live reward bars in the viewer, add `--show-reward-bars`.
- Number keys `1` to `6` adjust the reward-bar overlay position.

## Documentation

For implementation details, please refer to:

- `TECHNICAL_DOC.md` for the environment, reward design, training procedure, and
  evaluation implementation.
- `CORE_EVAL_COMMANDS.md` for reproducible commands covering the retained
  baseline and final models.

## Final-Model-Video

Youtube:https://www.youtube.com/channel/UCQdr_tJWZJMCMw2nmXMATBg
