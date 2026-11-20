# MuJoCo tube sorting sim

MuJoCo version of the Gazebo tube sorting scene, for RL. Plain Python, no ROS needed.

## Setup

```bash
python3 -m venv ~/mujoco_venv
source ~/mujoco_venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Run the commands below from `mujoco_sim/` with the venv active.

## View

```bash
python scripts/view.py
```

## Train

```bash
python scripts/train.py --steps 1000000
```

The final model is saved to `runs/sac/final.zip`.

## Evaluate

```bash
python scripts/evaluate.py runs/sac/final.zip
```
