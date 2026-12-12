# project lumyn — ROAR Monza submission

Controller developed by Yuvraj Agarwal and Sidhant Jha.

Autonomous controller for UC Berkeley's Fall 2026 Simulation Racing Series. The controller blends Stanley and Pure Pursuit and tracks a fixed speed profile with corner-specific steering, lateral acceleration, and braking settings.

## Demo

[Download the ROAR simulator demo (MOV, 188 MiB)](https://github.com/Yuvraj-Agarwal-101/project-lumyn-ROAR/releases/download/roar-demo/ROAR_demo.mov)

## Setup and evaluation

Use Berkeley Monza v1.1 with the CARLA 0.9.12 Python client and the official ROAR_PY interface and CARLA implementation. The competition installation guide uses Python 3.8. [ROAR competition instructions](https://roar.berkeley.edu/simulation-racing/) · [Installation guide](https://roar.gitbook.io/roar-competition-documentation/installation)

On a host supported by CARLA 0.9.12, install the official environment once.

```bash
conda create -n roar_competition python=3.8
conda activate roar_competition
git clone https://github.com/augcog/ROAR_PY.git
python -m pip install -r ROAR_PY/requirements.txt
python -m pip install -e ROAR_PY/roar_py_core
python -m pip install -e ROAR_PY/roar_py_carla
```

Start the official Monza v1.1 map on port 2000. From the root of this submission repository, run the official three-lap evaluator.

```bash
cd competition_code
python competition_runner.py
```

`submission.py` loads its racing line and two calibration files from this repository. Keep `racing_lines/monza.npz`, `speed_model.json`, and `steering_model.json` in their current locations. The line is indexed against the official Monza v1.1 waypoint sequence. The standard ROAR environment provides every dependency.
