<img width="3057" height="1197" alt="cover" src="https://github.com/user-attachments/assets/263e3e20-c6c6-4e44-b0a0-11d76a15e9dd" />

# Nonlinear Model Predictive Control via Sequential Convex Programming for Drone-to-Drone Docking

Paper: IEEE/ASME AIM 2026 (DOI: 10.1109/AIM65483.2026.11658034) · arXiv: https://arxiv.org/abs/2608.10542

Simulation video: https://youtu.be/MiMd97Guze4

This `update` branch is the corrected and extended code base for the journal version. Every
difference from the AIM 2026 paper and from the paper-era code (preserved on branch `master`,
commit `c99cd11`) is documented in [sync_paper.md](sync_paper.md).

## Repository layout

```
simulation/
  docking/                 Python package
    config.py              all parameters (Table I) in one frozen dataclass
    dynamics.py            reduced-order model (Eq. 2-4) with drag, exact ZOH discretisation
    planner.py             SCP-NMPC: DPP-parametrised SOCP, solved with Clarabel
    estimation.py          Kalman filters: chaser (position + accelerometer, 100 Hz), target
    environment.py         gust wind (first-order Dryden / OU), target drift, rotor drag
    sim.py                 closed-loop MuJoCo episode: NMPC 10 Hz, estimator 100 Hz,
                           SO(3) attitude/rate loop 500 Hz, noisy sensors, contacts
    metrics.py             ground-truth episode metrics
    plotting.py, viz.py    publication plots, live-viewer overlays
  run_case.py              one episode (headless or --viewer) + plots
  run_experiments.py       seeded Monte-Carlo sweeps (cases, cone angle, wind)
  tests/                   model / subproblem consistency tests
  tools/baseline_aim2026.py  the original paper code (loaded from commit c99cd11), headless
  tools/identify_plant.py    identifies drag, motor lag and attitude response from the model
  scene.xml, cf2.xml, target_cf2.xml, assets/   MuJoCo CF2 (Crazyflie 2) models

results/
  aim2026_paper/           figures and videos exactly as published at AIM 2026
  journal/category1/       results after the Category-1 corrections, the paper-code baseline
                           (baseline_aim2026_code.jsonl) and the Category-1 code snapshot
  journal/category2/       results of the current code: cases, cone, wind sweeps, ablation/
```

## Running

```bash
pip install mujoco cvxpy clarabel numpy matplotlib pytest
cd simulation
python run_case.py --case static              # Case 1, headless, plots in runs/
python run_case.py --case linear --viewer     # Case 2 in the MuJoCo viewer (SPACE pauses)
python run_experiments.py --sweep all --trials 10
python -m pytest tests
```
