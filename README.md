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
    config.py              every parameter and switch, one frozen dataclass (+ presets
                           CAT3_METHODS, CAT2_METHODS, LEGACY_METHODS)
    dynamics.py            reduced-order model (Eq. 2-4) with drag, exact ZOH discretisation
    planner.py             SCP-NMPC: DPP-parametrised SOCP, solved with Clarabel
    estimation.py          Kalman filters: chaser (position + accelerometer, 100 Hz), target
    prediction.py          target predictors for manoeuvring targets: CA filter, IMM (CV + CA)
    environment.py         gust wind (Dryden / OU), kinematic target, free-flying target
                           (QuadTarget), downwash model, rotor drag
    crazyflie.py           CF2.1 motors, firmware PID attitude/rate loop and mixer, cflib setpoint
    sensing.py             latency line, motion-capture burst dropouts
    safety.py              supervisor: abort-to-standoff, retry, give-up, blind hover
    plant.py               the world: both vehicles, sensors, chaser firmware (what hardware provides)
    ground_station.py      the PC side: estimation, latency prediction, supervisor, NMPC, setpoint
                           (the same class runs in simulation and in flight)
    baselines.py           PID, LQR (+ linear-MPC and RTI presets) for the comparison
    sim.py                 closed-loop MuJoCo episode (Plant + GroundStation + network delays)
    metrics.py             ground-truth episode metrics and outcome classes
    plotting.py, viz.py    publication plots, live-viewer overlays
  flight/                  path to hardware: real-time runner (asynchronous solve, fixed deadline),
                           links: sim_link (software-in-the-loop), cflib_link, ros2_link (Crazyswarm2)
  run_case.py              one episode (headless, --viewer or --video) + plots
  run_experiments.py       seeded Monte-Carlo sweeps
  tests/                   model, subproblem, Category-3 and Category-4 tests (30)
  requirements.txt, pytest.ini
  tools/identify_plant.py  identifies drag, motor lag and attitude response (-> tau_rp)
  tools/compare_sweeps.py  overlays wind sweeps
  tools/plot_outcomes.py   outcome bars (docked / safe abort / timeout / unsafe) of a sweep
  tools/sil_campaign.py    software-in-the-loop campaign of the flight runner
  tools/baseline_aim2026.py  the original paper code (from commit c99cd11), headless
  scene.xml                CF2 chaser + kinematic (mocap) target   (Categories 1-2)
  scene_quad_target.xml    CF2 chaser + free-flying CF2 target     (Category 3, default)
  cf2.xml, target_cf2.xml, target_cf2_quad.xml, assets/

results/
  aim2026_paper/           figures and videos exactly as published at AIM 2026
  journal/category1/       Category-1 results, paper-code baseline, Category-1 code snapshot
  journal/category2/       Category-2 results (code: commit e726080)
  journal/category3/       Category-3 results (code: --preset cat3)
  journal/category4/       Category-4 results (current code)
```

## Running

```bash
cd simulation
pip install -r requirements.txt
python -m pytest                                         # 30 tests, ~25 s (one runs in real time)
python run_case.py --case static                         # one episode, headless, plots in runs/
python run_case.py --case linear --viewer                # watch it (SPACE pauses)
python run_case.py --case linear --video runs/linear.mp4 # record an MP4 (offscreen; needs ffmpeg)
python run_case.py --video runs/slow.mp4 --video-speed 0.5 --camera wide   # slow motion, fixed view
python run_case.py --controller lqr                      # a baseline: pid | lqr | lmpc | rti
python run_experiments.py --sweep cases --trials 10      # Monte-Carlo
python -m flight.runner --link sim                       # flight runner, software-in-the-loop (real time)
```

The default configuration is the full Category-3 stack (sync_paper.md Part III): per-motor
CF2.1 with the firmware PID, free-flying target with attitude, downwash, latency with
compensation, motion-capture dropouts, geofence and safety supervisor; plus the Category-4
yaw handling (yaw-rate setpoints, firmware yaw frame; Part IV).

### Simulating different docking aspects

Every aspect is a `Config` field (`simulation/docking/config.py`). Change it without editing
code with `--set field=value` (both runners) or a preset with `--preset`:

| Aspect | Config field(s) | Example |
|---|---|---|
| Scenario: static / moving target | `--case static\|linear`, `v_target_base` | `run_case.py --case linear` |
| Wind gusts | `wind_sigma`, `wind_mean`, `wind_tau` | `run_case.py --wind-sigma 0.5` |
| Docking cone | `cone_half_angle_deg`, `r_capture`, `standoff` | `run_case.py --cone-deg 20` |
| Success tolerance | `eps_p`, `eps_v`, `hold_time` | `--set eps_p=0.03` |
| Obstacle | `p_obs`, `r_obs` (and the geom in `scene.xml`, `scene_quad_target.xml`) | `--set p_obs="(-1,0.3,1.25)"` |
| Plant: ideal body wrench vs. 4 motors | `plant_actuation` | `--set plant_actuation='"body"'` |
| Inner loop: firmware PID / SO(3) cascade / PD | `attitude_ctrl` (+ `tau_rp`: 0.15 PID, 0.10 cascade) | `--set attitude_ctrl='"cascade"' tau_rp=0.1` |
| Target: free-flying quad / kinematic | `target_model`, `port_on_target_body`, `target_kv_xy`, `target_kp_z` | `--set target_model='"kinematic"'` |
| Downwash (chaser size) | `downwash`, `downwash_chaser_scale` (0.5 = half-weight chaser; 1.0 = equal CF2s) | `--set downwash_chaser_scale=1.0` |
| Latency | `mocap_delay`, `cmd_delay`, `latency_comp` | `--set cmd_delay=0.12` |
| Motion-capture dropouts | `dropout_rate`, `dropout_burst` | `--set dropout_rate=0.2 dropout_burst=40` |
| Safety supervisor, fence | `supervisor`, `geofence`, `sup_*` thresholds | `--set supervisor=False` |
| Target failure (stress) | `target_fail_time`, `target_fail_thrust` | `run_case.py --set target_fail_time=3.0 --viewer` |
| Model mismatch | `plant_mass_scale`, `plant_thrust_scale`, `drag_model`, `tau_rp` | `--set plant_mass_scale=1.2` |
| Yaw: chaser heading, target heading / turn, keyed latch | `chaser_yaw0_deg`, `target_yaw0_deg`, `target_yaw_rate_deg`, `yaw_align`, `eps_yaw_deg` | `--set target_yaw0_deg=45.0 yaw_align=True` |
| Manoeuvring target and its predictor | `target_motion` (drift / circle / weave), `target_predictor` (cv / ca / imm) | `--set target_motion='"circle"' target_predictor='"imm"'` |
| Cooperative downwash feed-forward by the target | `downwash_ff`, `downwash_ff_gain` | `--set downwash_chaser_scale=0.75 downwash_ff=True` |
| Controller: SCP-NMPC or a baseline | `--controller scp\|rti\|lmpc\|lqr\|pid` | `run_case.py --controller pid` |
| Real-time budget per NMPC step | `scp_time_budget` | `--set scp_time_budget=0.05` |
| Category-3 / -2 / -1 code | presets | `run_case.py --preset cat3` |

Strings need inner quotes (`'"cascade"'`), tuples `"(a,b,c)"`. Sweeps (`run_experiments.py
--sweep ...`): `cases cone wind robust cat3_ladder cat3_only downwash latency dropout mismatch
stress yaw_frame baselines compare manoeuvre downwash_ff ff_model_error yaw_align`; `--set` and
`--preset` apply to every level, `--tag` names the output folder.

### Flying it (path to hardware, sync_paper.md §22.4 and §25)

`flight/runner.py` runs the *same* `GroundStation` as the simulation in real time: the solve
runs in a thread, the command leaves at a fixed deadline (70 ms) after each 10 Hz tick (the
fallback input if the solve is late), and missed deadlines count as planner fallbacks for the
supervisor. Swap the link to go from software-in-the-loop to hardware:

```bash
python -m flight.runner --link sim                                  # MuJoCo in real time
python -m flight.runner --link cflib --chaser radio://0/80/2M/E7E7E7E7E7 \
    --target radio://0/80/2M/E7E7E7E7E8 --mocap optitrack --mocap-host <ip> --pitch-sign 1
python -m flight.runner --link ros2                                 # Crazyswarm2
```

The cflib and ROS 2 links are untested on hardware. Before flying, go through sync_paper.md
§17 (hardware checklist): weigh the vehicles, `python tools/identify_plant.py` for `tau_rp`
and drag, the props-off sign check, measured latencies.
