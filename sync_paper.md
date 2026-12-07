# sync_paper.md — Paper ↔ code reconciliation (Categories 1–4)

**Scope.** This report covers Category 1 of the review: the places where the AIM 2026 paper
(*Nonlinear Model Predictive Control via Sequential Convex Programming for Drone-to-Drone
Docking*, DOI 10.1109/AIM65483.2026.11658034) and the paper-era code disagree. The paper-era code
is branch `master`, commit `c99cd11`: `mujoco/SCP_static_final_2.py` (Case 1),
`mujoco/SCP_linear_final.py` (Case 2) and `mujoco/plots.py` (Fig. 5 / Table II).

For every item the report records:
* what the paper says;
* what the code did;
* which of the two was right;
* what the code on branch `update` does now;
* what the journal manuscript must say.

**Decision rule** (set by the authors):
1. paper wrong, code right → keep the code and correct the paper in the journal;
2. code wrong, paper right → correct the code;
3. both wrong → implement a better method in the code and describe it in the journal.

The AIM paper is not edited. Every **Journal** line below is an instruction for the journal
manuscript.

**Part I (§0–§5): Category 1**, paper vs code. **Part II (§6–§12): Category 2**, methods that were
not done the right way, whatever the paper says. **Part III (§13–§20): Category 3**, what the
simulation must contain so that the first hardware experiments are safe. **Part IV (§21–§27):
Category 4**, the essential updates (4a) and what makes the work excellent (4b), including the
path to hardware. Part II supersedes Part I wherever the two
differ: the Category 1 numbers in Part I describe the code as it stood after Category 1 (archived
in `results/journal/category1/code/`), and §10 corrects two Category 1 conclusions.

**Evidence.** Every number is measured from seeded episodes; trial *i* uses seed *i*, so runs
are exactly reproducible (§5). All metrics are computed on **ground truth**.
* **Baseline:** the paper-era planners, estimators, physics and termination logic, run headless
  from commit `c99cd11` (`simulation/tools/baseline_aim2026.py`). 30 episodes.
* **New:** this branch (`simulation/run_experiments.py`). 320 episodes in total: 140 for the final
  results, 180 for ablations.

---

## 0. Summary

### Headline comparison (Case 1 and Case 2, nominal wind, 10 seeds each)

| | Baseline (paper code) | New (this branch) |
|---|---|---|
| Case 1 success | 10/10 | 10/10 |
| Case 2 success | **6/10** | **10/10** |
| Time to dock, Case 1 / Case 2 (end of 0.5 s hold) | 7.85 ± 1.01 s / 7.82 ± 1.40 s | 6.49 ± 1.21 s / 6.12 ± 0.29 s |
| Final position accuracy | 0.204 ± 0.007 m from the target **centre**¹ | **2.8 ± 0.7 cm** from the docking **port** |
| Closest chaser–target approach before capture | 0.184 m on average, down to 0.174 m (hulls overlap by up to 2.6 cm) | 0.236 m on average (α = 1.18, no overlap) |
| Thrust command in Case 2 | 15 m/s² in 10/10 runs, beyond the actuator's 12.96 | ≤ 12.96 m/s² (limit taken from the actuator) |
| Wall time per NMPC step (i5-12400, idle) | **1650 ms** | **45.5 ms** (p95 60 ms, max 75 ms, 100% < 100 ms) |
| Clarabel time per SCP iteration | ≈ 13 ms² | 9.2 ms |

¹ The baseline success test is 0.21 m from the target centre. That is 0.20 m of hull contact plus
1 cm, and it puts no bound on how far the chaser sits off the axis.
² Measured on the same subproblem built from scratch every iteration, as the paper-era code does.

### Verdicts at a glance

| # | Topic | Paper | Code (c99cd11) | Action taken |
|---|---|---|---|---|
| 1.1 | Collision constraint (Eq. 18) | right in intent | **wrong** (a no-op) | implemented, exact for sphere hulls |
| 1.2 | Position weights Q, Q_f | **wrong** | right (ablation) | kept the code's weights |
| 1.3 | Input / attitude penalty | **wrong** | partly right | better: penalize deviation from wind trim |
| 1.4 | Docking geometry (offsets, cone apex) | under-specified | **wrong** (magic numbers) | better: explicit port + capture cone |
| 1.5 | N and filter settings in Case 2; "EKF" | right (N, Q) / wrong ("EKF") | **wrong** | N = 25 and Table I in both cases |
| 1.6 | Wind model | **wrong** | **wrong** | better: Dryden gust velocity acting through drag |
| 1.7 | Wind acting on the target | silent | **wrong** (inconsistent) | unified, physical units |
| 1.8 | Thrust limit | **wrong** for this vehicle | **wrong** (silently saturated) | limit derived from the actuator |
| 1.9 | Monte-Carlo / reproducibility | claimed | **missing** (results hard-coded) | seeded harness, CSV output |
| 1.10 | Metrics and solve time | **ill-defined / partial** | **missing** | defined and measured |
| 1.11 | Adaptive trust region, α-replan (Fig. 2) | claimed | **missing** | SCvx ratio test + nonlinear α check |
| 1.12 | Plots and success on estimates | silent | **wrong** | ground truth everywhere |
| 1.13 | Velocity: absolute vs relative | **wrong** | partly right | relative velocity in cost and success |
| 1.14 | Target mocap lookup | – | **bug** | fixed |
| 1.15 | Horizon indexing, constraints on all nodes | right | **wrong** | fixed |
| 1.16 | Target prediction in Case 1 | right | **wrong** | fixed |
| 1.17 | Docking success definition (Eq. 20) | **wrong / incomplete** | **wrong** | port-based, relative, with hold time |

### Two findings the journal must address

1. **The wind-robustness claim does not survive a physical wind model.** The paper reports docking
   up to σ = 0.5 and failure only at σ = 1.0. Under the paper-era wind model, however, "σ = 0.5"
   amounts to a disturbance of about 0.05 m/s² (§1.6), which is negligible. With physical gusts
   acting through drag (low-altitude Dryden, σ in m/s), docking success is:

   | Gust σ (m/s) | 0.1 | 0.3 | 0.5 | 1.0 |
   |---|---|---|---|---|
   | Success | 100% | 70% | 20% | 0% |

   The cause is identified: the disturbance estimator diverges (§4, O1).
2. **The cone-angle trend of Fig. 5 (7.6 s at 10° → 4.9 s at 40°) is not reproduced.** Docking time
   is 5.8–6.1 s at every angle; only the cone violation changes (§3.2).

---

## 1. Item-by-item verdicts

### 1.1 Chaser–target collision constraint (Eq. 18)

* **Paper:** α([p_C, q_C], [p_T, q_T]) ≥ α_min − σ_α, where α is the DCOL scaling between convex
  hulls (Tracy et al.), enforced at all k.
* **Code:** `r_dock = 0`, so the normal `n_tar` is the zero vector and the constraint reduces to
  0 ≥ −σ_α. It is a **no-op**. `r_c`, `r_t` and `alpha_min` were defined but never used.
* **Measured consequence (baseline):** the closest chaser–target-centre distance is 0.174 m
  (Case 2) and 0.189 m (Case 1). With 0.1 m hulls (contact at 0.20 m) the hulls overlapped.
* **Verdict:** paper right in intent, code wrong.
* **Now:** both hulls are spheres (r_C = r_T = 0.1 m), matching the purple/cyan hulls of Fig. 1 and
  the target's 0.1 m sphere geom. For two spheres the DCOL scaling has a closed form,
  α = ‖p_C − p_T‖ / (r_C + r_T). Linearized at the SCP reference p̄_k it becomes
  α ≈ n̂ᵀ(p_k − p_T,k)/(r_C + r_T), with n̂ = (p̄_k − p_T,k)/‖p̄_k − p_T,k‖.
  The constraint is applied at k = 1…N with slack σ_α ≥ 0, penalized by ρ_α = 10⁴ (an exact
  L1 penalty, so effectively hard) (`planner.py`). After every SCP iterate the **nonlinear** α is
  checked (Fig. 2, §1.11).
* **Result:** nominal minimum α = 1.11–1.12; before capture α = 1.18–1.20, so no overlap.
* **Journal:**
  * Give the closed-form sphere α and its linearization.
  * State that the docking port sits on the α = α_min surface (§1.4), so the constraint and
    the capture point are consistent.
  * Add ρ_α σ_α to Eq. 11; the paper introduces σ_α but never penalizes it.

### 1.2 Position weights Q (stage) and Q_f (terminal)

* **Paper:** stage ‖p − p_T‖²_Q with Q = diag(2, 2, 5); terminal Q_f = 1000·I₃. The rationale given
  is "penalizes vertical error more … altitude alignment prior to lateral convergence".
* **Code:** stage 2·I₃ (isotropic); terminal 1000·diag(2, 2, 5).
* **Evidence:** ablation on the new code, isotropic wind σ = 0.1, 10 seeds × 2 cases. The figures
  below are for Case 1; Case 2 is in brackets.

  | Variant | Stage Q | Terminal Q_f | t_capture (s) | Port error (cm) | Peak cone violation (°) | Energy E |
  |---|---|---|---|---|---|---|
  | A: paper | diag(2,2,5) | 1000·I | 5.91 ± 1.26 (6.00 ± 1.24) | 2.8 (2.6) | 9.6 (10.2) | 18.7 |
  | **B: code** | **2·I** | **1000·diag(2,2,5)** | **5.71 ± 0.31 (5.78 ± 0.28)** | **2.7 (2.6)** | **5.8 (6.2)** | **17.4** |
  | C: lateral-heavy | diag(5,5,2) | 1000·I | 7.23 ± 1.68 (6.14 ± 0.70) | 3.7 (3.2) | 21.3 (20.9) | 28.5 |
  | E: both anisotropic | diag(2,2,5) | 1000·diag(2,2,5) | 6.12 ± 1.37 (5.99 ± 1.34) | 2.9 (3.0) | 9.7 (10.0) | 18.8 |

  B is best on every metric and has 4× lower variance in docking time. Comparing E with B shows
  that the **stage** axial weight is what causes the slow tail: it drives the descent before
  lateral alignment.
* **Verdict:** code right, paper wrong.
* **Now:** Q = 2·I₃ and Q_f = 1000·diag(2, 2, 5), both expressed in the **docking frame** (lateral,
  lateral, axial along −n_app). This keeps them correct for any docking axis.
* **Journal:**
  * Q = 2I₃ and Q_f = 1000·diag(2, 2, 5) in the docking frame.
  * Rewrite the rationale: an isotropic stage cost lets lateral alignment happen as soon as the
    cone allows; the axial-heavy terminal weight secures closure along the docking axis.
  * Remove "altitude alignment prior to lateral convergence".

### 1.3 Input and attitude penalties

* **Paper:** ‖u_k‖²_R with R = diag(2, 2, 0.1), and ‖ϕ_k‖² (Eq. 11, 12). This penalizes the full
  thrust a_T ≈ g, so the optimum is biased toward zero thrust.
* **Code:** (a_cmd − g)² for thrust, which is correct about hover. Roll/pitch commands and the
  attitude states are penalized about **zero**.
* **Verdict:** paper wrong; code partly right. Under any disturbance d, holding position
  *requires* a tilt ϕ_trim(d) ≠ 0. Penalizing about zero therefore fights wind compensation and
  leaves a steady-state offset.
* **Now (better):** the trim u_trim(d̂) = [ϕ, θ, a_T] solves a_T·dir(ϕ, θ) = g e₃ − d̂
  (`dynamics.wind_trim`, checked by a unit test). The costs are ‖u_k − u_trim‖²_R and
  ‖ϕ_k − ϕ_trim‖² (stage weight 5, terminal weight 500). With d̂ = 0 this reduces to the
  paper-era code's choice.
* **Journal:** replace ‖u_k‖²_R by ‖u_k − u_trim(d̂)‖²_R, ‖ϕ_k‖² by ‖ϕ_k − ϕ_trim(d̂)‖², and give
  the trim equations.

### 1.4 Docking geometry: aim point, standoff, cone apex

* **Paper:** Eq. 11–12 track p_T,k (the target); Eq. 17 puts the cone apex at the "docking
  interface position p_T". The text mentions "a docking-axis offset" without a value.
* **Code:** the aim point was the target centre + [0, 0, 0.4] m (Phase 0) or + [0, 0, 0.2] m
  (Phase 1), both magic numbers. The cone apex was the **target centre**, 0.2 m behind the aim
  point. At the aim point that cone admits **11.5 cm** of lateral error, while success allowed
  0.21 m to the centre.
* **Verdict:** paper under-specified (an apex exactly at the port is degenerate, since the cone
  has zero radius where docking happens); code arbitrary. Both wrong.
* **Now (better), all derived from parameters** (`config.py`):
  * **Docking port:** p_port = p_T − n_app·d_port, with d_port = α_min(r_C + r_T) = 0.21 m. It is
    the contact point of the two hulls at the safety factor, i.e. consistent with Eq. 18.
  * **Phase 0 aim:** p_port − n_app·standoff (standoff = 0.2 m). **Phase 1 aim:** p_port.
    Phase 1 triggers when the distance lateral to the axis is below 0.15 m.
  * **Cone apex:** placed d_apex = r_capture / tan θ_dock *behind* the port. The cone's radius at
    the port therefore equals the mechanism's lateral **capture tolerance** r_capture = 0.05 m
    for every cone angle. This follows the approach-corridor convention of spacecraft docking.
* **Result:** port error 2.8 ± 0.7 cm (Case 1) and 2.9 ± 0.9 cm (Case 2).
* **Journal:** define p_port, d_port, r_capture, d_apex and the standoff explicitly; replace p_T by
  p_apex in Eq. 17; state the phase-switch rule.

### 1.5 Horizon and filter settings in Case 2; "EKF" naming

* **Paper:** N = 25. Process covariance diag(0.05I₃, 0.2I₃, 0.5I₃). Table I calls the filter "EKF";
  §II-D calls it a KF.
* **Code:** Case 1 used N = 25 and Table I's covariance. **Case 2 used N = 15 and
  diag(0.05, 0.1, 0.005).**
* **Evidence (ablation G: 10 seeds × 2 cases with isotropic wind, plus a Dryden-wind sweep):**
  * Case 2's covariance makes nominal docking 60% slower (9.2 vs 5.7 s) and less accurate
    (3.6 vs 2.7 cm).
  * Under Dryden wind it docks 8/10 at σ = 0.3 (Table I: 7/10). It avoids the estimator runaway
    (final error 0.55 m vs 0.81 m at σ = 1.0) but still fails at σ ≥ 0.5 (0/10, against Table I's
    2/10 at σ = 0.5).
  * Neither value is correct; the estimator design itself is the issue (§4, O1).
* **Verdict:** paper right on N and on the covariance used in nominal conditions; code wrong (the
  two cases were tuned differently, so they are not comparable). "EKF" is a paper error: both
  filters are linear.
* **Now:** a single code path for both cases: N = 25, Table I covariance, linear KFs
  (`estimation.py`, Joseph-form update).
* **Journal:** say "Kalman filter" throughout; state that both cases use identical settings; also
  list the target-filter covariance diag(0.01I₃, 0.1I₃), measurement noise std 0.01 m and the
  filter R values, which are missing from Table I.

### 1.6 Wind model

* **Paper:** "stochastic random-walk process", Table I ẇ ~ N(0, 0.1²I₃), ‖w‖ ≤ 2.5 m/s. Eq. 2 puts
  w in the state, but Eq. 4 never uses it.
* **Code:**
  * Implemented `w += N(0, σ)·Δt_sim` at Δt_sim = 2 ms. A Wiener increment scales with √Δt, not
    Δt, so after 6 s the wind's standard deviation is σ√(Δt·T) ≈ 0.11σ. For σ = 0.1 that is
    0.011 m/s² — **the disturbance was essentially absent at every σ in Table II.**
  * The bound was applied per component, not to ‖w‖.
  * w was applied to the chaser as an acceleration (`qfrc_applied = m·w`), in m/s², while Table I
    states m/s.
* **Verdict:** both wrong. The paper is internally inconsistent (w in the state, absent from the
  dynamics, wrong units); the code's discretization is wrong.
* **Now (better), `environment.py`:**
  * **Wind is an air velocity** (m/s): a first-order Gauss–Markov (Ornstein–Uhlenbeck) process,
    which is the first-order Dryden gust form. It uses exact discretization, starts from its
    stationary distribution, has correlation time τ = 2 s, and keeps ‖w‖ ≤ 2.5 m/s. Gust
    standard deviation is σ_u = σ_v = σ horizontally and σ_w = σ/1.99 vertically
    (MIL-F-8785C low-altitude Dryden at h ≈ 1 m).
  * **It acts through physics:**
    * MuJoCo's fluid model applies quadratic body drag on the *relative* air velocity
      (`model.opt.wind`; cf2.xml already sets air density). This gives 0.11 m/s² at 1 m/s and
      0.71 m/s² at 2.5 m/s.
    * A linear rotor-drag force F = R K Rᵀ (w − v) is added, K = diag(5.57, 5.57, 6.25)·10⁻³ N·s/m
      (Crazyflie identification, Förster 2015). This gives 0.21 m/s² per m/s.
  * **Planner side:** the 12-D model keeps the state d (written w in the paper) as a **lumped
    disturbance acceleration** (m/s²), estimated by the chaser KF and constant over the horizon.
    It now appears explicitly in the velocity rows: v̇ = a_T·dir(ϕ, θ) − g e₃ + d.
* **Sensitivity:** isotropic gusts (σ_w = σ) were also run (`results/journal/category1/wind_isotropic/`).
  Success is 100 / 50 / 10 / 0% for σ = 0.1 / 0.3 / 0.5 / 1.0.
* **Journal:**
  * Describe the wind as a Dryden/OU velocity field with σ in m/s and give the drag model.
  * Rename the planner's w to d (disturbance acceleration, m/s²) and add it to Eq. 4.
  * Replace Table II with §3.3. The old σ values are not comparable.

### 1.7 Wind acting on the target

* **Paper:** "target modelled as a kinematic agent with stochastic disturbance inputs";
  Case 1 is called "stationary".
* **Code:**
  * Case 1: v_T ← 0.995·v_T + w·Δt, i.e. w treated as an acceleration with ad-hoc drag.
  * Case 2: v_T = v_base + 0.5·w, i.e. w treated as a **velocity**.
  * So the same variable had different units in the two scripts, and the "stationary" target
    drifted.
* **Verdict:** code wrong (inconsistent); paper silent.
* **Now:** one model for both cases, v_T = v_base + 0.5·w(t), with w the same air velocity that
  acts on the chaser. v_base = 0 (Case 1) or [0.15, 0.10, 0] m/s (Case 2).
* **Journal:** call Case 1 a "nominally stationary target drifting with the wind"; give the
  drift model and the gain 0.5.

### 1.8 Thrust limit

* **Paper:** thrust in [2, 15] m/s².
* **Code:** the planner allowed 15 m/s², but the MuJoCo actuator saturates at
  0.35 N / 0.027 kg = **12.96 m/s²**, and the command was silently clipped. **Measured:** in Case 2
  the planner commanded 15 m/s² in 10/10 baseline runs, so its predictions assumed thrust the
  vehicle cannot produce.
* **Verdict:** both wrong. The paper's limit exceeds this vehicle model; the code hid the
  mismatch.
* **Now:** u_max is read from the actuator (`sim.thrust_limit`) at 12.96 m/s². No commanded thrust
  exceeds it, and the fraction of time at the limit is logged.
* **Journal:** Table I thrust limits [2, 12.96] m/s², stated as the CF2 actuator limit.

### 1.9 Monte-Carlo trials and reproducibility

* **Paper:** "all reported performance metrics are averaged over multiple Monte-Carlo trials";
  Table II "[10 trials]".
* **Code:**
  * No batch runner and no random seed.
  * `plots.py` **hard-codes** the Fig. 5 and Table II numbers, and plots the σ = 1.0 failure at
    10 s while the table says > 15 s.
  * Each run needed the interactive viewer.
* **Measured:** the baseline gives 7.85 ± 1.01 s for Case 1 at σ = 0.1 (10 seeds); the paper
  reports 5.68 s.
* **Verdict:** code wrong. The paper's claim cannot be traced to code.
* **Now:**
  * `run_experiments.py` runs seeded, parallel, headless sweeps (`cases`, `cone`, `wind`, with
    `--set` for ablations).
  * It writes per-episode `runs.csv`, `summary.md` (mean ± std) and plots computed from the data.
  * `--replot` rebuilds the plots from the CSV without re-simulating.
  * Determinism is verified: a repeated sweep reproduced every number exactly.
* **Journal:** state the number of trials, the seeds, mean ± std and success rates; cite the
  repository.

### 1.10 Metrics and computation time

* **Paper:**
  * E = Σ‖u_k‖²Δt with E ≈ 1.2–2.9 in Table II. That is impossible: with a_T ≈ g each step
    contributes g²Δt ≈ 9.6, giving E ≈ 550 for a 5.7 s run. The formula also mixes rad² with
    (m/s²)².
  * "Peak cone violation" has no definition.
  * "12–18 ms per iteration": correct for the **solver**, but it omits the cost of building the
    problem.
* **Code:** no metric code at all; the problem was **rebuilt and recompiled by CVXPY on every SCP
  iteration**. **Measured:** 1650 ms per NMPC step (idle), more than 16× over the 100 ms
  real-time budget. Clarabel itself took ≈ 13 ms per iteration.
* **Verdict:** both wrong.
* **Now (`metrics.py`, `planner.py`):**
  * **E** = Σ_k ‖a_T,k·dir(ϕ_k, θ_k) − g e₃‖² Δt: the net commanded acceleration beyond hover,
    in m²/s³.
  * **Peak cone violation** = max over Phase 1 of (approach angle at the apex − θ_dock)⁺.
  * Also logged: success, capture time, port error, relative speed, minimum obstacle distance,
    minimum α (overall and pre-capture), and wall/solver time per step and per iteration.
  * The SOCP is built **once**, vectorized over the horizon with CVXPY parameters (DPP). Only the
    3×3 block ∂v̇/∂(ϕ, θ, a_T) and an affine term vary between iterations; every other row is
    exact. A unit test proves the result is identical to the paper's Euler linearization
    (`tests/test_model.py`).
* **Result (same CPU as the paper, i5-12400, idle):** 45.5 ms mean per NMPC step, p95 60.4 ms,
  max 75.1 ms, **100% of steps within the 100 ms budget**; Clarabel 9.2 ms per iteration.
* **Journal:** define E and the peak violation as above; report wall time per NMPC step (mean,
  p95) alongside time per iteration.

### 1.11 Adaptive trust region and the α-replan loop (Eq. 13, Fig. 2)

* **Paper:** "r is an adaptively updated trust-region radius"; Fig. 2 shows a collision-safety
  check of α with replanning when α < 1.
* **Code:**
  * r was reset to 2.0 at every NMPC step, multiplied by 1.1 after every solve and halved only
    on solver failure. It therefore always ended at 2.0·1.1⁴ ≈ 2.93 (visible in the old
    `9_solver_metrics.png`).
  * There was no α check.
* **Verdict:** code wrong (not adaptive in any meaningful sense, and no replan loop); the paper's
  claim was unimplemented.
* **Now (`planner.py`):**
  * An **SCvx-style ratio test**: ρ = (J(ref) − J(new)) / (J(ref) − L(new)), where J is the
    penalized nonlinear cost (true-dynamics defects in place of ν, exact cone and collision
    violations in place of the slacks) and L is the convex model's cost.
  * Reject the step if ρ < 0; shrink r if ρ < 0.25; grow it if ρ > 0.7; r ∈ [0.05, 3]. r carries
    over between NMPC steps.
  * The **nonlinear** α and obstacle clearance of every accepted plan are checked; the SCP loop
    re-linearizes until they hold and δ < 10⁻³, or the 4-iteration budget runs out.
* **Evidence (ablations D and F):** outcomes are statistically identical to the fixed schedule
  (5.71 vs 5.75 s, same errors). The ratio stays above 0.7, so r saturates and never binds. The
  maximum dynamics defect of the applied plan is 10⁻⁵–10⁻². The linearization is accurate at
  Δt = 0.1 s; the ratio test is a safeguard, not a performance lever.
* **Journal:** describe the ratio test and the α check, and report honestly that the trust region
  is inactive in these scenarios. Also state that the 4-iteration budget ends before δ < 10⁻³ is
  reached, so the scheme works as real-time iterations (§4, O6).

### 1.12 Plots and docking success evaluated on estimates

* **Paper:** Fig. 3 (velocity, clearance 0.51 m, cone angle, distance) is presented as the vehicle's
  behaviour.
* **Code:**
  * Every plotted quantity except the target trajectory came from the chaser **KF estimate**.
  * The distance-to-target plot mixed the estimated chaser with the true target.
  * The success test of Eq. 20 used estimates.
* **Verdict:** code wrong.
* **Now:** ground truth and estimates are logged separately. Every performance plot and metric uses
  ground truth; estimates appear only in the estimation-error plot; success is judged on ground
  truth.
* **Journal:** state that all reported quantities are ground truth from the simulator.

### 1.13 Velocity in the cost and the success test: absolute vs relative

* **Paper:** ‖v_k‖² in Eq. 11–12; success requires ‖v_C‖ ≤ ε_v (Eq. 20).
* **Code:**
  * Case 1 used ‖v_k‖².
  * Case 2 used ‖v_k − v_T‖² in the cost (correct) but ‖v_C‖ < 0.15 in the success test.
  * The Case 2 target moves at ‖v_base‖ = 0.18 m/s, so a chaser matching the target can never
    satisfy the test except by wind luck. **Measured:** baseline Case 2 succeeded in only 6/10.
* **Verdict:** paper wrong; code half right.
* **Now:** ‖v_k − v̂_T‖² in the stage and terminal costs (v̂_T from the target KF) and
  ‖v_C − v_T‖ ≤ ε_v for success. Case 2 succeeds in 10/10.
* **Journal:** use relative velocity in Eq. 11, 12 and 20.

### 1.14 Target mocap lookup (Case 1 script only)

* **Code:** `mj_name2id(model, mjOBJ_BODY, "target")` returned −1 (the body is `target_cf2`), and a
  body id is not a mocap index anyway. It worked only because `mocap_pos[-1]` happened to be the
  single mocap body.
* **Now:** `model.body_mocapid[mj_name2id(..., "target_cf2")]`.
* **Journal:** nothing to change.

### 1.15 Horizon indexing; constraints on every node

* **Paper:** states x₀…x_N, terminal cost on x_N, and constraints "enforced for all timesteps k".
* **Code:** stored N states (x₀…x_{N−1}), so the horizon was N − 1 steps (2.4 s). Obstacle, cone
  and collision constraints were applied to x₀…x_{N−2}, which left the **terminal node
  unconstrained**. The hard obstacle constraint was imposed on the *fixed* initial state x₀,
  which can make the subproblem infeasible.
* **Verdict:** paper right, code wrong.
* **Now:** N + 1 states, N inputs, terminal cost on x_N, all path constraints on k = 1…N (x₀ is
  fixed by the measurement).
* **Journal:** state "k = 1…N" for the path constraints.

### 1.16 Target prediction in Case 1

* **Paper (§II-D):** the filtered target position *and velocity* are propagated with the
  constant-velocity model and fed to the SCP in both cases.
* **Code:** the Case 1 script passed only the position estimate; the target was assumed fixed over
  the horizon even though it drifted (§1.7).
* **Verdict:** paper right, code wrong.
* **Now:** one code path; p̂_T,k = p̂_T + kΔt·v̂_T for k = 0…N in both cases.
* **Journal:** nothing to change.

### 1.17 Docking success definition (Eq. 20)

* **Paper:** ‖p_C − p_T‖ ≤ ε_p = 0.21 m and ‖v_C‖ ≤ ε_v = 0.15 m/s.
* **Code:** the same test, plus an undocumented requirement to hold it for 0.5 s; the reported
  docking time was the *end* of the hold.
* **Verdict:** both wrong.
  * 0.21 m from the target centre is just the hull-contact distance; it places no bound on
    lateral misalignment.
  * The hold time is undocumented.
  * ‖v_C‖ is the wrong velocity (§1.13).
* **Now:**
  * ‖p_C − p_port‖ ≤ ε_p = 0.05 m (= r_capture) and ‖v_C − v_T‖ ≤ ε_v = 0.15 m/s, held
    continuously for 0.5 s, evaluated on ground truth.
  * The **capture time** reported is the start of the successful hold window. Add 0.4 s to
    compare with the paper-era "dock time".
* **Journal:** state the new Eq. 20, the hold time and which instant is reported.

---

## 2. Revised Table I (for the journal)

| Parameter | AIM 2026 | Journal (this code) |
|---|---|---|
| Chaser start p_C(0) | [−2.5, 0, 1.5] m | unchanged |
| Target start p_T(0) | [1.0, 0, 1.0] m | unchanged |
| Obstacle centre / radius | [−1, 0, 1.25] m / 0.4 m | unchanged |
| Clearance R_o + r_safe | 0.5 m | unchanged |
| Docking axis n_app | [0, 0, −1] | unchanged |
| Docking cone half-angle | 30° | unchanged |
| Thrust limits | [2, 15] m/s² | **[2, 12.96] m/s²** (CF2 actuator 0.35 N / 0.027 kg) |
| Max tilt / max speed | 25° / 5 m/s | unchanged |
| Hull radii r_C, r_T; α_min | – | **0.1 m, 0.1 m; 1.05** |
| Docking port distance d_port | – | **α_min(r_C + r_T) = 0.21 m** from target centre |
| Capture tolerance r_capture; cone apex | – | **0.05 m; r_capture / tan θ_dock behind the port** |
| Standoff; Phase 1 switch | "docking-axis offset" | **0.2 m beyond the port; lateral distance < 0.15 m** |
| Docking tolerances | ε_p = 0.21 m (to centre), ε_v = 0.15 m/s | **ε_p = 0.05 m (to port), ε_v = 0.15 m/s relative, held 0.5 s** |
| Wind | ẇ ~ N(0, 0.1²I₃), ‖w‖ ≤ 2.5 m/s | **first-order Dryden/OU gust velocity: σ_u = σ_v = 0.1 m/s, σ_w = σ/1.99, τ = 2 s, ‖w‖ ≤ 2.5 m/s; acts via quadratic body drag + linear rotor drag diag(5.57, 5.57, 6.25)·10⁻³ N·s/m** |
| Target drift | – | **v_T = v_base + 0.5·w** |
| Chaser filter process covariance | "EKF" diag(0.05I₃, 0.2I₃, 0.5I₃) | **KF**, unchanged values; R = 0.05·I₃ |
| Target filter | – | **KF**, Q = diag(0.01I₃, 0.1I₃), R = 0.01·I₃ |
| Position measurement noise | – | **0.01 m std** |
| Horizon N, Δt, max SCP iterations | 25, 0.1 s, 4 | unchanged (**both cases**) |
| Q, Q_f | diag(2,2,5), 1000·I₃ | **2·I₃, 1000·diag(2,2,5)** (docking frame) |
| Q_v, Q_ϕ, R | I₃, 5I₂, diag(2,2,0.1) | unchanged values; **on v − v_T, ϕ − ϕ_trim, u − u_trim** |
| Terminal velocity / attitude weights | 500 / 500 | unchanged (relative velocity / trim) |
| ρ_ν, ρ_c, ρ_u | 10⁵, 100, 2 | unchanged |
| ρ_α (collision slack) | – | **10⁴** |
| Trust region | "adaptive" | **SCvx ratio test, r₀ = 2, r ∈ [0.05, 3], thresholds 0.25 / 0.7** |
| Case 2 target velocity | [0.15, 0.10, 0] m/s | unchanged |

---

## 3. Results of the corrected code (journal numbers)

Ground truth, 10 seeds per level, Dryden wind σ = 0.1 m/s unless stated. Timings in the sweep CSVs
were taken with 10 parallel workers; the idle single-process timing is in §1.10.

### 3.1 Case 1 and Case 2 (`results/journal/category1/cases/`)

| | Success | t_capture (s) | Port error (cm) | Relative speed (m/s) | Peak cone violation (°) | Min obstacle distance (m) | Min α (pre-capture) | E | Peak speed (m/s) |
|---|---|---|---|---|---|---|---|---|---|
| Case 1 (static) | 10/10 | 6.09 ± 1.21 | 2.8 ± 0.7 | 0.085 ± 0.019 | 6.6 ± 2.9 | 0.486 ± 0.015 | 1.11 (1.18) | 17.7 ± 1.7 | 2.08 |
| Case 2 (linear) | 10/10 | 5.72 ± 0.29 | 2.9 ± 0.9 | 0.084 ± 0.030 | 5.9 ± 2.7 | 0.491 ± 0.017 | 1.12 (1.20) | 18.1 ± 0.8 | 2.24 |

Representative figures (seed 0, the same set as paper Fig. 3) are in
`results/journal/category1/static_seed0/` and `results/journal/category1/linear_seed0/`.

### 3.2 Cone half-angle (replaces Fig. 5; `results/journal/category1/cone/`)

| θ_dock | 10° | 20° | 30° | 40° |
|---|---|---|---|---|
| Success | 10/10 | 10/10 | 10/10 | 10/10 |
| t_capture (s) | 5.94 ± 1.26 | 6.08 ± 1.21 | 6.09 ± 1.21 | 5.80 ± 0.31 |
| Port error (cm) | 3.3 | 2.8 | 2.8 | 3.3 |
| Peak cone violation (°) | 6.5 | 7.4 | 6.6 | 3.8 |

The AIM trend (7.6 → 4.9 s) is **not reproduced**: the cone angle has little effect on docking
time. A likely reason: with the apex tied to the capture tolerance (§1.4), the final approach is
axial at every angle, and the cone mainly bounds the lateral excursion. The journal should present
cone angle against success, violation and accuracy, not only time.

### 3.3 Wind gusts (replaces Table II; `results/journal/category1/wind/`)

| Gust σ (m/s) | Success | t_capture (s) | Port error (m) | Peak cone violation (°) | Min α (pre-capture) | E |
|---|---|---|---|---|---|---|
| 0.1 | 10/10 | 6.09 ± 1.21 | 0.028 | 6.6 | 1.18 | 17.7 |
| 0.3 | 7/10 | 12.74 ± 3.51 | 0.045 | 20.2 | 1.05 | 30.4 |
| 0.5 | 2/10 | 12.10 ± 2.10 | 0.165 | 37.3 | 0.95 | 55.1 |
| 1.0 | 0/10 | – | 0.813 | 47.5 | 1.13 | 244.7 |

Isotropic gusts (σ_w = σ): 10/10, 5/10, 1/10, 0/10 (`results/journal/category1/wind_isotropic/`).

**Interpretation.** The paper's robustness claim (docking up to σ = 0.5) is an artefact of the
paper-era wind model (§1.6). Under physical gusts the method is reliable only up to σ ≈ 0.1–0.3 m/s.
The failure mechanism is identified (O1) and is the first Category 2 item.

---

## 4. Open issues exposed by the Category 1 work (hand-off to Categories 2–4)

> **Status:** O1–O7 are resolved in Category 2 and O8 is re-measured; see §11 for each. The
> diagnosis of O1 given here was incomplete; §10 corrects it.

* **O1. Disturbance-estimator divergence (Category 2.6) — the main robustness limiter.**
  * **Mechanism:** at σ ≥ 0.3 the chaser KF's disturbance estimate d̂ reaches 2–4 m/s² against a
    true disturbance of at most 0.3 m/s². The planner tilts and throttles against a phantom
    force; inputs then chatter between the limits (±25°, 2 ↔ 12.96 m/s²), yaw drifts (up to
    −36°), and α < 1 (contact) or runaway follows.
  * **Causes:**
    * R = 0.05 is about 500× the true measurement variance (10⁻⁴);
    * the filter's input is the *commanded*, not the achieved, acceleration, so every actuation
      mismatch is integrated into d̂;
    * the attitude/IMU sensors in cf2.xml are unused.
  * **Evidence:** §3.3 and ablation G.
* **O2. Lateral drift in the final descent (Category 2.6).** Even at σ = 0.1 the KF velocity
  estimate lags truth by up to 0.1 m/s, giving 5–10 cm of lateral drift during the descent and
  the 4–7° cone violations in §3.1–3.2.
* **O3. Obstacle safety buffer (Category 2.4/2.5 and 3.5).**
  * The executed path enters the 0.1 m buffer by up to about 3 cm (minimum 0.486 ± 0.015 m)
    while every plan node respects 0.5 m.
  * Cause: the rotor drag added in §1.6, which the prediction model does not include. Without
    rotor drag the minimum is 0.510 m.
  * The obstacle itself (0.4 m) was never closer than 0.06 m. Fix candidates: model drag in the
    planner; constrain inter-sample midpoints; tighten the constraint by the tracking error.
* **O4. Euler discretization (Category 2.1), unchanged here.** Δt/τ_t = 2 gives the predicted
  thrust lag a pole at −1 (it oscillates), and Δt/τ_rp = 1 removes the attitude lag. Use exact
  (ZOH) or RK4 discretization.
* **O5. Euler-angle convention (Category 2.2) and inner loop (Category 2.9).**
  * The model's thrust direction corresponds to R_x·R_y, but roll/pitch are read as ZYX.
  * The PD attitude loop saturates (kp = 200 with control limits ±1).
  * Yaw is not controlled well under gusts.
* **O6. SCP convergence.** δ < 10⁻³ is never reached within 4 iterations (converged fraction 0),
  so the scheme behaves as real-time iterations; the trust region never binds (§1.11). Fine for
  real time, but the journal should not claim per-step convergence.
* **O7. Case 2 target-velocity prior.** The target KF starts at the nominal v_base (as in the
  paper-era code). Either state this prior or initialize at zero with a larger covariance.
* **O8. Fig. 5 trend** (§3.2) needs a fresh interpretation in the journal.

---

## 5. Reproducing every number in this report

Environment: conda env `drones` (Python 3.10, MuJoCo 3.6.0, CVXPY 1.7.5, Clarabel, NumPy 2.2.6),
Intel i5-12400.

The Category 1 code was superseded by Category 2. Run these commands on the archived snapshot:
`cp -r simulation /tmp/cat1 && cp -r results/journal/category1/code/* /tmp/cat1/ && cd /tmp/cat1`
(verified to reproduce `runs.csv` bit-for-bit), with `--out` pointing at the destination.

```bash
cd simulation
python -m pytest tests                                    # 4 consistency tests
python run_experiments.py --sweep all --trials 10         # §3.1-3.3 -> results/journal/category1/{cases,cone,wind}
python run_experiments.py --sweep wind --trials 10 --tag wind_isotropic --set "wind_sigma_z_ratio=1.0"
python run_case.py --case static --seed 0 --out ../results/journal/category1/static_seed0
python run_case.py --case linear --seed 0 --out ../results/journal/category1/linear_seed0
python tools/baseline_aim2026.py --batch ../results/journal/category1/baseline_aim2026_code.jsonl   # baseline (slow: ~1.6 s/step)
```

Ablations of §1.2, §1.5 and §1.11 were run on the isotropic-wind code before the Dryden ratio
was added (they compare variants under identical conditions). Each is one command:

```bash
python run_experiments.py --sweep cases --tag A --set "Q_pos=(2.0,2.0,5.0)" "Qf_pos=(1000.0,1000.0,1000.0)" "wind_sigma_z_ratio=1.0"
python run_experiments.py --sweep cases --tag B --set "wind_sigma_z_ratio=1.0"                       # = current weights
python run_experiments.py --sweep cases --tag C --set "Q_pos=(5.0,5.0,2.0)" "Qf_pos=(1000.0,1000.0,1000.0)" "wind_sigma_z_ratio=1.0"
python run_experiments.py --sweep cases --tag D --set "Q_pos=(2.0,2.0,5.0)" "Qf_pos=(1000.0,1000.0,1000.0)" "trust_mode='schedule'" "wind_sigma_z_ratio=1.0"
python run_experiments.py --sweep cases --tag E --set "Q_pos=(2.0,2.0,5.0)" "wind_sigma_z_ratio=1.0"
python run_experiments.py --sweep cases --tag F --set "trust_mode='schedule'" "wind_sigma_z_ratio=1.0"
python run_experiments.py --sweep cases --tag G --set "kf_chaser_Q=(0.05,0.1,0.005)" "wind_sigma_z_ratio=1.0"
```

Idle timing of §1.10: three seeds per case run one after another in a single process with
`OMP_NUM_THREADS=1`; the first step, which includes CVXPY's one-off compilation (~1–2 s), is
excluded.

---
---

# Part II — Category 2: methods corrected

**Scope.** Category 2 covers the methods that were not done the right way, whatever the paper or the
code said: discretisation, attitude convention, trust region, constraints, estimation, inner loop,
fallback logic, contact/capture, terminal ingredients (items 2.1–2.12 of the original review). It
also covers three plant-model defects that the Category 2 work exposed (2.13–2.15). The objective is
unchanged: **SCP-based NMPC** (sequential convex programming, convex SOCP subproblems, Clarabel).
Every change keeps that structure. No new optimiser, no learned component, and no change of the
docking task.

**Evidence.** 580 seeded episodes (`results/journal/category2/`). The ablation (§9.4) runs every method
variant on **the same corrected plant** with the same seeds, so each difference is the effect of
one method change. Every number is computed on ground truth. Rerunning a sweep reproduces its
`runs.csv` bit-for-bit (checked for `cases`, `cone`, `wind`, `ablation/full`).

## 6. Summary

### 6.1 Headline (10 seeds per level; Case 1 = static, Case 2 = linear target)

| | After Category 1 (§3) | Category-1 methods on the corrected plant | **Category 2** |
|---|---|---|---|
| Case 1 / Case 2 success | 10/10 / 10/10 | 10/10 / 10/10 | **10/10 / 10/10** |
| Time to capture, Case 1 / Case 2 | 6.09 ± 1.21 / 5.72 ± 0.29 s | 5.81 ± 0.41 / 5.83 ± 0.39 s | **4.55 ± 0.09 / 4.58 ± 0.11 s** |
| Final distance to port | 2.8 / 2.9 cm | 2.9 / 2.9 cm | 2.9 / 2.8 cm |
| Peak cone violation (Phase 1) | 6.6° / 5.9° | 6.1° / 6.5° | **0.0° / 0.0°** |
| Min. obstacle-centre distance (constraint) | 0.486 m (0.5) | 0.481 m (0.5): hull overlaps the obstacle in 6/10 | **0.596 m (0.6)**: no overlap |
| Chaser velocity-estimate error (mean) | – | 0.141 m/s | **0.017 m/s** |
| Wind σ = 0.5 / 1.0 / 1.5 / 2.0 m/s, success | 2/10 / 0/10 / – / – | 10 / 10 / 10 / 10 | 10 / 10 / 7 / 7 |
| Same, **safe dock** (no contact, cone viol. ≤ 10°) | 0 / 0 / – / – | 5 / 1 / 1 / 1 | **10 / 8** / 1 / 0 |
| SCP iterations per step / plans converged | 4 / 0 % | 4 / 0 % | **3.2 / 55–67 %** |
| NMPC wall time per step (idle, i5-12400) | 45.5 ms | 49.3 ms | **40.2 ms** (p95 56 ms; 99.7 % < 100 ms) |
| Fallbacks used | not logged | 0 | **0** (§8) |

The middle column runs the Category 1 *methods* (`--preset legacy`, §9.4) on the Category 2 plant.
Comparing it with the right column isolates what the method corrections achieve.
Figure: `results/journal/category2/wind_comparison.png` (success, safe docking, time vs σ).

### 6.2 Verdicts at a glance

| # | Topic | Was | Now | Effect (ablation, §9.4) |
|---|---|---|---|---|
| 2.1 | Discretisation | forward Euler (thrust-lag pole at −1) | exact ZOH: exact lags + drag, Gauss–Legendre on a_T b3 | Euler: plans violate the obstacle margin by 3 cm, 6–16 % converge, σ=1: 10.1 s vs 7.3 s |
| 2.2 | Attitude convention | model Rx·Ry, measured ZYX (10 % error at 25°) | one ZYX convention; tilt from measured b3 (yaw-free) | bug fix; unit-tested |
| 2.3 | Trust region | one ∞-norm over mixed units | per-variable scaled, dimensionless r; scaled convergence test | unscaled: same paths, 0 % converge, always 4 iterations |
| 2.4 | Constraints on every node | fixed in §1.15 | + floor (2.15) | – |
| 2.5 | Obstacle radius / physics | chaser hull ignored; obstacle non-colliding | R_o + r_C + r_safe = 0.6 m; obstacle collides | Cat-1 clearance: hull overlap in 6/10 nominal runs |
| 2.6 | Estimation | 10 Hz position-only KF, commanded accel., R 500× too large | 100 Hz KF fusing position + accelerometer, achieved thrust, noise-based tuning | old KF: cone viol. 7.6–16.5°, 1 failure at σ=1, v-error 9× |
| 2.7 / 2.8 | Target prediction / mocap lookup | fixed in §1.16 / §1.14 | – | – |
| 2.9 | Inner attitude loop | saturating PD (bang-bang), 2.5× slower than model | SO(3) cascade (angle → rate), closed loop = model's τ_rp | PD: +17–22 % control energy, σ=1: 7.9 s, 8.0° |
| 2.10 | Failure handling | stale command reused silently | explicit, logged fallback (shifted tail → trim) | never needed (§8) |
| 2.11 | Contact / capture | no contact model | physical obstacle/target contacts logged; collision-free success | §9 |
| 2.12 | Terminal ingredients | none | terminal relative-equilibrium set (option) | no gain, slower at σ=1 → **off** by default |
| 2.13 | Drag in the prediction model | absent; all drag pushed into d | identified linear drag K in model and KF | d̂ peaks 0.45–1.16 vs 1.29–1.65 m/s²; σ=1: 7.3 vs 8.0 s |
| 2.14 | Target drift (plant) | v_T jumps with every gust sample | first-order response, τ = 1 s | §10 |
| 2.15 | Floor | none; target sank through the floor, chaser landed | planner constraint z ≥ 0.2 m; target rests on the floor | was the cause of the first σ=1 failures |

## 7. Item-by-item

Each item gives: **Problem**, **Fix** (what the code does now; file), **Evidence**, **Journal**.

### 7.1 (2.1) Discretisation — `dynamics.py: DiscreteModel`
* **Problem.** The paper's Eq. 6 is forward Euler with Δt = 0.1 s. With τ_t = 0.05 s the thrust lag
  maps to a_{k+1} = 2a_cmd − a_k, a pole at −1 that oscillates forever. With τ_rp = Δt the
  attitude lag vanishes in one step. Euler is also first-order accurate in p and v.
* **Fix.** Exact ZOH discretisation. The input is held over the sample, as it is applied. Lags
  and linear drag are integrated in closed form. The one nonlinear term, a_T b3(φ, θ), is
  integrated along the exact lag trajectory att(s) = u + (att_k − u)e^{−s/τ} with 5-point
  Gauss–Legendre quadrature. The linearisation is exact for this map (four 3×3 blocks per step),
  so the DPP subproblem stays vectorised: same structure, more parameters. `scheme="euler"` is
  kept for the ablation only.
* **Evidence.**
  * `tests/test_model.py`: the ZOH map matches a 400-step RK4 flow to < 10⁻⁷, while Euler is off
    by > 10⁻³. Analytic blocks match finite differences.
  * Ablation `euler` vs `full`: the executed path violates the obstacle margin by 3 cm (minimum
    distance 0.564–0.571 m vs 0.595–0.597 m) because the model mispredicts.
  * Under Euler, SCP converges in 6–16 % of steps instead of 55–67 %, and docking at σ = 1 takes
    10.1 ± 4.1 s instead of 7.3 ± 2.9 s.
* **Journal.** Replace Eq. 6 by the ZOH discretisation and state the quadrature.

### 7.2 (2.2) Attitude convention — `dynamics.py`, `sim.py`
* **Problem.** The model's thrust direction [sinθ, −sinφ cosθ, cosφ cosθ] is R = Rx(φ)Ry(θ), but
  roll and pitch were read from the quaternion as ZYX Euler angles, giving a 10 % error at 25°.
  With nonzero yaw the thrust direction was also rotated.
* **Fix.**
  * One convention throughout: ZYX at zero yaw, b3 = [cosφ sinθ, −sinφ, cosφ cosθ].
  * The NMPC's (φ, θ) are computed from the *measured body z-axis* b3 = R̂e3, so the model is
    exact for any yaw.
  * The inner loop builds R_d = Rz(0)Ry(θ_cmd)Rx(φ_cmd).
* **Evidence.** Unit test: (φ, θ) from R reproduce R e3 to 10⁻¹² for random yaw. In Category 2
  runs the mean peak yaw is ≤ 1.9° per level, and the maximum is 4.5°. With the Category-1
  methods the mean peak is up to 17.6°, and one run spun to 143°.
* **Journal.** Define b3 in this convention in Eq. 2.

### 7.3 (2.3) Trust region and convergence — `planner.py`, `config.py`
* **Problem.** A single ∞-norm bound r = 2 over m, m/s, rad and m/s². For the angles it never
  binds (25° = 0.44 rad), and convergence ‖ΔX‖∞ < 10⁻³ in the same mixed units is never reached
  (O6).
* **Fix.**
  * |x − x_ref| ≤ r·s_x and |u − u_ref| ≤ r·s_u, with s = (1 m, 1 m/s, θ_max, 2 m/s²), so r is
    dimensionless. The disturbance states are excluded from the trust region (they are fixed).
  * Kept the SCvx ratio test of §1.11.
  * Convergence: scaled ‖ΔX/s‖∞ < 10⁻², i.e. 1 cm, 1 cm/s, 0.25°, 0.02 m/s².
* **Evidence.**
  * 55–67 % of steps converge within the 4-iteration budget; mean 3.2 iterations instead of 4.
  * Ablation `unscaled_trust`: the same trajectories (4.53 vs 4.55 s), but 0 % converge and every
    step uses all 4 iterations. The scaling therefore saves about 20 % of solver work and makes
    convergence a measurable quantity.
* **Journal.** Report the scaled trust region and say the scheme converges in X % of steps and
  otherwise behaves as a real-time iteration with a 4-iteration budget. Do not claim per-step
  convergence.

### 7.4 (2.5) Obstacle constraint and contact physics — `planner.py`, `scene.xml`
* **Problem.**
  * The constraint ‖p − p_o‖ ≥ R_o + r_safe = 0.5 m bounds the chaser *centre*, so with its
    0.1 m hull the chaser may touch the obstacle surface: zero margin.
  * The obstacle geom had `contype=0`, so a real collision was never simulated.
* **Fix.**
  * The constraint is now R_o + r_C + r_safe = 0.6 m (Table I's r_safe is the margin), on every
    node.
  * The obstacle now collides with the chaser's collision meshes, and every chaser–obstacle and
    chaser–target contact is logged (`contact_*`, `success_collision_free`).
* **Evidence.**
  * Category 2: minimum 0.591 m over its 160 episodes (a ≤ 9 mm inter-sample/tracking shortfall
    of the 0.6 m plan), no hull overlap and no contact.
  * Category-1 methods: the hull overlaps the obstacle in 6/10 nominal runs (minimum 0.481 m), and
    physical contacts occur at σ ≥ 1.
* **Journal.** Eq. 19 with R_o + r_C + r_safe; Table I clearance 0.6 m.

### 7.5 (2.6) State estimation — `estimation.py`, `sim.py`
* **Problem.** (O1, O2)
  * The paper-era filter, reproduced in Category 1, ran at 10 Hz on position only.
  * Its input was the *commanded* acceleration, so every actuation mismatch was integrated into d̂.
  * Its tuning (R = 0.05) was 500× the real measurement variance.
  * Roll and pitch were noise-free ground truth, and the thrust state was the last command.
  * Result: the velocity estimate lagged by up to 0.1 m/s, and d̂ could run away.
* **Fix.**
  * **Sensors (all noisy, Config):**
    * motion-capture position at 100 Hz (σ = 1 cm, unchanged);
    * the CF2 accelerometer (σ = 0.1 m/s² per 500 Hz sample) and gyro (0.01 rad/s);
    * an onboard attitude estimate (0.005 rad per axis).
  * **Chaser KF [p, v, d] at 100 Hz:**
    * **Prediction:** integrates v̇ = a_thr − Kv + d exactly. a_thr = â_T b̂3 − g e3 is the thrust
      actually produced: measured b3, and â_T from the known first-order motor model driven by
      the commands (`MotorModel`).
    * **Accelerometer update:** z = R̂ f − g e3 = a_thr − Kv + d, which makes d and v directly
      observable.
    * **Position update:** motion capture.
    * **Tuning:** R from the sensor noise. q_v = 10⁻³ and q_d = 0.1, from a ground-truth sweep:
      q_v = 0.1 gives 4× the velocity error, and q_d is insensitive between 0.03 and 1.
  * **Target KF at 100 Hz:** continuous white-acceleration model, starting at v = 0 with
    σ_v = 0.5 m/s instead of the nominal velocity (O7).
  * The NMPC's initial thrust state is the motor model's â_T, not the last command.
* **Evidence.**
  * Velocity-estimate error 0.016–0.017 m/s against 0.14–0.20 m/s for the Category-1 filter, at
    every wind level.
  * d̂ peaks at 0.45 m/s² on average in nominal runs, 1.4 m/s² on average at σ = 2, and 2.3 m/s² at
    most. It tracks the drag rather than running away: the velocity error stays at 0.016 m/s.
  * Unit test: synthetic recovery of d and v.
  * Ablation `no_imu_estimator`, against the full method at the same four levels:

    | Level | Cone violation (°): full / old KF | Success: full / old KF |
    |---|---|---|
    | nominal static | 0.0 / 7.6 | – |
    | Case 2 | 0.0 / 9.7 | – |
    | σ = 0.5 | 1.5 / 9.8 | – |
    | σ = 1.0 | 6.1 / 16.5 | 10/10 / 9/10 |

    At σ = 1 the old KF also docks in 10.3 s instead of 7.3 s. This is the largest single
    contribution.
* **Journal.** Replace Eq. 8–9 by the 100 Hz position + IMU KF and give the sensor table. The
  "EKF" label is still wrong (§1.5).

### 7.6 (2.9) Inner attitude loop — `sim.py: attitude_torque`, `tools/identify_plant.py`
* **Problem.**
  * The PD loop (k_p = 200 against a ±1 command range) saturates for errors above 0.3°, so it is
    bang-bang.
  * Its closed loop is 2.5× slower than the τ_rp = 0.1 s the NMPC assumes, and it overshoots.
  * Yaw was held poorly (up to 17.6°).
* **Fix.** A geometric SO(3) cascade.
  * **Angle loop:** ω_d = −e_R/τ_rp, with e_R = ½(R_dᵀR − RᵀR_d)^∨.
  * **Rate loop:** τ = J k_ω(ω_d − ω) + ω × Jω, with k_ω = 50 s⁻¹ ≥ 4/τ_rp.
  * The closed loop is overdamped with mean delay exactly τ_rp, which is the NMPC's model by
    construction.
* **Evidence.** `tools/identify_plant.py` (roll steps from hover):

  | Step | cascade mean delay / overshoot | PD mean delay / overshoot |
  |---|---|---|
  | 2.9° | 0.097 s / 0 % | 0.166 s / 8.8 % |
  | 11.5° | 0.105 s / 0 % | 0.235 s / 0.7 % |
  | 25° | 0.126 s / 0 % (torque limit) | 0.256 s / 0 % |

  Ablation `pd_attitude`:
  * 16–22 % more control energy;
  * σ = 1: 7.9 s and 8.0° against 7.3 s and 6.1°.

  The NMPC tolerates the mismatch, so the effect is moderate. The model is now right.
* **Journal.** Describe the inner loop. Table I's τ_rp is the *designed* closed-loop time constant.

### 7.7 (2.10) Failure handling and fallbacks — `planner.py`
See §8, which lists every fallback in the code and how often each one triggered.

### 7.8 (2.11) Contact and capture — `scene.xml`, `sim.py`, `metrics.py`
* **Fix.**
  * Physical contacts (obstacle; target before capture) are simulated and logged.
  * `success_collision_free` additionally requires no contact.
  * The capture test remains Eq. 20 (|p − p_port| ≤ 5 cm and |v − v_T| ≤ 0.15 m/s, held 0.5 s, on
    ground truth). The cone apex geometry (§1.4) bounds the lateral error at the port to
    r_capture.
* **Not done.** A mechanical latch model (weld on capture). It depends on the docking mechanism
  and belongs to Category 3/4.
* **Evidence.** Category 2: 0 contacts in its 160 episodes and in every ablation variant except
  those using the Category-1 methods. Category-1 methods: obstacle contacts in
  1, 2 and 1 of 10 runs at σ = 1, 1.5 and 2.

### 7.9 (2.12) Terminal ingredients — `planner.py`, `Config.terminal_equilibrium`
* **Implemented as an option.** A terminal relative-equilibrium set: v_N = v_T and the
  attitude/thrust at the trim. Nominally, the shifted plan followed by station-keeping is then
  feasible, which is the textbook recursive-feasibility argument.
* **Evidence (ablation `terminal_set`).** Identical up to σ = 0.5 (4.56 / 4.58 / 5.59 s). Slower at
  σ = 1 (8.62 ± 4.02 vs 7.29 ± 2.86 s) and no safety gain. The large terminal weights already
  make the terminal state nearly an equilibrium.
* **Decision.** Off by default. Feasibility of every subproblem is guaranteed by the virtual
  control and the slacks (exact-penalty form). The journal may state the terminal-set variant
  and its result.

### 7.10 (2.13, new) Drag in the prediction model — `config.drag_model`, `tools/identify_plant.py`
* **Problem.** The plant has quadratic body drag (MuJoCo fluid model: 0.113 v|v| m/s²
  horizontally, 0.163 vertically, identified to within 1.4 %) plus linear rotor drag (0.21, 0.23
  s⁻¹). The model had none, so the estimated "disturbance" also had to carry the vehicle's own
  speed-dependent drag, which varies over the horizon (O3).
* **Fix.** A linear drag K = diag(0.33, 0.33, 0.42) s⁻¹ (rotor drag plus the least-squares linear
  fit of the body drag over 0–1.5 m/s) in both the NMPC model (exact in the ZOH map) and the KF.
  d now represents mostly K·w (wind) and is nearly constant over the horizon. The trim holds
  v = v_T against drag (`wind_trim`).
* **Evidence (ablation `no_drag_model`).**
  * d̂ peaks at 1.29–1.65 m/s² instead of 0.45–1.16;
  * σ = 1: 8.0 vs 7.3 s;
  * nominal: within 0.1 s.
  * O3 (obstacle intrusion) turns out to be fixed mainly by the estimator (7.5): the minimum
    obstacle distance is 0.596 m with or without the drag model.
* **Journal.** Add −Kv to Eq. 2 and state the identification.

### 7.11 (2.14, new, plant) Target drift dynamics — `environment.py`
* **Problem.** The target velocity was v_T = v_base + 0.5·w(t) *instantaneously*. A first-order
  Dryden (OU) gust has white-noise increments, so at 500 Hz the target velocity jumped by about
  0.08 m/s per 0.1 s at σ = 0.5. No body with mass moves like that: wind moves a drifting drone
  through drag. The docking test requires |v − v_T| ≤ 0.15 m/s for 0.5 s, which this target model
  makes nearly unattainable at moderate wind (§10).
* **Fix.** The target velocity follows v_base + 0.5·w through a first-order lag, τ = 1 s, the
  scale of m/k for a CF2-size vehicle. The target starts in equilibrium with the initial wind.
  `target_wind_tau = 0` restores the old model.
* **Journal.** State the target drift model.

### 7.12 (2.15, new) Floor — `planner.py`, `environment.py`
* **Problem.** Nothing kept either vehicle above ground. At σ = 1 the target's vertical drift
  (std 0.25 m/s) took it through the floor (z = −0.7 m). The chaser followed and landed (v = 0,
  d̂_z = 7.8 m/s²), causing all 3 failures of the first σ = 1 batch.
* **Fix.** A hard floor constraint z_k ≥ 0.2 m (r_C + 0.1 m) on every node. The target comes to
  rest on the floor (z ≥ r_T). `target_grounded` logs it: 1/10 runs at σ = 0.5, 4/10 at σ = 1,
  5/10 at σ = 1.5 and 2.
* **Journal.** Add the altitude constraint to the constraint list. This is a standard real-world
  safety constraint (Category 3.7).

### 7.13 Plant changes that make the benchmark harder (Category 2 prerequisites)
* **Motor lag.** The CF2 thrust actuator has a first-order lag (`cf2.xml`, `filterexact`,
  τ = 0.05 s). It had none, so the model's τ_t described nothing in the plant. Identified:
  0.049 s.
* **Sensor noise:** accelerometer, gyro and attitude, as in 7.5. The controller reads no ground
  truth.
* **A physical obstacle** (7.4).

The Category-1-methods column of §6.1 runs on this same harder plant.

## 8. Fallbacks and safeguards (complete list)

Every place where the code substitutes a value or path when the primary method cannot provide one.
Counts are over the 160 Category 2 episodes of `cases`, `cone`, `wind` and `ablation/full`
(about 11 000 NMPC steps), from the logged columns.

| # | Where | Trigger | Fallback | Logged as | Triggered |
|---|---|---|---|---|---|
| F1 | `ScpNmpc.solve` | no SCP iteration of the step accepted (solver failure, or every iterate rejected by the ratio test) | apply the next input of the last accepted plan (shifted tail), for at most N consecutive steps | `plan_fallback = 1`, `fallback_frac` | **0** |
| F2 | same | F1 exhausted (> N steps), or no plan yet | wind/drag trim (station-keeping relative to the target) | `plan_fallback = 2`, `fallback_trim_frac` | **0** |
| F3 | `_unit_rows` (obstacle / collision linearisation) | reference point within 10⁻⁶ m of the obstacle / target centre (normal undefined) | normal = +z (obstacle), −n_app (target) | `normal_fallback_count` | **0** |
| F4 | `solve` (trim) | wind trim beyond tilt or thrust limits | clip to the limits | `trim_clipped_frac` | **0** |
| S1 | `solve` (within a step) | subproblem not optimal, or iterate rejected | halve r and re-linearise (SCvx; not a fallback) | `solver_failed_frac` (final iterate) | 0.21 % of steps, always after an accepted iterate |
| S2 | Clarabel | "optimal_inaccurate" | accepted as optimal | `solver_inaccurate_frac` | 0.015 % of steps |
| S3 | `ChaserKF`, `TargetKF` | none | – (no estimator fallback exists) | – | – |

The Category 1 code had F1's behaviour implicitly: the shifted reference was returned silently.
F1–F4 are now explicit, counted and reported by `run_experiments.py`. The plant clamps the
target at the floor (7.12); that is a physical boundary in the simulator, not a controller
fallback.

## 9. Results (`results/journal/category2/`)

### 9.1 Case 1 and Case 2 (`cases/`)

| | success | t_capture (s) | port error (cm) | rel. speed (m/s) | cone viol. (°) | min obs. dist (m) | α pre-capture | E |
|---|---|---|---|---|---|---|---|---|
| Case 1 | 10/10 | 4.55 ± 0.09 | 2.9 | 0.043 | 0.0 | 0.596 | 1.30 | 21.9 |
| Case 2 | 10/10 | 4.58 ± 0.11 | 2.8 | 0.045 | 0.0 | 0.596 | 1.30 | 22.1 |

Per-run figures (paper Fig. 3/4 style): `static_seed0/`, `linear_seed0/`. Control energy is about
25–28 % higher than with the Category-1 methods (17.1 / 17.9): the approach is 1.3 s faster.

### 9.2 Cone half-angle (`cone/`, replaces Fig. 5; O8)

| θ_dock | 10° | 20° | 30° | 40° |
|---|---|---|---|---|
| success | 10/10 | 10/10 | 10/10 | 10/10 |
| t_capture (s) | 4.53 ± 0.09 | 4.56 ± 0.09 | 4.55 ± 0.09 | 4.55 ± 0.09 |
| peak cone violation (°) | 4.4 | 0.1 | 0.0 | 0.0 |

The cone angle does not change the docking time; it changes the constraint margin (only the 10°
cone is ever active). The paper's Fig. 5 trend (7.6 → 4.9 s) is not reproduced, as in §3.2.

### 9.3 Wind gusts (`wind/`, `wind_cat1_methods/`, figure `wind_comparison.png`; replaces Table II)

| σ (m/s) | 0.1 | 0.3 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| **Category 2** success | 10/10 | 10/10 | 10/10 | 10/10 | 7/10 | 7/10 |
| safe dock (no contact, cone ≤ 10°) | 10 | 10 | 10 | 8 | 1 | 0 |
| t_capture (s) | 4.55 ± 0.09 | 4.63 ± 0.24 | 5.41 ± 1.36 | 7.29 ± 2.86 | 14.7 ± 3.2 | 13.6 ± 4.9 |
| port error (cm) / peak cone viol. (°) | 2.9 / 0.0 | 3.5 / 0.0 | 3.6 / 1.5 | 3.3 / 6.1 | 5.5 / 19.5 | 5.6 / 16.5 |
| Category-1 methods success / safe | 10 / 9 | 10 / 7 | 10 / 5 | 10 / 1 | 10 / 1 | 10 / 1 |
| Category-1 methods: cone viol. (°) / runs with hull–obstacle overlap / contacts | 6.1 / 6 / 0 | 7.5 / 6 / 0 | 11.4 / 4 / 0 | 30.4 / 3 / 1 | 33.5 / 3 / 2 | 31.3 / 2 / 1 |
| After Category 1 (§3.3, old plant) success | 10/10 | 7/10 | 2/10 | 0/10 | – | – |

* **Up to σ = 1 m/s** (3-axis wind RMS ≈ 1.4 m/s) Category 2 docks every time. Up to σ = 0.5 every
  dock is safe; at σ = 1, 8/10 are.
* **The six failures at σ ≥ 1.5** are all timeouts: the chaser holds on the cone axis 7–13 cm from
  the port, with no contact and no fallback, because it will not enter the capture cone unless
  aligned.
* **The Category-1 methods "succeed" there** by approaching from the side (cone violation above
  30°, as in their nominal runs). A real latch would miss or strike from that direction.
* **The safe-dock rate is the relevant comparison.** Neither method docks safely at σ ≥ 1.5 with
  this capture tolerance; §11 lists what could extend it.

### 9.4 Ablation (`ablation/<variant>/`, same plant and seeds; 10 seeds per level)

t_capture in s (success if < 10/10) / peak cone violation in °:

| variant (one change from `full`) | static σ=0.1 | Case 2 σ=0.1 | static σ=0.5 | static σ=1.0 | other |
|---|---|---|---|---|---|
| **full (Category 2)** | 4.55 / 0.0 | 4.58 / 0.0 | 5.41 / 1.5 | 7.29 / 6.1 | conv. 55–67 %; v-err 0.017 |
| `cat1_methods` (all Category-1 methods) | 5.81 / 6.1 | 5.83 / 6.5 | 7.47 / 11.4 | 9.56 / 30.4 | 0 % conv.; hull–obstacle overlap; 1 contact; yaw 14.6° |
| `no_imu_estimator` (2.6) | 4.44 / 7.6 | 5.47 / 9.7 | 5.51 / 9.8 | 10.29 (9/10) / 16.5 | v-err 0.15–0.18 |
| `euler` (2.1) | 4.74 / 0.0 | 4.80 / 0.0 | 5.84 / 1.8 | 10.12 / 9.8 | obs. 0.564–0.571 m; conv. 6–16 % |
| `pd_attitude` (2.9) | 4.63 / 0.0 | 4.69 / 0.0 | 5.78 / 1.8 | 7.94 / 8.0 | E +16–22 % |
| `no_drag_model` (2.13) | 4.46 / 0.0 | 4.51 / 0.0 | 5.60 / 1.7 | 7.96 / 7.0 | d̂ peak 1.3–1.65 m/s² |
| `unscaled_trust` (2.3) | 4.53 / 0.0 | 4.55 / 0.0 | 5.56 / 1.7 | 7.27 / 6.0 | 0 % conv.; 4.0 iterations/step |
| `terminal_set` (2.12) | 4.56 / 0.0 | 4.58 / 0.0 | 5.59 / 1.5 | 8.62 / 6.6 | – |
| `plant_instant_target` (2.14 undone) | 4.60 / 0.0 | 4.61 / 0.0 | 12.72 (5/10) / 14.4 | (0/10) / 31.6 | – |
| `cat1_methods_instant_target` | 6.63 / 5.8 | 6.65 / 6.7 | 18.1 (1/10) / 37.8 | (0/10) / 52.9 | ≈ the §3.3 result |

No single change is responsible for everything. The estimator (2.6) and the exact discretisation
(2.1) matter most for cone accuracy and robustness. The SO(3) inner loop and the drag model help
at high wind. Trust-region scaling saves computation. The terminal set gives nothing here.

### 9.5 Computation (idle i5-12400, one process, `OMP_NUM_THREADS=1`, 3 seeds × 2 cases)

| | wall/step mean | p95 | max | < 100 ms | SCP iterations | Clarabel per iteration |
|---|---|---|---|---|---|---|
| Category 2 | 40.2 ms | 56.2 ms | 102.5 ms | 99.7 % | 3.20 | 9.8 ms |
| Category-1 methods | 49.3 ms | 57.4 ms | 70.5 ms | 100 % | 4.00 | 9.9 ms |

The exact discretisation adds parameters to the subproblem but no solver time per iteration.
Fewer iterations make the step 18 % faster on average. One step in 300 exceeded 100 ms by
2.5 ms. Wall times in the parallel sweeps
(60–150 ms) are inflated by 10 concurrent processes and are not timing results.

## 10. Corrections to Category 1 conclusions

1. **§0 finding 1 and O1 overstated the estimator as *the* cause of the wind failures.** With the
   Category-1 methods unchanged, correcting the plant (2.14 target drift, 2.15 floor) raises
   success at σ = 0.5 / 1.0 from 2/10 / 0/10 to 10/10 / 10/10 (`cat1_methods` vs
   `cat1_methods_instant_target`). Even the Category 2 controller docks only 5/10 / 0/10 under
   the instantaneous target model (`plant_instant_target`). The dominant cause was therefore the
   unphysical target motion, which makes |v − v_T| ≤ 0.15 m/s unattainable, and the sinking
   target. The estimator runaway was a consequence of the resulting input chatter. The estimator
   was still deficient: replacing it is the largest *method* gain (§9.4).
2. **The baseline numbers in §0 and §3 remain valid as a record**, since they reproduce from the
   archived code. The journal should report the Category 2 plant and results (§9), and may cite
   §3.3 only as "earlier model".

## 11. Status of the Category 1 open issues, and what remains

| Issue | Status |
|---|---|
| O1 estimator divergence | **Fixed** (7.5); diagnosis corrected (§10) |
| O2 lateral drift in the descent | **Fixed**: cone violation 0.0° nominal, ≤ 1.5° up to σ = 0.5 |
| O3 obstacle buffer | **Fixed**: 0.596 m against a 0.6 m constraint (4 mm inter-sample), no contact |
| O4 Euler discretisation | **Fixed** (7.1) |
| O5 Euler convention, saturated PD, yaw | **Fixed** (7.2, 7.6); peak yaw ≤ 1.9° |
| O6 SCP convergence | **Fixed/measured** (7.3): 55–67 % converge, 3.2 iterations |
| O7 target velocity prior | **Fixed**: v₀ = 0, σ_v = 0.5 m/s |
| O8 Fig. 5 trend | **Re-measured** (9.2): not reproduced; reinterpret |

**Remaining, for Categories 3–4 (not done here):**
* **Latency (3.1).** The simulation pauses while the NMPC solves (40 ms). On hardware the plan
  arrives one solve late: predict x₀ forward by the solve time.
* **Downwash (3.2):** not modelled.
* **Target attitude (3.3):** the port and cone axis are fixed in the world frame.
* **Sensing:** no delay or dropout, and relative sensing instead of motion capture (3.4).
* **CF2 thrust and torque maps, battery (3.6).** Note: the model's torque limit (1 mN·m) is
  several times (roughly 4–9×) below what a CF2 produces near hover, which makes the 25° attitude response torque-limited
  (7.6).
* **Abort-to-standoff on high estimate covariance, geofence, ROS 2 interface (3.7).** The floor
  is done (7.12).
* **Robustness beyond σ = 1 m/s.** Gust preview / disturbance prediction (d is held constant over
  the horizon), and an adaptive capture strategy (wait at the standoff for a lull).
* **Mechanical capture model (2.11 remainder).**

## 12. Reproducing Part II

Since Category 3 the default `Config` is the full Category-3 stack. Add `--preset cat2` to every
command below (`--preset legacy` already includes it). Both presets reproduce the stored runs
bit-for-bit (checked: cases static 0 / linear 2, wind_cat1_methods σ = 0.5 seed 3, ablation euler
linear seed 1; `tests/test_cat3.py`). The Category-2 code itself is commit `e726080` on this branch.

```bash
cd simulation
python -m pytest tests                                          # 9 tests (model, ZOH, linearisation, DPP, KF)
python tools/identify_plant.py                                  # drag, motor lag, attitude response (7.6, 7.10)
O=../results/journal/category2
python run_experiments.py --sweep cases --out $O
python run_experiments.py --sweep cone  --out $O
python run_experiments.py --sweep wind  --out $O
python run_experiments.py --sweep wind  --out $O --tag wind_cat1_methods --preset legacy
A=$O/ablation; R="python run_experiments.py --sweep robust --out $A"
$R --tag full
$R --tag cat1_methods --preset legacy
$R --tag no_imu_estimator     --set "estimator='legacy'"
$R --tag euler                --set "discretization='euler'"
$R --tag pd_attitude          --set "attitude_ctrl='pd'"
$R --tag no_drag_model        --set "drag_model=(0.0,0.0,0.0)"
$R --tag unscaled_trust       --set "trust_scale=(1.0,1.0,1.0,1.0)" "trust_r0=2.0" "trust_r_min=0.05" "scp_tol=1e-3"
$R --tag terminal_set         --set "terminal_equilibrium=True"
$R --tag plant_instant_target --set "target_wind_tau=0.0"
$R --tag cat1_methods_instant_target --preset legacy --set "target_wind_tau=0.0"
python run_case.py --case static --seed 0 --out $O/static_seed0
python run_case.py --case linear --seed 0 --out $O/linear_seed0
python tools/compare_sweeps.py ../results/journal/category1/wind $O/wind_cat1_methods $O/wind \
  --labels "Category 1 (code + plant)" "Category-1 methods, corrected plant" "Category 2" --out $O/wind_comparison.png
```

Ablation runs before §8's instrumentation lack the four fallback columns; their `fallback_frac`
(present) is 0 everywhere. `--preset legacy` = `config.LEGACY_METHODS`: Euler, 10 Hz position-only
KF, PD attitude loop, no drag model, unscaled trust region, clearance 0.5 m. It keeps the
Category 2 attitude convention (2.2 is a bug fix, not a method choice).

---

# Part III — Category 3: real-world translation (safe first hardware experiments)

**Goal set by the authors.** The aim is not to copy reality into the simulation. It is to make
sure nothing fatal happens when the method first flies: the simulation must contain whatever
can make a hardware run fail or crash. The method stays the same: SCP-NMPC on the same reduced
model.

**Decision rule.**
* Each real-world element is added on top of the Category-2 code.
* The element **stays in the default** if docking still works well with it.
* If docking fails, the element is not adopted. The failure, and exactly which element caused
  it, is reported (§16).
* Every element is a `Config` switch. `config.CAT2_METHODS` turns all of them off and reproduces
  Category 2 bit-for-bit (§12).

**Evidence.**
* 1,070 seeded episodes in `results/journal/category3/`.
* The ladder: the Category-2 code plus one more element per rung, cumulative, on a 4-condition
  grid with 10 seeds each.
* Each element alone on the Category-2 code.
* The final stack on the paper's experiments (cases, cone, wind).
* Sweeps of every new parameter.
* Model-mismatch and supervisor stress tests.

All metrics are on ground truth. New outcome classes (`metrics.py`):
* **docked**: success, no unsafe event;
* **safe abort**: the supervisor aborted, no unsafe event;
* **timeout**;
* **unsafe**: any of
  * a physical mesh contact before capture;
  * the obstacle hull breached;
  * the chaser and target hull *spheres* overlapping before capture (α < 1);
  * the chaser below 0.1 m;
  * the chaser more than 0.3 m outside the fence (the arena wall).

The 0.1 m hull spheres are about twice the CF2's real half-size. A sphere overlap is therefore a
conservative near-miss, not a crash. Across all 1,070 episodes there was **no physical contact**.

## 13. Summary

### 13.1 Headline (10 seeds per condition)

| | Category 2 code (ideal plant) | **Category 3 default (full stack)** |
|---|---|---|
| Static, σ = 0.1: docked | 10/10, 4.55 ± 0.09 s | **10/10, 4.94 ± 1.02 s** (9 of 10: 4.6 s; 1 aborted on a 0.25 s motion-capture gap and re-docked at 8.0 s) |
| Linear, σ = 0.1: docked | 10/10, 4.58 ± 0.11 s | **10/10, 4.96 ± 1.02 s** |
| Port error / relative speed at capture | 2.9 cm / 0.043 m/s | 2.7 cm / 0.062 m/s |
| Peak cone violation (nominal) | 0.0° | 0.0° |
| Min. obstacle distance (constraint 0.6 m) | 0.596 m | 0.589 m (hull contact 0.5 m) |
| Control energy E | 21.9 | 23.5 |
| Target tilt (peak) / chaser–target tilt at capture | 0° (no attitude) / 1.3° | 2.4° / 2.7° |
| Downwash on the target (peak) | not modelled | 0.040 N (4 g) |
| σ = 0.5 (static): docked / safe abort / unsafe | 10 / 0 / 0 | 9 / 1 / 0 |
| σ = 1.0 (static): docked / safe abort / timeout / unsafe | 10 / 0 / 0 / 0 | 4 / 5 / 1 / 0 |
| NMPC solve (idle, 1 core, after the first) | 42 ms mean, p95 55 ms | 42 ms mean, p95 57 ms, p99 62 ms |

**What the table says.**
* In indoor conditions (σ ≤ 0.3 m/s) the full real-world stack docks every time. Accuracy is
  unchanged (2.7 cm), and there is no unsafe event and no contact.
* In strong wind, Category 2 succeeds more often only because its plant is idealised and has no
  arena.
* With the realistic elements, the default stack converts every would-be unsafe episode at
  σ ≤ 1.0 into a safe abort. The supervisor aborts mostly because the drifting target leaves the
  7 × 5 m flight volume (§15.1).

### 13.2 Verdicts

| # | Element | Verdict | Default |
|---|---|---|---|
| 3.1 | Per-motor CF2.1 actuation (4 rotors with lag, 0.12 N each, firmware capping) | **Kept**: docking unchanged | on |
| 3.2 | Stock Crazyflie firmware PID inner loop (replaces the SO(3) cascade); τ_rp re-identified as 0.15 s | **Kept**: safer than the cascade on this plant at σ = 1 | on |
| 3.3 | Free-flying target (6-DoF CF2.1 with its own controller); port and cone fixed to its body, using its measured attitude | **Kept**: docking unchanged | on |
| 3.4 | Downwash of the chaser on the target | **Kept for a chaser of ≤ ½ the target's weight**. **Not adopted for an equal-size pair: docking fails (§16, F1)** | on, `downwash_chaser_scale = 0.5` |
| 3.5 | Latency: motion capture 10 ms, command 80 ms; model-based prediction over the latency | **Kept with compensation.** Without compensation docking fails (§16, F3) | on |
| 3.6 | Motion-capture dropouts (5 %, bursts of 50 ms) | **Kept**: docking unchanged | on |
| 3.7 | Geofence (planner constraints) + safety supervisor (abort / retry / give up / blind hover) | **Kept**: no cost at σ ≤ 0.3. Prevents every unsafe event in the stress tests | on |
| — | Pre-dock hold at the standoff (remedy tried for F1) | **Not adopted**: never settles | removed |
| — | "Outside the cone within 0.5 m" abort trigger | **Not adopted**: aborted far from any contact (F4) | replaced by the contact trigger |

### 13.3 The three questions

**(1) Downwash: how to model it, and is it worth it?**
* **Model.** The chaser's wake is modelled as a free turbulent jet that carries the chaser's
  thrust as momentum flux. It has a Gaussian profile whose width grows linearly with distance.
  Each of the target's four rotor disks receives the flux it intercepts, as a force, and the
  lever arms produce a torque (`environment.downwash_wrench`).
* **Calibration.** One parameter, the spreading rate 0.085, was calibrated to the 9 g measured
  between two Crazyflies 0.3 m apart (Shi et al., *Neural-Swarm*, ICRA 2020).
* **Effect at the port.** A CF2-sized chaser pushes the target down with about 8 g, 30 % of its
  weight. Your smaller chaser (half the target's weight) pushes with about 4 g.
* **Is it worth it? Yes.** It is the single element that decides whether docking is possible:
  * chaser ≤ ½ the target's weight: docking works (10/10 at σ = 0.1);
  * 0.75: 5/10, with 2 unsafe;
  * equal size: 1/10, with 8 unsafe.
* **Mechanism.** The target sags under the wake, its altitude integrator pushes it back, and the
  resulting bounce (±0.3 m/s) is chased out of phase through the 90 ms latency.
* **Consequence for hardware.** "A smaller chaser docks from above" is not just convenient, it is
  *required*. Keep the chaser's thrust at most half the target's weight, or Category 4 must make
  the planner downwash-aware (§19).

**(2) Are the chaser and target dynamics modelled to the fullest? Does that cost docking accuracy?**
They are modelled to the fullest **in the plant**, and deliberately **not in the planner**.
Docking accuracy does not drop.

*Plant (what the simulation integrates: ground truth, MuJoCo RK4 at 500 Hz)*

| | Chaser | Target |
|---|---|---|
| Body | Full 6-DoF rigid body, 27 g, CF2 inertia | Same (free joint; before Category 3 it was a kinematic mocap body) |
| Actuation | 4 rotors at 32.5 mm × 32.5 mm (X configuration), each with a first-order lag of 50 ms, 0–0.12 N, yaw reaction torque 0.0070 m × thrust | Same |
| On-board control | Stock firmware attitude PI → rate PID at 500 Hz, legacy mixer with capping | Same firmware loop, plus its own *distressed* outer loop: altitude hold (PID, 100 Hz) and a weak horizontal velocity loop toward v_base, so the wind makes it drift (gain 0.5, ~1.5 s) |
| Aerodynamics | Quadratic body drag on the air-relative velocity (MuJoCo fluid model) + linear rotor drag (Förster 2015) | Same, **plus the chaser's downwash** (force and torque) |
| Sensing | Noisy IMU and attitude at 500 Hz on board. Motion capture at 100 Hz to the ground station, 10 ms late, 5 % burst dropouts | Motion-capture pose (position **and attitude**), same delay and dropouts |

*Planner model (what the NMPC predicts with)*

| | Chaser | Target |
|---|---|---|
| States | 12: position, velocity, roll, pitch, collective thrust, disturbance | Position and velocity (KF), plus the measured attitude R_T |
| Dynamics | Exact translational dynamics with linear drag. Attitude as the **closed-loop** first-order lag of the inner loop (τ_rp = 0.15 s, identified on the plant: least squares 0.148 s). Thrust lag 50 ms. Disturbance constant over the horizon | Constant velocity. Port and docking axis rigidly attached to the body at the measured attitude, held over the horizon |
| Discretisation | Exact ZOH, linearised per SCP iteration | — |

*Why the planner does not use the full model.*
* At 10 Hz only the closed-loop attitude matters. The rotational dynamics are 100× faster and the
  firmware owns them.
* A rigid-body model in the SOCP would add 6 states and the quaternion nonlinearity. That would
  push the solve past the real-time budget (now 42 ms mean, 62 ms p99, against a 70 ms
  deadline).
* What the reduced model misses (motor-level effects, downwash, the target's own control) is
  absorbed by the disturbance estimate and by feedback.

*Does accuracy suffer?* No:
* port error 2.9 → 2.7 cm;
* time to capture 4.55 → 4.6 s nominal;
* the ladder rungs that add the full plant dynamics (V1–V3, §15.1) are indistinguishable from
  Category 2 at σ ≤ 0.5.

What the full models cost is time in strong wind (σ = 0.5: 5.4 → 6.2 s with the quad target). In
short: both are done, the plant at full fidelity and the planner reduced, with the reduction
justified by these numbers.

**(3) The inner PID loop: why, is it still there, is it required?**
* **History.**
  * The paper used a PD loop on Euler angles (saturating, Category 1).
  * Category 2 replaced it with an SO(3) angle → rate cascade.
  * Category 3 replaces it, by default, with the **stock Crazyflie firmware PID**
    (`crazyflie.CfPid`).
* **Why it exists.** It is **required**. A quadrotor's attitude is open-loop unstable, and the
  NMPC runs at 10 Hz on a ground PC. Attitude must be stabilised at ≥ 250–500 Hz *on board*:
  radio latency alone (≥ 10 ms) rules out off-board attitude control.
* **On hardware you do not write this loop.** The NMPC sends (roll, pitch, yaw rate = 0,
  thrust) setpoints over the radio (`crazyflie.cflib_setpoint`), and the firmware PID tracks
  them.
* **Role in simulation.** It stands in for the firmware. That is why the default is now the
  firmware's own structure and gains (verified against `platform_defaults_cf2.h`):
  * attitude kp 6, ki 3;
  * rate kp 250, ki 500, kd 2.5.

  Simulating the loop that will actually fly changed two things:
  * The NMPC's attitude time constant had to be re-identified: 0.15 s, not 0.10.
  * The firmware PID is *safer* than our cascade on the per-motor plant. At σ = 1, the cascade
    gave 3/10 hull-sphere overlaps (α = 0.60) and the firmware PID none (§15.1, V1 vs V2).

## 14. Item by item

### 14.1 (3.1) Per-motor CF2.1 actuation — `cf2.xml` (motor1–4), `crazyflie.py`, `Config.plant_actuation`

**Before.** The chaser was actuated by one ideal collective-thrust actuator and three torque
motors. Torque was instantaneous and limited to ±1 mN·m, which is about 4–9× below a CF2.

**Now.** Four rotor actuators at the CF2.1 motor positions (arm 46 mm):
* each with the 50 ms motor lag of Category 2;
* 0–0.12 N each (firmware `THRUST_MAX` of the CF2.1);
* yaw reaction torque `THRUST2TORQUE` × thrust.

Roll and pitch torque now comes from thrust *differences*, with the real lever arms, saturation
and lag. A wrench command is allocated by the inverse mixing matrix, followed by the firmware's
*capping*: if a motor would exceed 0.12 N, all four are lowered, sacrificing collective thrust
to keep the torque.

The NMPC's collective limit stays at 0.35 N (12.96 m/s²), against 0.48 N available. That leaves
**27 % of the thrust in reserve for attitude control**, and is why saturation stays rare: the
motors are at a limit in 1.8–2.0 % of inner-loop steps with the firmware PID, and 4–6 % with the
cascade.

**Result.** Docking at σ ≤ 0.5 is unchanged:
* 4.56 s vs 4.55 s;
* port error 2.8 cm;
* energy +20 %, because thrust differences waste collective thrust.

### 14.2 (3.2) Firmware PID inner loop — `crazyflie.CfPid`, `Config.attitude_ctrl = "cf_pid"`, `tau_rp = 0.15`

**Firmware structure reproduced.**
* Euler attitude errors (deg) pass through PI loops → body-rate setpoints (deg/s).
* The rate errors pass through PID loops (30 Hz D-term filter, int16 output clamp) → roll,
  pitch and yaw commands in PWM units.
* The legacy mixer `m = T ∓ r/2 ± p/2 ± y` and capping follow.
* With battery compensation the commands map linearly onto 0–0.12 N.
* Yaw is held at 0, as with a yaw-rate setpoint of 0.

**Identification** (`tools/identify_plant.py`):

| Inner loop on the per-motor plant | Step response | First-order fit |
|---|---|---|
| Firmware PID | t63 = 0.146 s; 6.4 % slow overshoot from the attitude integrator | least-squares τ = 0.148 s |
| SO(3) cascade | follows τ_rp by construction | 0.146 s at τ_rp = 0.15 |

`Config.tau_rp = 0.15`, so the NMPC model matches the loop that flies. With a mismatched
τ_rp = 0.10, success at σ = 0.5 drops from 9/10 to 8/10 (§15.7).

**Signs.**
* `tests/test_cat3.py` checks that a positive roll or pitch error produces a positive body
  torque.
* `cflib_setpoint` documents the firmware pitch-sign convention, which must be bench-checked
  with the props off (§17).

### 14.3 (3.3) Free-flying target with attitude — `scene_quad_target.xml`, `environment.QuadTarget`, `planner.set_target_attitude`

**Target model.** A second CF2.1 with the same actuation and firmware loop. Its distressed outer
loop:
* holds altitude (PID; kp 16, kd 7, ki 8);
* holds only weakly its horizontal velocity v_base: a_xy = k_v (v_base − v) + K v_base, with
  k_v = K.

Wind acts on it *physically*, through body and rotor drag. Its steady drift
v = v_base + K/(k_v + K) w therefore equals the Category-2 kinematic model (gain 0.5), with a
time constant of 1/(k_v + K) ≈ 1.5 s. Its attitude, sag and bounce are now real.

**Planner.**
* The port is body-fixed, p_port = p_T + R_T(−n_app d_port), and so is the docking axis,
  R_T n_app.
* R_T is the motion-capture attitude, held constant over the horizon.
* In the SOCP the cone axis is a Parameter. The apex enters through the precomputed n·apex, so
  the subproblem stays DPP.

**Success, cone and metrics** use the target's true body port and port velocity
(v_T + ω × r).

**Result.**
* Target tilt ≤ 2.5° at σ = 1; chaser–target tilt at capture 0.7–1.9°.
* Docking unchanged at σ = 0.1 (4.64 s). At σ = 0.5–1.0 the cone violation is *lower* than with
  the kinematic target (2.7° vs 7.9° at σ = 0.5). The physically drifting target is smoother.

### 14.4 (3.4) Downwash — `environment.downwash_wrench`, `Config.downwash*`

The model and its calibration are given in §13.3(1). Force at the port and in the simulation:

| Chaser | Force on the target at the port | Share of target weight |
|---|---|---|
| CF2-sized (scale 1.0) | 8 g | 30 % |
| Default (scale 0.5, the intended smaller chaser) | 4 g | 15 % |

Peak in the episodes: 0.040–0.050 N.

Neglected, with reasons:
* the target's wake on the chaser above it: nil;
* the ground effect of the target's top surface on the chaser: (r_prop / 4z)² ≈ 10⁻³;
* turbulence and unsteadiness of the wake.

The strength sweep (§15.4) is the key result.

### 14.5 (3.5) Latency and its compensation — `sim.py`, `sensing.DelayLine`, `Config.mocap_delay / cmd_delay / latency_comp`

**Timing model.**
* The ground-station estimator receives every 100 Hz frame (both poses, IMU telemetry)
  10 ms late.
* The command computed from it becomes active on board 80 ms after the measurement it used:
  70 ms solve deadline + 10 ms radio.
* The firmware loop keeps the previous setpoint until then.

**Compensation.** The 12-state x̂ is predicted over the whole latency, from the delayed frame
time to the moment the new command takes effect (90 ms in 9 exact-ZOH steps), using the commands
already sent. The target is predicted at constant velocity. The NMPC then plans from the state
at which its first input will actually act.

**The deadline is consistent with the measured timing.** Idle, one core, after the first solve:
* mean 42 ms, p95 57 ms, p99 62 ms, max 98 ms;
* 0.33 % of steps exceed 70 ms.

The first solve of an episode costs 170 ms (cold start). On hardware it happens while hovering,
before the approach. An overrun on hardware must apply the next input of the previous plan (F1
of §8). That belongs in the hardware interface (Category 4), not in the deterministic simulation.

### 14.6 (3.6) Motion-capture dropouts — `sensing.BurstDropout`, `Config.dropout_rate / dropout_burst`

Each body's frames are lost through a Gilbert–Elliott process (defaults 5 %, mean burst 50 ms).
The KF predicts through a gap. The chaser's IMU keeps updating velocity and disturbance, so its
position drifts slowly. A gap longer than 0.15 s (chaser) or 0.3 s (target) triggers the
supervisor.

### 14.7 (3.7) Geofence and safety supervisor — `planner.py`, `safety.py`, `Config.geofence / sup_*`

**Geofence.**
* Box constraints on every planned position: x ∈ [−3.5, 3.5], y ∈ [−2.5, 2.5], z ≤ 2.5 m, plus
  the floor z ≥ 0.2 m of Category 2.
* **Set the box to your arena minus 0.3 m.**
* The plan therefore never leaves the arena. An excursion beyond the fence + 0.3 m is classed
  unsafe. The largest seen in any episode was 0.03 m.

**Supervisor** (10 Hz, on estimates only). Modes: DOCK, ABORT, GIVE_UP, BLIND.

ABORT
* *Action:* fly to the abort point, 0.6 m above the port along the docking axis.
* *Planner:* Phase-0 objective, no cone. Obstacle, collision, floor and fence constraints stay
  active.
* *Retry:* after 1 s near the abort point with no trigger active.
* *Limit:* after 3 aborts, GIVE_UP: hold at the abort point; the operator lands.

BLIND
* *When:* the chaser's own position has been lost for more than 0.5 s.
* *Action:* level attitude, hover thrust from the disturbance estimate.
* *Exit:* when the fix returns, ABORT.

Triggers:

| Trigger | Fires when |
|---|---|
| `fence` | the chaser estimate is more than 0.1 m beyond the fence |
| `target_out` | the port is outside the fence: no docking outside the arena |
| `pos_stale` | the chaser fix is older than 0.15 s, or the target fix older than 0.3 s |
| `planner` | a planner fallback (no accepted SCP iterate) for 3 steps in a row |
| `closing` | within 0.5 m of the port, the approach speed along the axis exceeds 1 m/s |
| `contact` | the hull spheres are about to touch (α < 1) while the chaser is more than 0.1 m off the axis |
| `target` | the target tilt exceeds 30° or its speed exceeds 1.5 m/s: not dockable |

All supervisor events are logged (`meta["supervisor_events"]`, the runs.csv `abort_triggers`).

### 14.8 Plant-mismatch and stress options (tests only)

`Config.plant_mass_scale`, `plant_thrust_scale` and `target_fail_time` modify the plant only.
The controller keeps the nominal values.

## 15. Results (`results/journal/category3/`; 10 seeds per level)

### 15.1 The ladder: one element at a time, cumulative (`cat3_ladder/`, figure `ladder_outcomes.png`)

Docked / safe abort / timeout / unsafe; mean time to capture over docked episodes.

| Rung (adds) | Static σ 0.1 | Linear σ 0.1 | Static σ 0.5 | Static σ 1.0 |
|---|---|---|---|---|
| V0 Category 2 | 10/0/0/0, 4.55 s | 10/0/0/0, 4.58 s | 10/0/0/0, 5.41 s | 10/0/0/0, 7.29 s |
| V1 + motors (cascade) | 10/0/0/0, 4.56 | 10/0/0/0, 4.57 | 10/0/0/0, 5.38 | 7/0/0/**3**, 8.61 (α ≥ 0.60) |
| V2 + firmware PID | 10/0/0/0, 4.61 | 10/0/0/0, 4.63 | 10/0/0/0, 5.93 | 10/0/0/0, 9.05 |
| V3 + quad target, body port | 10/0/0/0, 4.64 | 10/0/0/0, 4.67 | 10/0/0/0, 6.21 | 10/0/0/0, 7.04 |
| V4 + downwash (½-weight chaser) | 10/0/0/0, 4.49 | 10/0/0/0, 4.53 | 10/0/0/0, 5.75 | 9/0/0/**1**, 8.92 (α = 0.99) |
| V5 + latency (compensated) | 10/0/0/0, 4.58 | 10/0/0/0, 4.64 | 10/0/0/0, 7.53 | 7/0/0/**3**, 9.78 (α ≥ 0.95) |
| V6 + dropouts | 10/0/0/0, 4.62 | 10/0/0/0, 4.64 | 10/0/0/0, 8.70 | 7/0/1/**2**, 8.09 (α ≥ 0.94) |
| **V7 + geofence, supervisor (= default)** | **10/0/0/0, 4.94** | **10/0/0/0, 4.96** | **9/1/0/0, 8.62** | **4/5/1/0, 11.6** |

Every unsafe event here is a hull-*sphere* overlap with no contact. The cone violation (peak, in
DOCK mode) rises from 0° (all rungs at σ = 0.1) to 15.8° at σ = 0.5 with latency and dropouts.

**Reading the ladder.**
* At σ ≤ 0.5 no element costs a dock.
* At σ = 1 the realistic elements (latency, dropouts) produce near-misses.
* The supervisor converts all of them into safe aborts. Of the 10 episodes at σ = 0.5–1 in
  which it aborted, 8 are `target_out` (the target drifted out of the 7 × 5 m arena, and the
  chaser correctly refused to follow it) and 2 are `pos_stale`.

The single abort at σ = 0.1 (seed 8, static and linear) is a 0.25 s motion-capture gap. The
chaser retreated, retried, and docked at 8.0 s.

**Each element alone on the Category-2 code** (`cat3_only/`, `only_outcomes.png`):
* motors (cascade): unsafe at σ = 1 (3/10, sphere overlaps);
* firmware PID: 10/10 at every level;
* quad target: 10/10 everywhere;
* latency: at σ = 1, 7 clean docks, 1 dock with a sphere overlap, 2 timeouts;
* dropouts: 10/10 docks, 1 of them with a sphere overlap at σ = 1;
* supervisor + fence on the Category-2 plant: 9/10 at σ = 0.5, 3/10 at σ = 1. The remainder are
  safe aborts; 1 overlap occurred with the kinematic target.

### 15.2 Paper experiments on the default stack (`cases/`, `cone/`, `wind/`, `wind_comparison.png`)

* **Cases:** in the §13.1 table.
* **Cone sweep.** 10/10 at 10/20/30/40°, all at 4.9 s. Peak violation 7.5° at 10° (Category 2:
  4.4°), 3.3° at 20°, 0° at 30–40°.
* **Wind (static):**

| σ (m/s) | 0.1 | 0.3 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| docked | 10 | 10 | 9 | 4 | 1 | 0 |
| safe abort | 0 | 0 | 1 | 5 | 8 | 7 |
| timeout | 0 | 0 | 0 | 1 | 0 | 1 |
| unsafe (sphere overlap, no contact) | 0 | 0 | 0 | 0 | 1 | 2 |
| time to capture (s) | 4.94 | 5.00 | 8.62 | 11.6 | 4.9 | — |

Category 2 docked 10/10 up to σ = 1 and 7/10 at σ = 1.5–2. The difference is the realistic
elements plus the arena. The comparison figure overlays both. **Docking with gusts above
~0.5 m/s is outside the safe envelope of the method on this hardware.** Indoor flight (σ ≤ 0.3)
is inside it.

### 15.3 Category 2 vs Category 3 attribution at σ = 1.0

Rows from §15.1. Causes, in order of effect:

| Element | Effect at σ = 1.0 | Settled by |
|---|---|---|
| Arena (`target_out`) | the target leaves the arena | supervisor |
| Latency | 3 near-misses (with compensation) | supervisor |
| Dropouts | 2 near-misses | supervisor |
| SO(3) cascade on the motor plant | 3 near-misses | firmware PID: none |
| Downwash | 1 near-miss | — |

### 15.4 Downwash strength = chaser size (`downwash/`; full stack)

| Chaser thrust / CF2 thrust | 0 | 0.25 | **0.5** | 0.75 | 1.0 (equal CF2s) |
|---|---|---|---|---|---|
| σ = 0.1: docked / unsafe | 10 / 0 | 10 / 0 | **10 / 0** | 5 / 2 | **1 / 8** |
| σ = 0.5: docked / unsafe | 10 / 0 | 10 / 0 | **9 / 0** | 3 / 5 | **0 / 9** |
| peak force on the target | 0 | 0.02 N | 0.04 N | 0.075 N | 0.105 N |
| peak target tilt | 0.4° | 0.9° | 2.4° | 4.8° | 8.1° |

**Outlier.** In one episode (0.25, σ = 0.5, seed 7) the obstacle margin was breached by 6 cm:
minimum distance 0.539 m against a 0.6 m constraint. The hull stayed 3.9 cm clear. This is
tracking error under latency in gusts; it is the largest margin breach in Category 3.

### 15.5 Latency (`latency/`; full stack, σ = 0.5)

| Command delay (ms) | 0 | 40 | **80** | 120 | 160 |
|---|---|---|---|---|---|
| with compensation: docked / unsafe | 10 / 0 | 10 / 0 | **9 / 0** | 8 / 1 | 4 / 1 |
| without compensation: docked / unsafe | 10 / 0 | 10 / 0 | 3 / 2 | 0 / 6 | 0 / 3 |

**The prediction over the latency is mandatory** above ~50 ms. With it, the method tolerates
120 ms; without it, 80 ms already fails. Without compensation the energy rises from 34 to 125
(at 80 ms) and to 408 (at 120 ms): the chaser oscillates.

### 15.6 Dropouts (`dropout/`; full stack, σ = 0.5)

| Loss rate, burst | 0 | 5 %, 50 ms | 10 %, 50 ms | 20 %, 50 ms | 5 %, 200 ms | 10 %, 400 ms |
|---|---|---|---|---|---|---|
| docked / safe abort / unsafe | 8/2/0 | 9/1/0 | 9/1/0 | 9/1/0 | 6/3/1 | 5/5/0 |
| aborts / give-ups | 3 / 0 | 3 / 0 | 5 / 0 | 7 / 0 | 16 / 1 | 33 / 5 |

Short gaps do not matter: the IMU-aided KF bridges them. Long outages (200–400 ms bursts) halve
the docking rate through aborts and give-ups, but stay safe except for 1 sphere overlap.

The 0 %-loss column has 2 safe aborts against 1 at 5 %. This is chance: the dropout draws change
the trajectory, and the aborts are `target_out`.

### 15.7 Model mismatch (`mismatch/`; full stack, σ = 0.5; the controller assumes the nominal CF2)

| Mismatch | Nominal | Mass +10 % | **Mass +20 %** | Thrust −10 % | τ_rp 0.10 | τ_rp 0.20 | No drag model |
|---|---|---|---|---|---|---|---|
| docked / safe abort / unsafe | 9/1/0 | 8/2/0 | **7/0/3** | 9/1/0 | 8/2/0 | 9/1/0 | 9/1/0 |
| motors saturated | 1.8 % | 3.6 % | 8.0 % | 4.4 % | 2.9 % | 2.3 % | 2.0 % |

The disturbance estimate absorbs up to +10 % mass and −10 % thrust. **+20 % mass is unsafe:**
3 sphere overlaps down to α = 0.54, and an 8 % motor-saturation rate. A docking mechanism that
adds 5 g to a 27 g chaser is exactly that case. **Weigh the flying vehicle and set the mass**
(§17).

### 15.8 Stress tests: is the supervisor worth it? (`stress/`; full stack, σ = 0.1)

| Scenario | Supervisor | Docked / safe abort / unsafe | Notes |
|---|---|---|---|
| Target loses power at 3 s (falls to the floor) | on | 10/0/0, 8.8 s | aborts on `target` (speed > 1.5 m/s) while it falls; re-approaches once it is at rest on the floor |
| Same | off | 10/0/0, 5.5 s | chases the falling target down to 0.24 m |
| Motion-capture outages, 10 % × 0.4 s | on | 8/2/0, 8.9 s | 25 aborts (`pos_stale`; `pos_lost` → blind hover), 2 give-ups |
| Outages, 20 % × 0.6 s | on | 3/7/0, 8.7 s | 47 aborts, 7 give-ups |
| Same | off | 9/0/**1**, 5.7 s | peak cone violation 43°, 1 sphere overlap (α = 0.98) |

**Verdict.** The supervisor trades docking rate and time for safety, as intended. With
motion capture this broken (20 % of frames, in 0.6 s bursts), it docks 3/10 and gives up
safely in the rest. Without it, the chaser docks 9/10 but flies blind into a 43° cone violation
and a near-miss. In every stress test with the supervisor on, nothing unsafe happened. Without
it, the chaser also descends after a falling target.

Give-up is final: a lost-position (BLIND) episode after a give-up returns to GIVE_UP, never to a
retry. An earlier version re-entered ABORT and then DOCK; that was found while checking these
numbers and fixed before they were produced.

## 16. What failed, and exactly which element caused it

**F1 — Downwash with a chaser of the target's size (`downwash_chaser_scale = 1.0`)**
* *Result:* docking fails under latency. 1/10 docked at σ = 0.1 (8 unsafe); 0/10 at σ = 0.5
  (9 unsafe).
* *Where exactly:* without latency it still docks (3/3, slowly), and latency without downwash
  docks. Only the **combination** of an 8 g wake with the 90 ms loop latency fails.
* *Mechanism:* the wake makes the target sag up to 12 cm and bounce at ±0.3 m/s. The relative
  speed never stays under ε_v = 0.15 m/s for 0.5 s.
* *Remedies tried, both failed:*
  * a faster target filter (q_a = 1, 5): 0/4 each;
  * a pre-dock hold at the standoff: 0/4. The target bounces even there, so the chaser never
    settles. The code was removed.
* *Adopted:* the scenario of a smaller chaser, at half the target's weight (`downwash_chaser_scale
  = 0.5`). The threshold is between 0.5 (works) and 0.75 (5/10).

**F2 — SO(3) cascade on the per-motor plant at σ = 1**
* *Result:* 3/10 sphere overlaps, α down to 0.60, with the target sinking to 0.3 m.
* *Not a problem in the default:* the firmware PID that replaces it has none.
* *Status:* the cascade is kept only as an option, e.g. for custom firmware.

**F3 — Latency without compensation**
* *Result:* at 80 ms, 3/10 docked with 2 unsafe; at 120 ms, 0/10 with 6 unsafe.
* *Fix:* the prediction over the latency (§14.5) is part of the default.

**F4 — First supervisor design: two triggers removed**
* *"Outside the cone within 0.5 m":* at σ ≥ 0.5 it aborted far from any contact. In the episodes
  where it fired, the minimum chaser–target separation was α ≥ 1.08: no near-miss. The trigger cost
  docks without preventing anything. **Replaced** by the `contact` trigger: hulls about to touch while off-axis.
* *Fence on the chaser estimate:* overshoots of a few centimetres at the fence counted. **Fixed**
  with a 0.1 m tolerance and the `target_out` trigger, which refuses to dock outside the arena.

**F5 — Plant mass +20 % unaccounted** (§15.7)
* Unsafe in 3/10. This is a procedure requirement, not a code change (§17).

**F6 — Wind above σ ≈ 0.5 m/s with the realistic elements**
* Success falls to 4/10 at σ = 1, through safe aborts.
* This is not a failed element; it is the honest envelope. The Category 2 numbers above σ = 0.5
  hold only for the idealised plant without an arena.

## 17. Hardware checklist (before the first docking flight)

1. **Weigh the chaser with the docking mechanism, battery and markers.** Set the mass in
   `cf2.xml` (and the target's in `target_cf2_quad.xml`), then re-run
   `tools/identify_plant.py` and the cases sweep. The mismatch limit is +10 %; +20 % is unsafe
   (F5).
2. **Identify τ_rp of the flashed firmware.** Log `stabilizer.roll` against the setpoint for 5°
   steps; least-squares first-order fit → `Config.tau_rp`. The simulation value 0.148 s assumes
   default gains and a 50 ms motor lag.
3. **Sign check, props off.** Send +5° pitch through `cflib_setpoint`: the *rear* motors must
   speed up (nose down, thrust towards +x). Then roll: the left (+y) motors. Fix `pitch_sign`
   before anything flies.
4. **Measure the latency** (motion capture → PC, PC → vehicle) and set `mocap_delay` and
   `cmd_delay`. Never fly with `latency_comp = False`.
5. **Solve deadline.** Warm up the solver while hovering (the first solve costs 170 ms). In the
   flight interface, send the previous plan's next input if a solve misses its deadline (planner
   fallback F1).
6. **Geofence = your arena minus 0.3 m**, supervisor on. Test every trigger by hand (occlude the
   markers, carry the target out of the fence) with the chaser hovering high.
7. **Chaser ≤ ½ the target's weight**, or do not dock from above (F1). Fly the chaser over a
   hovering target at 0.6 m, then at 0.4 m, before the first descent, and log the target's sag.
8. **Wind:** indoor air only (σ ≤ 0.3 m/s). No fans.
9. **Staging:** first a static target on a stand (`target_model = "kinematic"` is the matching
   simulation), then a hovering target, then the linear case.
10. **Emergency stop** on a key (cflib `send_stop_setpoint`), independent of the supervisor. On
    GIVE_UP or a long BLIND, land.

## 18. Additional features added in Category 3 (beyond the requested items)

* **Geofence** as planner constraints. **Supervisor** with abort-to-standoff, retry, give-up and
  blind hover, and its stress tests (target power loss, long outages).
* `crazyflie.cflib_setpoint`: the NMPC input → the radio setpoint (deg, deg, deg/s, thrust units)
  for battery-compensated firmware.
* **Outcome classes and safety metrics** (`metrics.py`):
  * docked / safe abort / timeout / unsafe;
  * physical contact vs. hull-sphere overlap;
  * geofence excess;
  * motor saturation;
  * downwash force;
  * target tilt;
  * chaser–target tilt at capture;
  * longest motion-capture gap.
* **Robustness sweeps** for latency, dropouts, downwash strength and plant mismatch
  (`run_experiments.py --sweep latency | dropout | downwash | mismatch | stress | cat3_ladder |
  cat3_only`).
* Labelled sweep levels.
* `--set` / `--preset` in `run_case.py`.
* `tools/plot_outcomes.py` (the outcome figures).
* `tools/identify_plant.py`: the least-squares τ_rp for every inner loop.
* **Presets.** `CAT2_METHODS` (bit-for-bit Category 2) and `LEGACY_METHODS` (Category-1
  methods); the Category-2 code itself is commit `e726080`.
* 8 new tests (17 in total): allocation and capping, firmware-PID torque signs, setpoint
  conversion, downwash calibration and geometry, delay line, dropout statistics, the supervisor
  state machine, the attitude-aware port and DPP, and Category-2 reproduction.
* Plot 10 per episode (`10_real_world.png`): target attitude, downwash force, motion-capture gaps
  and supervisor mode.
* The viewer cone tilts with the target.

## 19. What remains (Category 4 candidates)

* **Downwash-aware planning**, so that equal-size vehicles can dock (F1). Options:
  * predict the wake force on the target and the target's sag in the target model;
  * approach along a tilted axis or from the side;
  * a slower final descent that lets the target's altitude loop settle.
* **Flight interface** (ROS 2 / cflib): deadline handling, warm start, the supervisor's land
  command, logging.
* **Higher wind envelope:** gust preview or a disturbance model over the horizon (d is constant
  now); waiting at the standoff for a lull before Phase 1.
* **Mechanical capture:** latch model, contact forces, the tolerance of the 2–4° chaser–target
  tilt at capture.
* **Relative sensing** without motion capture; battery-voltage effects on the thrust map.
* **Hardware validation** of the downwash model and of τ_rp.

## 20. Reproducing Part III

```bash
cd simulation
python -m pytest tests                                   # 17 tests
python tools/identify_plant.py                           # drag, motor lag, tau_rp per inner loop
O=../results/journal/category3
for s in cat3_ladder cat3_only cases cone wind downwash latency dropout mismatch stress; do
  python run_experiments.py --sweep $s --trials 10 --out $O
done
python tools/plot_outcomes.py $O/cat3_ladder --out $O/ladder_outcomes.png
python tools/plot_outcomes.py $O/cat3_only   --out $O/only_outcomes.png
python tools/compare_sweeps.py ../results/journal/category2/wind $O/wind \
  --labels "Category 2 (ideal plant, no arena)" "Category 3 (full stack, 7x5 m arena)" --out $O/wind_comparison.png
python run_case.py --case static --set dropout_rate=0.2 dropout_burst=60.0     # supervisor in action
python run_case.py --case static --set target_fail_time=3.0 --viewer          # target power loss
python run_case.py --case static --set downwash_chaser_scale=1.0              # F1 (equal-size pair)
```

About 25 minutes on 11 cores. The idle timing in §14.5 is from `run_episode` on one core
(`OMP_NUM_THREADS=1`), 3 seeds × 2 cases.


---

# Part IV — Category 4: essential updates (4a) and what makes the work excellent (4b)

**Scope.** These are the two lists of the first review report:
* **4a (required):** whatever the work cannot do without;
* **4b (would make it excellent):** whatever makes it stand out in the journal.

Most items on both lists were already done in Categories 1–3; §21.3 audits each one. This part
implements the rest, adds what proved essential while doing so, and reports the results.

**Decision rule** (unchanged from Category 3):
* A change stays in the default only if docking still works well with it.
* A failure is reported with the exact change that caused it (§24).
* Every change is a `Config` switch. `config.CAT3_METHODS` turns all of them off and reproduces
  Category 3 bit-for-bit (test `test_cat3_preset_reproduces_category3`; identical trajectory
  hashes).

**Evidence.**
* 650 seeded Monte-Carlo episodes in `results/journal/category4/` (10 seeds per level), plus
  600 in the controller comparison (20 seeds per cell, §23.3b).
* 70 software-in-the-loop flights of the real-time runner.
* All metrics on ground truth, with the outcome classes of Part III.
* Physical contacts in the 650 episodes: **none with SCP-NMPC**. One each with the PID and LQR
  baselines, at σ = 0.5. In the 600-episode comparison: none with SCP-NMPC, 3 each with PID and LQR.

## 21. Summary

### 21.1 Headline (10 seeds per condition, σ in m/s)

| | Category 3 default | **Category 4 default** |
|---|---|---|
| Static, σ = 0.1: docked, time | 10/10, 4.94 ± 1.02 s | **10/10, 5.13 ± 1.03 s** |
| Linear, σ = 0.1: docked, time | 10/10, 4.96 ± 1.02 s | **10/10, 5.21 ± 1.06 s** |
| Port error / relative speed at capture | 2.7 cm / 0.062 m/s | 3.7 cm / 0.057 m/s |
| Gusts σ = 0.5 / 1.0 / 1.5 / 2.0: docked | 9 / 4 / 1 / 0 | **10 / 5 / 6 / 2** |
| Gusts σ ≤ 2.0: unsafe episodes | 3 (of 60) | **0** (of 60) |
| Chaser at 90° yaw (yaw never corrected) | crashes into the fence (yaw-frame bug, §22.1) | **10/10 docked** |
| ¾-size chaser, σ 0.1 / 0.5 | 5 docked, 2 unsafe / 2 docked, 5 unsafe | **9 docked, 0 unsafe / 9 docked, 0 unsafe** |
| Equal-size chaser (σ 0.1 / 0.5): unsafe | 9 / 8 | **0 / 0** (but only 2 / 4 dock: G3) |
| Circling target (0.3 m/s): docked | 1/10 | **9/10** |
| Weaving target: docked | 9/10 | **10/10** |
| Keyed latch, target turning 10°/s: yaw error at capture | not modelled (101°) | **6.5°** (tolerance 10°) |
| Runs on hardware | no | real-time runner with cflib / Crazyswarm2 links; SIL-tested |

**What the table says.**
* The Category-4 default is the Category-3 stack plus three changes: yaw-rate setpoints in the
  firmware's yaw frame, the target's cooperative downwash feed-forward, and the flight runner.
* It docks in every indoor condition. In wind it docks more often, and it has no unsafe episode
  at any gust level up to 2 m/s.
* The cost is 1 cm of port error (3.7 cm, inside the 5 cm tolerance) and 0.2 s of docking time
  at σ = 0.1.
* SCP-NMPC is the only controller with no unsafe episode on the baseline grid (§23.3) and in
  the 600-episode head-to-head comparison (§23.3b), where it docks 103/120 against PID's 106/120
  with 14 unsafe.

### 21.2 Verdicts

| # | Change | Verdict | Default |
|---|---|---|---|
| 4.1 | Yaw: tilt converted into the firmware's yaw frame; yaw commanded as a rate | **Essential.** Without it a vehicle at 90° yaw is unsafe 10/10 | on |
| 4.2 | Real-time budget per NMPC step | **Essential for flight.** SIL deadline misses 35–57 % → 1 % | on in the runner (0.8 × deadline); off in Monte-Carlo |
| 4.3 | Plant / ground-station split | **Kept**: bit-for-bit neutral | — |
| 4.4 | Flight runner: asynchronous solve, fixed deadline, fallback, misses → supervisor; SIL, cflib and Crazyswarm2 links | **Kept.** SIL: 0 unsafe in 70 real-time flights. Hardware links untested | — |
| 4.5 | Video recording | **Kept** | — |
| 4.6a | Manoeuvring target (circle, weave) | **Kept** as scenarios | off (drift) |
| 4.6b | CA predictor | **Not adopted**: 0/40 docked (G1) | off |
| 4.6c | IMM (CV + CA) predictor | **Not adopted**: never better than CV (G2) | off |
| 4.7 | Baselines: PID, LQR, linear MPC, RTI | **Kept** as comparisons | — |
| 4.8 | Cooperative downwash feed-forward | **Kept**: removes every downwash-caused unsafe event; robust to ±30 % model error | on |
| 4.9 | Yaw alignment for a keyed latch | **Kept** as an option: 10/10 with ≤ 6.5° error | off (symmetric port) |
| 4.10 | `requirements.txt`, `pytest.ini`, 13 tests | **Kept** | — |

### 21.3 Audit of the original 4a / 4b lists (first review report)

| List | Item | Status | Where |
|---|---|---|---|
| 4a | Fix 2.1 (discretisation) | done, Category 2 | §7.1 |
| 4a | Fix 1.1 (collision constraint) | done, Category 1 | §1.1 |
| 4a | Fix 1.6–1.8 (wind, wind on target, thrust limit) | done, Category 1 | §1.6–1.8 |
| 4a | Fix 1.2 / 1.5 (weights, Case-2 settings) | done, Category 1 | §1.2, §1.5 |
| 4a | Fix 1.12 / 1.13 (ground truth, relative velocity) | done, Category 1 | §1.12, §1.13 |
| 4a | Fix 2.8 (target lookup bug) | done, Category 1 | §1.14 |
| 4a | Monte-Carlo runner, headless, metrics and solve time | done, Category 1 | `run_experiments.py`, §1.9–1.10 |
| 4a | Merge the duplicated S / L scripts into one module + config | done, Category 1 | `docking/` |
| 4a | `requirements.txt` | **done now** | §22.10 |
| 4a | Unit tests: finite-difference Jacobians, discretisation | done, Category 2 | `tests/test_model.py` |
| 4b | Parametrised CVXPY problem | done, Category 1 | §1.10 |
| 4b | acados SQP-RTI comparison | **done now as RTI on the same solver** (one SCP iteration per step); acados itself not added (it would compare two solvers as well as two methods) | §22.7, §23.3 |
| 4b | Proper trust region (SCvx) | done, Categories 1–2 | §1.11, §7.3 |
| 4b | Asynchronous solve with latency compensation | compensation: Category 3; **asynchronous solve: now** | §14.5, §22.4 |
| 4b | Port / cone following the target's attitude | done, Category 3 | §14.3 |
| 4b | Yaw alignment | **done now** | §22.9 |
| 4b | Downwash model | done, Category 3; **feed-forward now** | §14.4, §22.8 |
| 4b | CA / IMM target predictor | **done now; not adopted** | §22.6, G1–G2 |
| 4b | Terminal set | done, Category 2 (option) | §7.9 |
| 4b | Baselines (PID, LQR, linear MPC) | **done now** | §22.7 |
| 4b | Video recording | **done** (this category) | §22.5 |
| 4b | Path to hardware via Crazyswarm2 | **done now** (untested on hardware) | §22.4, §25 |
| new | Firmware yaw frame (found here) | **done now** | §22.1 |
| new | Deadline misses → supervisor (found here) | **done now** | §22.4, G4 |

## 22. Item by item

### 22.1 (4.1) Yaw: firmware frame and yaw-rate setpoints — `ground_station.tilt_to_firmware`, `Config.yaw_mode / yaw_frame_comp`

**Problem (found in this category; it would have crashed the first flight).**
* The NMPC's input (φ, θ) describes the thrust direction in the **world** frame at zero yaw:
  b3 = Ry(θ) Rx(φ) e3.
* The Crazyflie firmware reads roll and pitch as ZYX Euler angles **in its own yaw frame**:
  b3 = Rz(ψ) Ry(θ_fw) Rx(φ_fw) e3.
* The two agree only at ψ = 0. In Categories 1–3 the simulated firmware held yaw at exactly 0,
  so the mismatch never showed.
* On hardware the yaw is whatever it was at take-off (cflib `send_setpoint` takes a yaw
  *rate*). At ψ = 90° roll and pitch swap; at 180° they reverse.

**Fix.**
* (φ_fw, θ_fw) = tilt(Rz(−ψ̂) b3(φ, θ)), exact for any yaw. ψ̂ is the chaser's yaw from
  motion capture.
* Yaw is commanded as a rate, as cflib and Crazyswarm2 fly it: ψ̇ = k_ψ wrap(ψ_d − ψ̂),
  k_ψ = 1.5 s⁻¹, at most 1 rad/s.
* `cflib_setpoint(u, mass, yaw, yawrate)` applies the same conversion.
* The simulated firmware now runs yaw in rate mode (the yaw attitude PID is bypassed), as on
  the vehicle.

`yaw_mode = "hold0"` (preset `CAT3_METHODS`) restores the Category-3 behaviour.

### 22.2 (4.2) Real-time budget of a solve — `Config.scp_time_budget`

* An SCP iteration is not started when it would end after the budget. The best accepted
  iterate is applied (`PlanInfo.status = "budget"`).
* In the Monte-Carlo runs the budget is off (`None`), so the numbers stay reproducible.
* The flight runner sets it to 0.8 × the deadline (§22.4).

### 22.3 (4.3) The plant / ground-station split — `plant.py`, `ground_station.py`, `sim.py`

* `sim.py` was one 300-line loop mixing the world and the controller.
* It is now two classes plus a 100-line loop:
  * `Plant`: both vehicles, wind, downwash, sensors, the chaser's firmware. That is, what the
    world and the vehicle provide.
  * `GroundStation`: the filters, latency prediction, supervisor, NMPC and setpoint. That is,
    exactly the code that runs on the PC in an experiment.
* The interface between them is the hardware interface:
  * **in:** a 100 Hz frame of motion capture plus on-board telemetry;
  * **out:** a firmware setpoint (roll, pitch, thrust, yaw rate).
* The split is bit-for-bit neutral: with `--preset cat3` the code reproduces
  `results/journal/category3` exactly (test `test_cat3_preset_reproduces_category3`; identical
  trajectory hashes for 4 episodes).

### 22.4 (4.4) Path to hardware: the flight runner — `flight/`

See §25 for what "path to hardware" means.

**Runner.** `flight/runner.py` drives the *same* `GroundStation` with wall-clock time.
* **Asynchronous solve.** At every 10 Hz tick the solve starts in a worker thread. The main
  thread keeps receiving frames and re-sending the active setpoint, at least every 20 ms, as
  the firmware watchdog requires.
* **Fixed deadline.** At tick + 70 ms the runner sends either the new input or, if the solve is
  late, the fallback (the next input of the previous plan, planner fallback F1).
  * A solve that finishes early is held until the deadline. The command therefore always
    reaches the vehicle at tick + deadline + radio = tick + `cmd_delay`.
  * That is exactly the latency the ground station predicts over. With a variable send time
    the prediction would be wrong by the jitter.
* **Misses go to the supervisor.** A missed deadline counts as a planner fallback, so three
  misses in a row trigger an abort.
  * This hook was added after the first SIL test. With a 30 ms deadline and no hook, 181 of 200
    deadlines were missed. The chaser then flew on stale plans and timed out after a near-miss:
    the hull spheres overlapped, α = 0.83.
* **Estimator consistency.** Frames that arrive during a solve are applied after it, so the
  estimator never changes under the solver.
* **Safety outside the supervisor.**
  * high-level take-off and go-to the start point before handing over;
  * high-level land on GIVE_UP, on a long BLIND, at the end, or on an exception;
  * Ctrl-C is the emergency stop (motors off).

**Links** (same API; only the link changes from simulation to hardware):
* `sim_link.SimLink`: the simulated `Plant` stepped to the wall clock (software-in-the-loop),
  with the motion-capture delay line and the radio latency.
* `cflib_link.CflibLink`:
  * Crazyradio and cflib, plus a motion-capture client (`motioncapture`: Vicon, OptiTrack,
    Qualisys, VRPN);
  * extpose streamed to both vehicles;
  * the accelerometer logged at 100 Hz;
  * frames assembled exactly as `Plant.frame()` (lost body > 15 ms → lost frame).
* `ros2_link.Ros2Link`: Crazyswarm2 (`/poses`, `cmd_vel_legacy`, the take-off / go_to / land /
  emergency services).

**The cflib and ROS 2 links are untested.** There are no vehicles, and cflib and ROS 2 are not
installed in this environment. They are written against the documented APIs. The SIL link is
tested (§23.8).

### 22.5 (4.5) Video — `viz.VideoRecorder`, `run_case.py --video`

* Offscreen MuJoCo rendering of the same overlays as the viewer, encoded to MP4 with ffmpeg.
* Options: follow or wide camera; slow motion; the last frame held for 1.5 s.

### 22.6 (4.6) Manoeuvring target and its prediction — `environment.QuadTarget.reference`, `prediction.py`, `planner.target_prediction`

**Target.** A third scenario next to the drifting (distressed) target: a healthy target that
flies with its own PD (k_p 4, k_d 3) on a reference.
* `circle`: radius 0.5 m at 0.3 m/s (0.18 m/s² centripetal).
* `weave`: Case-2 drift plus ±0.5 m S-turns at 0.3 m/s peak.

**Predictors** (100 Hz, position only):
* CV: the existing filter.
* CA: constant acceleration with white jerk.
* IMM: interacting multiple model, mixing CV and CA (Blom & Bar-Shalom).

**Planner.**
* With [p, v, a] it extrapolates the target with an acceleration that decays over
  `target_acc_horizon` = 1 s: a manoeuvre is not held for the whole 2.5 s horizon.
* The velocity reference becomes per stage, as a new DPP parameter (`v_Tk`). The CV problem is
  unchanged.

### 22.7 (4.7) Baselines — `baselines.py`, `run_case.py --controller`

All run on the same plant, estimator, latency prediction and supervisor.

| | What | Rate |
|---|---|---|
| SCP-NMPC | this work (4 SCP iterations) | 10 Hz |
| RTI | the same subproblem, one SCP iteration per step (real-time iteration) | 10 Hz |
| Linear MPC | the same subproblem, dynamics linearised once about the hover / wind trim, one solve, no trust region | 10 Hz |
| LQR | infinite-horizon LQR on the hover-linearised NMPC model, position error saturated at 0.6 m | 50 Hz |
| PID | Crazyflie structure: position P → velocity PI → acceleration → attitude; 1 m/s cruise, 0.3 m/s final approach, integrator reset at the phase switch | 50 Hz |

**Guidance for PID and LQR.** They cannot handle constraints online, so they follow hand-made
guidance:
* the standoff point, then the port;
* via a waypoint beside the obstacle when the straight line is blocked.

The PID's final-approach cap and integrator reset were added after a first run in which every
PID dock overshot the port (hull overlap). The comparison is meant to be fair to the baselines.

### 22.8 (4.8) Cooperative downwash feed-forward — `Config.downwash_ff`, `QuadTarget.outer`

* In a docking experiment both vehicles are ours, and the ground station knows the chaser's
  position, attitude and commanded thrust.
* The target therefore feeds forward the wake force the model predicts: a_ff = −F_dw / m_T.
  * The prediction uses the chaser's *commanded* thrust, not the true rotor force.
  * The gain `downwash_ff_gain` tests a wrong wake model.
* On hardware this is the acceleration feed-forward of Crazyswarm2's `cmd_full_state`
  (Mellinger or PID controller).

### 22.9 (4.9) Yaw alignment for a keyed latch — `Config.yaw_align`, `eps_yaw_deg`

* With `yaw_align` the chaser's yaw set-point is the target's measured yaw plus
  `yaw_offset_deg`.
* Phase 1 starts only when the yaw error is below 15°.
* Capture also requires |yaw error| ≤ 10° (`eps_yaw_deg`), as a keyed latch would.
* The target can hold a heading (`target_yaw0_deg`) or turn (`target_yaw_rate_deg`).
* Off by default: the port of the current design is rotationally symmetric.

### 22.10 (4.0) Engineering — `requirements.txt`, `pytest.ini`, tests

* Pinned versions that produced every published number.
* A `pytest.ini` so that `python -m pytest` works even with a user-site pytest plugin installed.
  A dash plugin broke collection on the review machine.
* 13 new tests (30 in total):
  * the yaw-frame identity at 4 yaws;
  * `cflib_setpoint` with yaw;
  * the firmware yaw-rate mode;
  * the command timeline and deadline fallback;
  * the CA / IMM filters;
  * the acceleration prediction and DPP;
  * the time budget;
  * the baselines;
  * Category-3 reproduction;
  * a full SIL flight of the runner.

## 23. Results (`results/journal/category4/`; 10 seeds per level)

Outcome columns: docked / safe abort / timeout / unsafe. Times are means over docked
episodes. NMPC wall times from these runs are not quoted: the campaign shared the machine with
unrelated jobs (load average ≈ 15 on 12 cores). The idle timing of Part III (§14.5: 42 ms mean,
p99 62 ms) still applies; the Category-4 changes add no work to the solve.

### 23.1 Paper experiments on the default stack (`cases/`, `wind/`, figure `wind_comparison.png`)

| Static, σ [m/s] | 0.1 | 0.3 | 0.5 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| Category 3 (outcomes) | 10/0/0/0 | 10/0/0/0 | 9/1/0/0 | 4/5/1/0 | 1/8/0/1 | 0/7/1/2 |
| **Category 4** (outcomes) | **10/0/0/0** | **10/0/0/0** | **10/0/0/0** | **5/4/1/0** | **6/4/0/0** | **2/7/1/0** |
| Category 4: time to dock [s] | 5.13 | 5.39 | 7.85 | 11.8 | 10.4 | 12.6 |
| Category 4: port error [cm] | 3.7 | 3.8 | 3.5 | 3.2 | 3.2 | 3.5 |

* Case 2 (linear): 10/10, 5.21 ± 1.06 s, 3.7 cm.
* Cone violation: 0° up to σ = 0.3.
* Minimum obstacle distance 0.600–0.603 m (the constraint is 0.6 m).
* The gain in wind comes from the downwash feed-forward (§23.5). With the target's sag
  removed, the port stops bouncing during the final descent.

### 23.2 Yaw frame (`yaw_frame/`; static, σ = 0.1; yaw never corrected, k_ψ = 0)

| Chaser yaw | converted (4.1) | not converted (Category 3 code on hardware) |
|---|---|---|
| 0° | 10/0/0/0, 5.13 s | 10/0/0/0, 5.14 s |
| 30° | 10/0/0/0, 5.14 s | 10/0/0/0, 5.17 s, energy 31 vs 23 |
| 90° | **10/0/0/0, 5.05 s** | **0/0/0/10**: every episode leaves the fence by 2.3 m; energy 336 |

At 90° the unconverted roll and pitch act on the wrong axes. The NMPC fights its own commands
until the supervisor aborts. A Crazyflie that takes off facing along the y axis would have done
exactly this.

### 23.3 Baselines (`baselines/`, figure `baselines_outcomes.png`)

| Controller | Static σ 0.1 | Linear σ 0.1 | Static σ 0.5 | Time σ 0.1 [s] | Port error [cm] | Energy | Min. obstacle [m] |
|---|---|---|---|---|---|---|---|
| **SCP-NMPC** | **10/0/0/0** | **10/0/0/0** | **10/0/0/0** | 5.1 | 3.7 | 22.8 | 0.603 |
| RTI (1 SCP iteration) | 9/1/0/0 | 4/6/0/0 | 4/4/2/0 | 10.1 | 3.9 | 23.2 | 0.603 |
| Linear MPC (hover model) | 9/1/0/0 | 4/6/0/0 | 4/4/2/0 | 10.1 | 3.8 | 24.5 | 0.599 |
| LQR (+ waypoint) | 10/0/0/0 | 10/0/0/0 | 7/0/0/**3** | 8.5 | 2.4 | 4.8 | 0.697 |
| PID (+ waypoint) | 9/0/0/**1** | 10/0/0/0 | 7/0/0/**3** | 6.5 | 0.6 | 9.5 | 0.694 |

**RTI and linear MPC.**
* They dock, but twice as slowly. One linearisation per 0.1 s step tracks the nonlinear
  optimum less closely than four SCP iterations per step.
* On the moving target that delay lets it drift out of the arena first. The supervisor then
  aborts: 5 `target_out` aborts and 1 `pos_stale` abort in 10 episodes.
* The SCP iterations are what make the method work in real time.
* Linear MPC also violates the cone more (3.9° and 7.4° vs 0° and 2.5°).

**LQR and PID** are accurate and frugal in nominal conditions. The PID's slow final approach
gives 0.6 cm. At σ = 0.5 each has 3 unsafe episodes:
* **one real collision** with the target: a mesh contact before capture;
* two flights more than 0.3 m beyond the fence, following the drifting target (they have no
  fence constraint).

PID also has one hull-sphere overlap at σ = 0.1.

The constraints (cone, collision, fence) that only the MPC enforces are what keep it safe.

### 23.3b Head-to-head comparison (`compare/`, figure `compare_outcomes.png`; 20 seeds per cell)

The five controllers on six conditions, 120 episodes each (600 in total). Outcomes:
docked / safe abort / timeout / unsafe.

| Condition | SCP-NMPC | RTI | Linear MPC | LQR | PID |
|---|---|---|---|---|---|
| Static, σ 0.1 | **20/0/0/0**, 5.2 s | 17/3/0/0, 10.4 s | 17/3/0/0, 10.4 s | 20/0/0/0, 9.0 s | 19/0/0/1, 6.4 s |
| Linear, σ 0.1 | **20/0/0/0**, 5.3 s | 8/12/0/0 | 8/12/0/0 | 20/0/0/0, 8.9 s | 19/0/0/1, 5.9 s |
| Static, σ 0.3 | **20/0/0/0**, 5.4 s | 13/4/3/0 | 13/5/2/0 | 19/0/0/1 | 19/0/0/1 |
| Static, σ 0.5 | **19/1/0/0**, 7.0 s | 6/10/4/0 | 6/10/4/0 | 16/0/0/4 | 17/0/0/3 |
| Static, σ 1.0 | 7/12/1/0 | 2/17/1/0 | 2/17/1/0 | 6/0/0/14 | 12/0/0/8 |
| Circling target, σ 0.1 | 17/1/2/0, 10.4 s | 1/6/13/0 | 2/6/12/0 | 16/4/0/0 | **20/0/0/0**, 6.7 s |

| Total (120 each) | Docked | Safe abort | Timeout | **Unsafe** | Physical contacts | Time [s] | Port error [cm] |
|---|---|---|---|---|---|---|---|
| **SCP-NMPC** | 103 | 14 | 3 | **0** | **0** | 6.8 | 3.7 |
| RTI | 47 | 52 | 21 | 0 | 0 | 11.7 | 4.1 |
| Linear MPC | 48 | 53 | 19 | 0 | 0 | 11.8 | 4.1 |
| LQR | 97 | 4 | 0 | 19 | 3 | 10.5 | 2.6 |
| PID | 106 | 0 | 0 | 14 | 3 | 6.6 | 1.8 |

* **SCP-NMPC is the best controller on this grid.** It is the only one that both docks often
  (103/120) and is never unsafe. It is also the fastest safe controller.
* **PID docks 3 more times, but is unsafe 14 times, 3 of them real collisions.** It never
  aborts: where SCP-NMPC's supervisor aborts safely (σ = 1.0), PID pushes on and either docks
  or leaves the fence / hits the target. It is the most accurate (1.8 cm) and the best on the
  circling target (20/20, but with a 13° cone violation; SCP-NMPC 10.9°, LQR 24°).
* **LQR** behaves like PID but slower, and is the least safe (19 unsafe, 13 of them beyond the fence at σ = 1.0).
* **RTI and linear MPC** are as safe as SCP-NMPC but dock less than half as often and take
  twice as long. On a moving target they lose it (aborts, timeouts). The extra SCP iterations
  are what make the method work.
* **Cost.** SCP-NMPC needs ~42 ms per solve on an idle machine (§14.5); RTI and linear MPC
  about a third of that; PID and LQR under 1 ms. Solve times from this run are not quoted
  (machine under external load).

### 23.4 Manoeuvring target (`manoeuvre/`, figure `manoeuvre_outcomes.png`; σ = 0.1)

| Predictor | Circle | Circle + feed-forward | Weave | Weave + feed-forward |
|---|---|---|---|---|
| CV | 1/1/7/1 | **9/0/1/0**, 10.5 s | 9/1/0/0, 6.6 s | **10/0/0/0**, 5.9 s |
| CA | 0/2/8/0 | 0/2/8/0 | 0/10/0/0 | 0/10/0/0 |
| IMM (CV + CA) | 0/2/7/1 | 8/1/1/0, 10.4 s | 7/2/0/1, 10.4 s | 10/0/0/0, 8.5 s |

* Without feed-forward, the circling target fails for a reason other than prediction. The wake
  acts on a target that is itself manoeuvring with its own PD. In one traced episode its speed varied between 0.28 and 0.36 m/s around the nominal 0.3 m/s,
  so the 0.15 m/s relative-speed tolerance was rarely met for the full 0.5 s hold.
* Without downwash, CV docks 4/4 (probe).
* The feed-forward fixes that.
* The constant-velocity predictor remains the best (G1, G2).

### 23.5 Downwash feed-forward vs chaser size (`downwash_ff/`, figure `downwash_ff_outcomes.png`)

| Chaser thrust / CF2 | σ 0.1, no FF | σ 0.1, **FF** | σ 0.5, no FF | σ 0.5, **FF** |
|---|---|---|---|---|
| 0.5 (half-weight chaser) | 10/0/0/0, 4.94 s | 10/0/0/0, 5.13 s | 8/2/0/0 | **10/0/0/0** |
| 0.75 | 5/1/2/2 | **9/1/0/0** | 2/1/2/5 | **9/1/0/0** |
| 1.0 (equal CF2 pair) | 0/0/1/9 | 2/2/6/**0** | 0/2/0/8 | 4/4/2/**0** |

Peak target tilt drops with the feed-forward, e.g. 6.8° → 5.6° (equal pair) and 3.6° → 3.0°
(¾).

### 23.6 Feed-forward with a wrong wake model (`ff_model_error/`; σ = 0.1)

| Chaser | FF gain 0.7 | 1.0 | 1.3 |
|---|---|---|---|
| 0.5 | 10/0/0/0, 4.98 s | 10/0/0/0, 5.13 s | 10/0/0/0, 5.25 s |
| 0.75 | 9/1/0/0, 5.70 s | 9/1/0/0, 4.80 s | 10/0/0/0, 8.52 s |

A wake model that is 30 % too weak or too strong changes nothing safety-relevant. It must
still be checked in flight (§17 item 7: log the target's sag under a hovering chaser).

### 23.7 Yaw alignment (`yaw_align/`; Case 2, target heading 45°)

| Target turn rate | No alignment: yaw error at capture | **Alignment**: docked, yaw error | time |
|---|---|---|---|
| 0°/s | 44.9° | 10/10, **0.3°** | 5.34 s |
| 5°/s | 72.9° | 10/10, **3.2°** | 5.29 s |
| 10°/s | 101.1° | 10/10, **6.5°** | 5.28 s |

* The residual error is the yaw loop's lag behind a turning target: ψ̇ / k_ψ = 3.3° at 5°/s.
* The alignment costs 0.1 s.

### 23.8 Software-in-the-loop flights of the runner (`sil/`, `sil_sequential/`; static, σ = 0.1, 20 s limit)

Measured under the unrelated machine load mentioned above, so the solve times are pessimistic.

| Deadline / SCP budget | Docked / give-up / timeout | Unsafe | Deadline misses | Solve ms mean / max |
|---|---|---|---|---|
| 70 ms / 56 ms (default), 4 parallel | 9 / 0 / 1 | 0 | 1.1 % | 44 / 81 |
| 70 ms / 56 ms, sequential | 4 / 0 / 6 | 0 | 1.0 % | 45 / 81 |
| 70 ms / none, 4 parallel | 1 / 9 / 0 | 0 | 34.9 % | 49 / 87 |
| 70 ms / none, sequential | 0 / 10 / 0 | 0 | 57.5 % | 64 / 126 |
| 50 ms / 40 ms | 9 / 0 / 1 | 0 | 1.2 % | 32 / 46 |
| 30 ms / 24 ms | 3 / 2 / 5 | 0 | 16.8 % | 24 / 106 |
| 30 ms / none | 0 / 4 / 6 | 0 | 78.1 % | 30 / 48 |

* **No SIL flight was unsafe** (70 flights, closest approach α > 1, no contact).
* **The time budget is what makes real time work.** On a loaded machine an unbudgeted solve
  misses a third to half of the deadlines. The supervisor correctly gives up, but the vehicle
  never docks. With the budget, misses fall to about 1 %.
* **Under load the dock is slower.** With the budget it took 10–12 s, against 5.2 s in a single
  SIL flight on a lightly loaded machine (5 misses in 52 ticks) and 5.1 s in the simulation.
  The cause is the physics and the solver sharing one Python process under external load;
  timeouts occur with the budget on.
* Before flying, re-run `tools/sil_campaign.py` on the flight PC, idle, and require ≥ 9/10
  docked and < 2 % misses.
* The flight PC must not run anything else during an experiment.

## 24. What failed, and exactly which change caused it

| # | Change | What happened | Decision |
|---|---|---|---|
| G1 | CA target predictor (`target_predictor = "ca"`) | 0/40 docked on the manoeuvring targets: circle 0/10 and 0/10 (with feed-forward), weave 0/10 and 0/10. From 1 cm motion capture at 100 Hz the acceleration estimate is noisy (±0.1–0.2 m/s² per sample). Extrapolated over the horizon it makes the predicted port jitter, and the chaser never settles. On the weave the drifting target finally leaves the arena and the supervisor aborts (`target_out`). | **Not adopted.** CV stays. |
| G2 | IMM (CV + CA) predictor | Never better than CV: circle 8/10 vs 9/10, weave 10/10 at 8.5 s vs 10/10 at 5.9 s (with feed-forward). Without feed-forward 1 unsafe episode in each motion. | **Not adopted** (kept as an option). |
| G3 | Equal-size chaser, even with the feed-forward | The feed-forward removes the target's sag (altitude held to ~1 cm) and every unsafe event (9 → 0 at σ = 0.1). Only 2/10 dock, however. The wake's *torque* (off-centre wake on the target's rotors) makes the target wobble by 2–5°. Its port, 0.21 m above the centre, then moves at 0.2–0.45 m/s, beyond the 0.15 m/s capture tolerance. | Equal-size docking from above remains **not feasible**; now safe (timeouts and aborts, no unsafe event). |
| G4 | First version of the flight runner (deadline misses not reported to the supervisor) | SIL with a 30 ms deadline: 181/200 deadlines missed. The chaser flew on stale plans, timed out, and its hull sphere overlapped the target's (α = 0.83). | **Fixed**: a miss counts as a planner fallback. The same test now aborts, retries and gives up, with the closest approach at α = 3.4. |
| G5 | PID baseline as first tuned (1 m/s everywhere) | 5/5 docks overshot the port (hull overlap α = 0.85). | Re-tuned in the baseline's favour (0.3 m/s final approach, integrator reset); results in §23.3. |
| G6 | PID / LQR waypoint, first version | When start, obstacle and goal were almost collinear, a 5 mm offset chose the "side" along the flight direction. | **Fixed** (side = across the line) before the reported baseline runs. |
| — | Yaw *without* the firmware-frame conversion | At 90° heading: 10/10 unsafe (2.3 m beyond the fence). At 30°: docks, slower. | The conversion is **mandatory** (on in the default and in `cflib_setpoint`). |

## 25. What "path to hardware" means

"Path to hardware" (item 10 of the original 4b list) is the software that connects the
controller you validated in simulation to the real vehicles. In Categories 1–3 the
controller lived *inside* the simulation loop. Nothing could fly it, and nothing showed it
survives real time:
* real solve times;
* a solve that is late;
* a radio that must be fed setpoints;
* a take-off and a landing.

It has three parts. All three are now in the code.

1. **One controller, two worlds** (§22.3). `GroundStation` is the only controller. It sees
   exactly what hardware provides (motion capture + telemetry) and outputs exactly what the
   firmware takes (roll, pitch, thrust, yaw rate). Simulation and flight run *the same object*,
   so what was validated is what flies.
2. **Real-time execution** (§22.4). `flight/runner.py` provides:
   * the asynchronous solve;
   * the fixed command deadline that makes the latency the predictor assumes the latency that
     happens;
   * the fallback on a late solve, and the supervisor seeing it;
   * the setpoint keep-alive the firmware watchdog needs;
   * take-off and hand-over, landing, and the emergency stop.
3. **Swappable links.**
   * `--link sim` runs it against MuJoCo in wall-clock time (software-in-the-loop, tested).
   * `--link cflib` runs it against Crazyflies over Crazyradio, with Vicon / OptiTrack /
     Qualisys.
   * `--link ros2` runs it inside Crazyswarm2.
   * The hardware links are written against the documented APIs but **untested** here.

The sequence to the first docking flight:
1. SIL (`--link sim`).
2. Props-off: sign check, latency measurement, `identify_plant`.
3. Chaser alone, hovering on the runner (`p_target0` far away).
4. A static target on a stand (`target_model = "kinematic"`).
5. A hovering target.
6. Moving target.

§17's checklist applies at every step.

## 26. What remains

* **Fly it.** Follow §25's sequence and §17's checklist.
  * Re-run the SIL campaign on the idle flight PC first (§23.8).
  * The cflib and Crazyswarm2 links are untested. Expect to debug message formats, log-block
    sizes and the pitch sign.
* **Equal-size docking from above** (G3). The feed-forward removes the sag but not the
  wake-induced wobble. Options:
  * a torque feed-forward on the target (needs a firmware hook below the attitude PID);
  * a capture mechanism at the target's centre of mass (the port's 0.21 m lever arm turns 4°
    of wobble into 0.2–0.45 m/s);
  * a side or tilted approach axis (`n_app`, supported).
* **Manoeuvring targets.** A coordinated-turn (CT) model in the IMM, instead of CA, is the
  textbook choice for circles; CA's noisy acceleration is what failed. With 1 cm motion capture,
  the target's own *commanded* acceleration (sent by a cooperative target) would be far better
  than any estimate.
* **acados.** Code-generated SQP-RTI with several iterations would cut the 42 ms solve, and
  with it the deadline misses. That changes the solver, not the method.
* **Timing on the flight PC**, idle, single process.

## 27. Reproducing Part IV

```bash
cd simulation
pip install -r requirements.txt
python -m pytest                                          # 30 tests (one SIL flight in real time)
O=../results/journal/category4
for s in yaw_frame baselines cases wind manoeuvre downwash_ff ff_model_error yaw_align; do
  python run_experiments.py --sweep $s --trials 10 --out $O
done
python run_experiments.py --sweep compare --trials 20 --out $O       # 600 episodes
python tools/sil_campaign.py --out $O/sil --seeds 10 --parallel 4            # wall clock: idle machine
python tools/plot_outcomes.py $O/baselines   --out $O/baselines_outcomes.png
python tools/plot_outcomes.py $O/compare     --out $O/compare_outcomes.png
python tools/plot_outcomes.py $O/manoeuvre   --out $O/manoeuvre_outcomes.png
python tools/plot_outcomes.py $O/downwash_ff --out $O/downwash_ff_outcomes.png
python tools/compare_sweeps.py ../results/journal/category3/wind $O/wind \
  --labels "Category 3" "Category 4 (downwash feed-forward)" --out $O/wind_comparison.png
python run_case.py --preset cat3                          # the Category-3 code
python run_case.py --controller pid                       # a baseline
python run_case.py --set target_motion='"circle"' --video runs/circle.mp4
python -m flight.runner --link sim                        # the flight runner, SIL
```

About 35 minutes of Monte-Carlo on 11 cores; the SIL campaign runs in real time (~10 min).
