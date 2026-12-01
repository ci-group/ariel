# TODO — original idea (directed capacity sweep)

## 1. New morphology: `insect_n` with longer legs

Start running the capacity sweep on an extended `insect_n`. **n still only
sets the number of leg pairs.** The body is the same as now, except that every
leg pair, head pair included, has longer limbs: **one extra joint (hinge) and one
extra block (brick) on both sides.** Leg length is the same for every pair and
does not change with n.

Today every leg is a single hinge plus a foot brick (`_add_leg_pair` in
`src/ariel/body_phenotypes/robogen_lite/prebuilt_robots/insect.py`):

| leg pair | sits on | `insect_n` leg (body → outward) | extended leg |
|---|---|---|---|
| head | core | H → FB | H → B → H → FB |
| 1 … n | spine bricks | H → FB | H → B → H → FB |

Spine (core → H → B → H → B …) is unchanged.

(First implementation left the head pair short; superseded run kept in
`__data__/directed_capacity_longleg/_superseded_short_head_legs/`.)

### Implementation

- [x] Add `insect_longleg_n(n_segments)` (working name) to `insect.py` next to
      `insect_n`. Give `_add_leg_pair` a segments-per-leg argument (default 1)
      and use it for every pair; keep `insect_n` exactly as it is
      so the existing results stay valid.
- [x] Only the **last** brick of each leg is named `FB`. Foot discovery
      (`_discover_foot_body_names`) matches bodies ending in `-FB-brick`, so
      the inner leg brick must use a different name (e.g. `LB`) or it will be
      counted as a foot.
- [ ] Choose the rotation of the added (knee) hinge. The first hinge keeps
      today's ±90°. For the centipede, hip ±45° with knee 90° learned best and
      the "biomechanically correct" alternatives were worse, so try a couple of
      knee rotations on a short smoke test rather than reasoning it out.
      *Done so far:* `knee_rot` is a builder argument, default 0. At 0 the knee
      shares the hip's axis (along the spine), so the leg is a planar
      two-link leg that lifts and pushes in the vertical plane; ±90 makes the
      knee axis vertical (fore/aft swing). First run (n=2, w256 d3, 100M,
      seed 0) uses 0, in `__data__/directed_capacity_longleg/`. Try ±90 next.
- [x] Register the morphology in `directed_locomotion_ppo_jax.py`: add it to
      `_build_body` and to the `--morphology` choices.
- [ ] `sweep_directed.sh` hardcodes `--morphology insect_n` and the run tag
      `insect_n_n{N}_…`. Add a `MORPHOLOGY` variable, and use a separate
      `OUTDIR` (e.g. `directed_capacity_sweep_longleg_200M`) so the runs don't
      mix with the existing grid.
- [ ] The plot scripts match run folders with
      `RUN_RE = ^insect_n_n(\d+)_w…` (`plot_sweep.py`), and `plot_grid_200M.py`
      / `plot_efficiency.py` hardcode the data directories. Make the
      morphology prefix and data directory arguments.
- [ ] Panel titles print `2 * (n + 1)` legs; also print the joint count, which
      now differs between the two morphologies at the same n.

### Cost check before launching

Actuated joints grow linearly as before, just faster: n spine hinges + 4 per
leg pair × (n + 1) pairs = 5n + 4 (vs 3n + 2 for `insect_n`).

| n | `insect_n` joints | extended joints |
|---|---|---|
| 1 | 5 | 9 |
| 2 | 8 | 14 |
| 4 | 14 | 24 |
| 6 | 20 | 34 |
| 8 | 26 | 44 |

- [x] Smoke test a small and a large n (a few M steps) for time per step, GPU
      memory and contact count. Current `insect_n` n=8 runs take ~40 min per
      200M steps with contacts peaking at ~20/env (budget 320). Longer legs add
      bodies and possibly contacts.
      *Measured 2026-11-25 (w256 d3, 2048 envs, 500M steps): n=3 57 min,
      n=4 70 min, n=6 100 min, n=8 137 min, i.e. ~23 / 28 / 40 / 55 min per
      200M. No contact-buffer problems.*
- [x] Check that the hip motors can still lift the longer legs (longer lever
      arm, more mass per leg); watch for legs that just drag.
      *They can't with the default servo: see section 5. The capacity sweep on
      longleg should decide which physics it uses before launching.*

### First runs

- [ ] Same protocol as the 200M grid: n ∈ {1, 2, 4, 6, 8}, 7 architectures
      (linear, w16/w64 × d1/d3, w256 × d1/d3), 200M steps, 34 evals, critic
      256×3, seed-major order (like `sweep_directed_n357.sh`) so stopping early
      leaves equal seed counts.
- [ ] Compare with `insect_n` at the same n: does the linear-vs-MLP gap still
      shrink with n, or do the longer, multi-joint legs give larger networks
      back their edge? Also compare at roughly equal joint count (e.g. extended
      n=2, 14 joints, vs `insect_n` n=4, 14 joints).

## 2. More depth values for the `insect_n` grid

The grid only samples policy depth at 0 (linear), 1 and 3. The 5-D analysis
(`analyse_5d.py`, 2026-11-25) found depth helps (+0.39 targets/ep and ~22%
fewer steps going from d1 to d3) but helps *less* as n grows (n×depth
interaction negative, p = 0.007). With only two MLP depths we can't tell
whether the depth effect is linear, saturating, or peaks and then hurts at
large n. Add more depths to find out.

### Design

- [ ] New depths **d ∈ {2, 4, 6}** for every width (16, 64, 256): 9 new
      architectures. d2 checks the d1 → d3 step is smooth; d4/d6 test where
      it saturates or turns over.
- [ ] Same protocol as the 200M grid: 200M steps, 34 evals, critic 256×3
      (keep the critic fixed so only the policy depth varies), FOV 360,
      2048 envs, written to `directed_capacity_sweep_200M`.
- [ ] Seed-major order (like `sweep_directed_n357.sh`) so stopping early
      leaves equal seed counts.
- [ ] Use the existing script: `sweep_directed.sh` already takes
      `DEPTHS="2 4 6"` and `WIDTHS`; only a queue script is needed.

### Cost

Per-run times on the grid are ~13 / 16 / 21 / 29 / 39 min for n = 1 / 2 / 4 /
6 / 8 (deeper nets may be slightly slower). So one architecture at all five
of those n ≈ 2 h per seed.

| stage | what | runs per seed | time per seed |
|---|---|---|---|
| A | d2 + d4 × w16/w64/w256, n ∈ {1,2,4,6,8} | 30 | ~12 h |
| B | d6 × w16/w64/w256, n ∈ {1,2,4,6,8} | 15 | ~6 h |

Seeds 0–2 for both stages ≈ 54 h; all five seeds ≈ 90 h. Suggested order:
stage A seeds 0–2, look at the result, then decide on stage B and more seeds.
Add n = 3, 5, 7 later only if the depth curve changes shape with n.

### Things to check

- [ ] Plain deep MLPs with PPO (no layer norm or residuals, constant LR 3e-4)
      can train unstably at d6. Check learning curves for collapses before
      reading a drop as "too deep".
- [ ] Also look at efficacy vs **parameter count**: pairs of similar size but
      different depth (e.g. w64 d6 vs w256 d1; compute exact counts per n,
      since the input and output layers grow with n) separate "depth" from
      "more parameters".

### Script changes

- [ ] `plot_efficiency.py` and `analyse_5d.py` hardcode
      `ARCHS = [(16, 0), (16, 1), (16, 3), (64, 1), (64, 3), (256, 1), (256, 3)]`
      and the marker per depth (`{0: "s", 1: "o", 3: "^"}`); derive both from
      the data. `plot_grid_200M.py` already reads widths and depths from the
      data.
- [ ] In `analyse_5d.py`, test depth as a curve (add depth², or treat it as
      categorical) instead of only a straight-line effect, and add the
      parameter count as an alternative capacity measure.

## 3. How (n, architecture) explains efficacy

Current numbers (`analyse_5d.py`, 211 runs, 2026-11-25): the (n, architecture)
cell explains **85%** of the variance in efficacy (final targets/ep), with
**15%** seed noise. Split: architecture alone 61%, n alone 15%, n + arch
additive 75%, n × arch interaction **10%**. For comparison, efficiency (steps
to 90% of own final) is only 60% explained, with 40% seed noise. Efficacy is
the well-determined outcome, so it is the one to dissect.

These shares come from nested least-squares R² on unbalanced data (n=3/5/7
have 1–2 seeds), which depends on the order terms are added and has no
uncertainty attached. Make them solid first, then explain them.

**Done 2026-11-25:** `analyse_efficacy.py` → `__plots_efficacy__/`
(`efficacy_decomposition.txt`, `fig_shares.png`, `fig_interaction.png`,
`fig_shares_by_budget.png`). Headline: arch 59% [52, 62], n 14% [10, 20],
n×arch 11% [7, 22], seed noise 16%; ICC 0.80. 70% of the interaction is the
linear-vs-MLP gap changing with n.

**Efficiency too (2026-11-25):** `analyse_efficacy.py --outcome efficiency` →
`__plots_efficiency__/`. With steps-to-90%-of-own-final it is mostly noise:
seed 42%, arch 27%, n×arch 22%, n 9%; ICC 0.48. The arch share depends
strongly on the definition (85%: 37%, 90%: 27%, 95%: 15%; absolute 2
targets/ep: 67%) and on budget (52% at 50M/100M, 27% at full), because late in
training the curve is nearly flat and *when* it crosses 90% is random.
- [ ] Find an efficiency measure that is stable: e.g. fit a saturating curve
      per run and use its time constant, or use steps to a fixed absolute
      level per n.

### Make the decomposition solid

- [x] Proper two-way ANOVA (type II sums of squares) on the balanced part of
      the grid (n ∈ {1, 2, 4, 6, 8}, 7 archs, seeds 0–4) with effect sizes
      (partial η² and ω², which corrects for small samples). Report n=3/5/7
      separately until they have 5 seeds.
- [x] Bootstrap over seeds within each cell for 95% CIs on each variance
      share (n, arch, interaction, seed).
- [x] Mixed model with seed as a random effect; report the intraclass
      correlation (how much two seeds of the same cell agree). *ICC from the
      ANOVA mean squares (equivalent for balanced data); no separate mixed-model fit.*
- [x] Check whether seed noise is the same in every cell (Levene's test). The
      n=1 linear cell (scores 0.3–3.3) is clearly far noisier and may inflate
      the "seed" share by itself.

### Explain the interaction (the 10%)

- [x] Break it into named contrasts: (a) linear vs MLP × n (the shrinking
      gap), (b) width × n, (c) depth × n. How much of the 10% does each
      carry? Redo without the linear policy to see if the interaction is
      mostly the linear-vs-MLP gap.
- [x] Plot the interaction residuals (cell mean − n effect − arch effect) as
      an n × arch heat map, to show which cells break the additive pattern.
- [ ] Does the interaction track joint count, observation size or action
      size rather than n itself? (These are all proportional within
      `insect_n`; the longleg morphology breaks that link, see section 1.)

### Replace categories with quantities

- [x] How much of the 85% can a smooth model capture with continuous
      descriptors (log width, depth, parameter count; n or joint count)
      instead of one dummy per cell? The current pairwise-interaction model
      gets R² = 0.68 on MLP runs. The gap is structure not yet understood.
- [x] Hold-out test: fit on n ∈ {1, 2, 4, 6, 8} and predict n = 3, 5, 7
      (once they have more seeds). *Done with 1–2 seeds; redo when the
      n=3/5/7 queue has finished.* Good prediction means efficacy is a smooth
      function of n; bad prediction means odd sizes behave differently.

### Robustness

- [x] Recompute the shares at earlier budgets (25M, 50M, 100M, 200M, from the
      eval history) to see how architecture's share changes during training.
- [x] Same with a different score: reward instead of targets/ep, and a last-10%
      window instead of last-25%.
- [x] Power check: how many seeds per cell are needed to pin the interaction
      share to ±2–3 points? Use this to decide whether to finish seeds 2–4
      of the n=3/5/7 queue (section 4) before the depth sweep (section 2).

### Output

- [x] Add the above to `analyse_5d.py` (or a new `analyse_efficacy.py`),
      writing a variance-share bar chart with CIs and the interaction heat
      map next to the existing figures.

## 4. Paused: n = 3, 5, 7 queue for `insect_n`

`sweep_directed_n357.sh` stopped on 2026-11-25 at ~10:13 (computer crash),
was resumed at 17:07 and stopped again a few minutes later to free the GPU
for the longleg queue (section 5).

- Done: seed 0 for all 21 (n, arch) cells; seed 1 for all of n=3, n=5 and
  n=7 linear (36 / 105 runs).
- Both unfinished `insect_n_n7_w16_d1_seed1-*` folders (no
  `training_history.json`) were moved to
  `__data__/directed_capacity_sweep_200M/_crashed/`; delete when convenient.
  The run is redone from scratch on resume.
- Resume: `tmux new -d -s n357 'bash experiment/original_idea/sweep_directed_n357.sh'`
  (finished runs are skipped). About 30 h left for seeds 1–4.

## 5. Longleg walking upright, and making it buildable

Goal: the robots get physically built after simulation (DSS-M15 servos), so
gaits must work within the real servo limits.

### Done 2026-11-25/26

- Static stance test: longleg couldn't hold its body up. The binding limit is
  the servo **gain** kp = 1 Nm/rad: targets clip at ±π/2, so the servo peaks
  at ~1.1 Nm and never reaches its 1.47 Nm stall torque. Removing the hinge
  mass double count alone barely helps (n=4 0.15 → 0.16 m core height);
  with kp = 4 too, n=4 stands at 0.23 m and n=6 at 0.32 m.
- Opt-in flags in `directed_locomotion_ppo_jax.py` (defaults unchanged, so the
  200M grid stays reproducible):
  - `--hinge-mass-fix`: zero the duplicate 0.06 kg `-hinge` body on every
    hinge (each hinge weighed 0.12 kg instead of 0.06; n=3 4.32 → 3.18 kg).
  - `--servo-kp` / `--servo-kv`: PD gains; stall torque limit unchanged.
  - `--upright-shaping`: `base_height` (+1, core-height ramp 0.12–0.22 m) and
    `body_drag` (−2, core / non-foot bricks / stator-rotor parts on the floor).
  - `training_history.json` now logs `base_height` and `body_drag` per eval.
- Overnight queue `sweep_longleg_upright.sh` → `__data__/longleg_upright/`
  (w256 d3, critic 256×3, kp 4 / kv 0.05, mass fix, shaping, 500M, FOV 360).
  Final eval targets/ep: n=3 7.5–7.8, n=4 7.1–7.4, n=6 6.5, n=8 6.2 (all
  upright, drag ≈ 0). Ablation n=4 with original physics + shaping: 4.05.
- Tools: `experiment/rl/view_directed_policy.py RUN_DIR` (interactive MuJoCo
  viewer of any directed run, keys Space/R/N/S) and
  `experiment/rl/analyse_servo_feasibility.py RUN_DIR…` (joint speed /
  torque vs the DSS-M15 datasheet).
- Feasibility result (`__data__/longleg_upright/servo_feasibility.csv`):
  **no current policy is buildable**, including the original physics. The
  sim servo has no speed limit: 12–27% of joint samples exceed the 7.48 rad/s
  no-load speed and 37–58% of driving samples fall outside the torque-speed
  curve. kp = 4 also puts ~20% of samples at stall (0.3% for insect_n kp 1).

### Next

- [ ] Add a servo speed limit: back-EMF as joint damping
      τ_stall / ω0 = 1.47 / 7.48 ≈ 0.2 Nm·s/rad. With the existing torque clip
      this gives exactly the datasheet's linear torque-speed curve (tried
      2026-11-10, robot walked upright and faster). New opt-in flag.
- [ ] Set kp, kv and the 0.05 s delay filter from the DSS-M15 fit
      (kp ≈ 10 on 2026-11-10), or better from measuring one real servo
      (step response, speed under load).
- [ ] Domain randomisation during training: floor friction (linoleum ≈ 0.4
      vs 1.0 now), body masses, servo delay and gains, so the gait doesn't
      rely on simulator details (Tan et al. 2018; Hwangbo et al. 2019).
- [ ] Retrain longleg n=3 and n=4 with the above (build target first in the
      queue); goal: ~0% of driving samples outside the torque-speed curve in
      `analyse_servo_feasibility.py`. Expect fewer targets/ep.
- [ ] Measure the real robot: actual hinge/brick/core masses (settles the
      hinge mass question) and floor friction.
- [ ] Kneeling check: in static stances longleg can rest on its knee servos
      with the feet in the air, and `body_drag` only catches this when a
      stator/rotor centre is below 0.035 m. Watch the videos; tighten the
      check (e.g. use actual floor contacts) if policies kneel.
- [ ] Try the `knee_rot` ±90 variant (section 1) under the realistic servo.
- [ ] Decide the physics for the longleg capacity sweep (section 1): the
      default servo can't hold longleg up, so a sweep on it measures dragging.

