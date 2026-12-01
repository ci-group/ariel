"""Check trained directed-locomotion policies against real servo limits.

Rolls out each run's final policy (deterministic, single world) in the exact
training env and records, at every physics substep, each actuated joint's
velocity and actuator torque. Compares them to the DSS-M15 datasheet:

  * no-load speed  0.14 s / 60 deg  ->  ~7.48 rad/s
  * stall torque   1.47 Nm
  * linear torque-speed curve between the two: when a servo is driving its
    load (torque and velocity same sign), it can reach at most
    omega_max(tau) = omega0 * (1 - |tau| / tau_stall).

Reported per run (pooled over all joints, substeps and rollouts):
  speed p50/p95/p99/max, % of samples above the no-load speed, % of
  motoring samples outside the torque-speed envelope, % of samples at the
  stall limit, mean/peak mechanical power per servo, and targets reached.

Usage:
  experiment/mujoco_playground/.venv/bin/python \\
      experiment/rl/analyse_servo_feasibility.py RUN_DIR [RUN_DIR ...] \\
      [--rollouts 3] [--seconds 20] [--csv out.csv]
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import csv
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from mujoco import mjx

sys.path.insert(0, str(Path(__file__).parent))
from view_directed_policy import load_run  # noqa: E402

OMEGA0 = (np.pi / 3) / 0.14    # rad/s, datasheet no-load speed
TAU_STALL = 1.47               # Nm


def rollout_stats(run_dir: Path, n_rollouts: int, seconds: float) -> dict:
    env, make_policy, params = load_run(run_dir)
    policy = make_policy(params, deterministic=True)
    m = env.mj_model
    dof = np.array([m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in range(m.nu)])
    dof_j = jp.array(dof)
    n_steps = int(round(seconds / env.dt))

    def substep_traced_step(state, action):
        """env.step, but also return (qvel, force) at every physics substep.

        Re-runs the same substeps env.step does (mjx_env.step = n_substeps
        mjx.step calls with ctrl=motor_targets) to sample them; the state
        that is carried forward is still env.step's own.
        """
        motor_targets = jp.clip(
            action * env._config.action_scale,
            -env._config.action_scale, env._config.action_scale,
        )
        def sub(d, _):
            d = mjx.step(env.mjx_model, d.replace(ctrl=motor_targets))
            return d, (d.qvel[dof_j], d.actuator_force)
        _, (qv, f) = jax.lax.scan(sub, state.data, None, length=env.n_substeps)
        nxt = env.step(state, action)
        return nxt, qv, f

    @jax.jit
    def run(rng):
        state = env.reset(rng)
        def body(carry, _):
            s, key, alive = carry
            key, k = jax.random.split(key)
            a, _ = policy(s.obs, k)
            s2, qv, f = substep_traced_step(s, a)
            alive2 = alive & (s2.done < 0.5)
            return (s2, key, alive2), (qv, f, s2.metrics["reached"], alive)
        _, (qv, f, reached, alive) = jax.lax.scan(
            body, (state, rng, jp.array(True)), None, length=n_steps
        )
        return qv, f, reached, alive

    vel, tau, targets, alive_steps = [], [], [], []
    for i in range(n_rollouts):
        qv, f, reached, alive = jax.device_get(run(jax.random.PRNGKey(1000 + i)))
        keep = alive.astype(bool)           # drop steps after a flip
        vel.append(qv[keep].reshape(-1, m.nu))
        tau.append(f[keep].reshape(-1, m.nu))
        targets.append(float(reached[keep].sum()))
        alive_steps.append(int(keep.sum()))

    w = np.abs(np.concatenate(vel))
    t = np.concatenate(tau)
    v = np.concatenate(vel)
    at = np.abs(t)
    motoring = (t * v) > 0
    envelope = OMEGA0 * np.clip(1.0 - at / TAU_STALL, 0.0, 1.0)
    outside = motoring & (w > envelope)
    power = np.clip(t * v, 0.0, None)       # positive mechanical power out
    secs = np.array(alive_steps) * env.dt
    return {
        "run": run_dir.name,
        "nu": m.nu,
        "speed_p50": np.percentile(w, 50),
        "speed_p95": np.percentile(w, 95),
        "speed_p99": np.percentile(w, 99),
        "speed_max": w.max(),
        "pct_over_noload": 100 * (w > OMEGA0).mean(),
        "pct_outside_envelope": 100 * outside.sum() / max(motoring.sum(), 1),
        "pct_at_stall": 100 * (at >= 0.99 * TAU_STALL).mean(),
        "torque_p95": np.percentile(at, 95),
        "power_mean_W": power.mean(),
        "power_p99_W": np.percentile(power, 99),
        "targets_per_10s": 10.0 * sum(targets) / max(secs.sum(), 1e-9),
        "flips": int(sum(s < n_steps for s in alive_steps)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--rollouts", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()

    rows = []
    hdr = (f"{'run':58s} {'nu':>3s} {'w p50':>6s} {'p95':>6s} {'p99':>6s} {'max':>6s}"
           f" {'%>7.5':>6s} {'%outEnv':>7s} {'%stall':>6s} {'Pmean':>6s} {'Pp99':>6s}"
           f" {'tgt/10s':>7s} {'flips':>5s}")
    print(f"DSS-M15: no-load {OMEGA0:.2f} rad/s, stall {TAU_STALL} Nm\n{hdr}", flush=True)
    for d in args.run_dirs:
        r = rollout_stats(d.resolve(), args.rollouts, args.seconds)
        rows.append(r)
        print(f"{r['run'][:58]:58s} {r['nu']:3d} {r['speed_p50']:6.2f} {r['speed_p95']:6.2f}"
              f" {r['speed_p99']:6.2f} {r['speed_max']:6.1f} {r['pct_over_noload']:6.1f}"
              f" {r['pct_outside_envelope']:7.1f} {r['pct_at_stall']:6.1f}"
              f" {r['power_mean_W']:6.2f} {r['power_p99_W']:6.2f}"
              f" {r['targets_per_10s']:7.2f} {r['flips']:5d}", flush=True)
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            wtr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wtr.writeheader(); wtr.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
