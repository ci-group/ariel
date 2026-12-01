"""CMA-ES on the linear policy class: a reference for how good linear policies get.

Same policy class as PPO's linear actor at deterministic eval:
    a = tanh(W x + b),   x = standardised (or whitened) "state" observation
optimised directly in weight space by CMA-ES (pycma), with all rollouts on the
GPU: population P x E episodes run as one vmapped/scanned batch of P*E envs.

Fitness = mean episode reward over E episodes (the PPO objective, undiscounted);
all candidates of a generation share the same E reset keys (common random
numbers), so their ranking is not driven by target placement luck. Logged
every --eval-every generations: the CMA *mean* evaluated on --eval-episodes
fresh episodes, as targets reached per episode counted until the robot falls
(same metric as distill_linear.py's deterministic eval; PPO-linear at n=4,
300M scores ~3.9 there).

Env steps are counted as P*E*episode_length per generation (full episodes,
like PPO's step count); eval episodes are not counted (PPO doesn't count its
evals either).

Init:
    default            W = 0, b = 0 (zero action), sigma0 = --sigma0
    --init-from RUN    warm start from a PPO linear run's params.pkl, its
                       normaliser absorbed into W, b: tests whether PPO's
                       solution is a local optimum CMA-ES can still improve.

Outputs in --out-dir/<tag>-<time>/: history.json, best.npz (W, b, standardiser).

Usage:
    experiment/mujoco_playground/.venv/bin/python experiment/original_idea/cma_linear.py --n 4 --budget 200e6
    ... --n 4 --diagonal              # sep-CMA-ES (diagonal covariance), for large n
    ... --n 4 --init-from __data__/directed_capacity_sweep_200M/insect_n_n4_w16_d0_seed0-*/
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from distill_linear import dl  # sets XLA/MuJoCo env vars, registers the env

import cma
import jax
import jax.numpy as jp
import numpy as np
from brax.io import model

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "__data__"


def reference_run(n: int) -> Path:
    """A finished grid run at this n, for its env_config.json (env parity)."""
    for d in sorted((DATA / "directed_capacity_sweep_200M").glob(f"insect_n_n{n}_w16_d0_seed*")):
        if (d / "env_config.json").exists():
            return d
    raise SystemExit(f"no reference run for n={n}")


def make_env(run_dir: Path, n_worlds: int):
    """Env from a run's saved config, on top of current defaults: older runs'
    env_config.json predates keys like hinge_mass_fix (defaults = old behaviour)."""
    cfg = dl.default_config()

    def merge(dst, src):
        for k, v in src.items():
            if isinstance(v, dict) and k in dst:
                merge(dst[k], v)
            else:
                dst[k] = v
    merge(cfg, json.loads((run_dir / "env_config.json").read_text()))
    cfg.naconmax = n_worlds * dl.NACONMAX_PER_ENV
    cfg.naccdmax = n_worlds * dl.NACCDMAX_PER_ENV
    return dl.DirectedLocomotionInsect(cfg)


def standardiser(n: int, whiten: bool):
    """Fixed input transform x = A (s - mu) from the probe states (make_whitening.py)."""
    if whiten:
        z = np.load(DATA / "whitening" / f"whiten_n{n}.npz")
        return z["mean"].astype(np.float32), z["W"].astype(np.float32)
    X = np.load(HERE / "__plots_cross_seed__" / f"states_n{n}.npz")["states"].astype(np.float64)
    sd = X.std(0)
    sd[sd < 1e-6] = 1.0
    return X.mean(0).astype(np.float32), np.diag(1.0 / sd).astype(np.float32)


def init_from_ppo(run_dir: Path, mu, A, act_dim: int):
    """PPO linear actor: mean = ((s - m_p) / s_p) @ K[:, :a] + c[:a].
    Our input x = A (s - mu) with A diagonal (no whitening), so
    s = mu + A^-1 x and W, b follow by substitution."""
    norm, pol, _ = model.load_params(str(run_dir / "params.pkl"))
    m_p = np.asarray(norm.mean["state"]); s_p = np.asarray(norm.std["state"])
    layer = pol["params"]["hidden_0"]
    K = np.asarray(layer["kernel"])[:, :act_dim]; c = np.asarray(layer["bias"])[:act_dim]
    a_inv = 1.0 / np.diag(A)
    W = (a_inv / s_p)[:, None] * K                       # (d, a)
    b = ((mu - m_p) / s_p) @ K + c
    return W, b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--budget", type=float, default=200e6, help="env steps")
    ap.add_argument("--popsize", type=int, default=256)
    ap.add_argument("--episodes", type=int, default=8, help="episodes per candidate per generation")
    ap.add_argument("--sigma0", type=float, default=0.1)
    ap.add_argument("--diagonal", action="store_true", help="sep-CMA-ES (diagonal covariance)")
    ap.add_argument("--whiten", action="store_true", help="use the ZCA transform as input")
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=512)
    ap.add_argument("--out-dir", type=Path, default=DATA / "cma_linear")
    a = ap.parse_args()

    P, E = a.popsize, a.episodes
    B = P * E
    ref = reference_run(a.n)
    env = make_env(ref, B)
    eval_env = env if a.eval_episodes == B else make_env(ref, a.eval_episodes)
    T = int(json.loads((ref / "env_config.json").read_text())["episode_length"])
    obs_dim, act_dim = env.observation_size["state"][0], env.action_size
    mu, A = standardiser(a.n, a.whiten)
    mu_j, A_j = jp.asarray(mu), jp.asarray(A)
    dim = obs_dim * act_dim + act_dim
    print(f"n={a.n}: obs {obs_dim}, act {act_dim}, {dim} params; P={P} E={E} -> {B} envs, "
          f"{B * T / 1e6:.2f}M steps/gen, {'sep-' if a.diagonal else ''}CMA-ES")

    def unflat(theta):  # (..., dim) -> W (..., d, a), b (..., a)
        W = theta[..., : obs_dim * act_dim].reshape(theta.shape[:-1] + (obs_dim, act_dim))
        return W, theta[..., obs_dim * act_dim:]

    def make_rollout(e):
        reset, step = jax.vmap(e.reset), jax.vmap(e.step)

        @jax.jit
        def rollout(theta_env, keys):
            """theta_env: (N, dim) weights per env, keys: (N, 2). Returns reward, reached (N,)."""
            W, b = unflat(theta_env)
            st = reset(keys)
            N = keys.shape[0]

            def body(carry, _):
                st, alive, rew, reached = carry
                x = (st.obs["state"] - mu_j) @ A_j.T
                act = jp.tanh(jp.einsum("nd,nda->na", x, W) + b)
                st = step(st, act)
                rew = rew + st.reward * alive
                reached = reached + st.metrics["reached"] * alive
                alive = alive * (1.0 - st.done)
                return (st, alive, rew, reached), None

            z = jp.zeros(N)
            (st, alive, rew, reached), _ = jax.lax.scan(body, (st, jp.ones(N), z, z), None, length=T)
            return rew, reached
        return rollout

    rollout = make_rollout(env)
    eval_rollout = rollout if eval_env is env else make_rollout(eval_env)

    if a.init_from is not None:
        if a.whiten:
            raise SystemExit("--init-from needs the plain standardiser (no --whiten)")
        W0, b0 = init_from_ppo(a.init_from, mu, A, act_dim)
        x0 = np.concatenate([W0.ravel(), b0])
    else:
        x0 = np.zeros(dim)
    es = cma.CMAEvolutionStrategy(x0, a.sigma0, {
        "popsize": P, "seed": a.seed + 1, "verbose": -9,
        "CMA_diagonal": bool(a.diagonal), "maxiter": 10 ** 9})

    tag = (f"insect_n_n{a.n}_linear_{'sep' if a.diagonal else ''}cma"
           f"{'_whiten' if a.whiten else ''}{'_warm' if a.init_from else ''}_seed{a.seed}")
    out = a.out_dir / f"{tag}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))

    hist = {"steps": [], "gen": [], "fit_best": [], "fit_mean": [], "sigma": [],
            "eval_steps": [], "eval_targets": [], "eval_reward": [], "elapsed": []}
    key = jax.random.PRNGKey(a.seed)
    steps, gen, t0 = 0, 0, time.monotonic()
    best = (-np.inf, x0)

    def evaluate(theta, k):
        th = jp.broadcast_to(jp.asarray(theta, jp.float32), (a.eval_episodes, dim))
        rew, reached = eval_rollout(th, jax.random.split(k, a.eval_episodes))
        return float(np.mean(reached)), float(np.mean(rew))

    while True:
        if gen % a.eval_every == 0 or steps >= a.budget:
            key, k = jax.random.split(key)
            tg, rw = evaluate(es.mean, k)
            hist["eval_steps"].append(steps); hist["eval_targets"].append(tg); hist["eval_reward"].append(rw)
            print(f"[{steps:>11d}] gen {gen:4d}  mean-policy targets/ep={tg:.2f} reward={rw:+.1f}"
                  f"  sigma={es.sigma:.3g}  elapsed={time.monotonic() - t0:7.1f}s", flush=True)
            (out / "history.json").write_text(json.dumps(hist))
        if steps >= a.budget:
            break
        X = np.asarray(es.ask())                                   # (P, dim)
        key, k = jax.random.split(key)
        ep_keys = jax.random.split(k, E)                           # shared by all candidates (CRN)
        theta_env = jp.repeat(jp.asarray(X, jp.float32), E, axis=0)
        rew, _ = rollout(theta_env, jp.tile(ep_keys, (P, 1)))
        fit = np.asarray(rew).reshape(P, E).mean(1)
        es.tell(list(X), list(-fit))                               # pycma minimises
        if fit.max() > best[0]:
            best = (float(fit.max()), X[fit.argmax()].copy())
        steps += B * T
        gen += 1
        hist["steps"].append(steps); hist["gen"].append(gen)
        hist["fit_best"].append(float(fit.max())); hist["fit_mean"].append(float(fit.mean()))
        hist["sigma"].append(float(es.sigma)); hist["elapsed"].append(time.monotonic() - t0)

    W, b = unflat(np.asarray(es.mean))
    np.savez(out / "final_mean.npz", W=W, b=b, mu=mu, A=A)
    W, b = unflat(best[1])
    np.savez(out / "best_candidate.npz", W=W, b=b, mu=mu, A=A, fitness=best[0])
    (out / "history.json").write_text(json.dumps(hist))
    print(f"done: {out}")


if __name__ == "__main__":
    main()
