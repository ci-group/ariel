"""Interactive MuJoCo viewer for a trained directed-locomotion PPO run.

Steps the exact training env (``DirectedLocomotionInsect``, MJX/warp on the
GPU, one world) with the saved policy, and mirrors its state into a native
``mujoco.viewer`` window every control step. Observations, target logic and
physics flags (hinge-mass fix, servo gains, ...) come from the run's saved
``env_config.json``, so what you see is what was trained.

The episode never times out here: the robot keeps chasing targets until it
flips over (auto-reset) or you reset it.

Keys (focus the viewer window):
    Space   pause / resume
    R       reset the robot (new random target)
    N       new target now
    S       toggle deterministic / stochastic policy

Run from the mujoco_playground venv:

    experiment/mujoco_playground/.venv/bin/python \\
        experiment/rl/view_directed_policy.py \\
        experiment/__data__/longleg_upright/insect_longleg_n_n4_w256_d3_hfix_kp4_upright_seed2-*/
"""

import os

# The training module defaults MUJOCO_GL to egl (headless); the viewer needs
# a real window.
os.environ["MUJOCO_GL"] = "glfw"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import mujoco.viewer
import numpy as np
from brax.io import model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from ml_collections import config_dict

sys.path.insert(0, str(Path(__file__).parent))
import directed_locomotion_ppo_jax as D  # noqa: E402


def load_run(run_dir: Path):
    # Start from the current defaults and overlay the saved config, so runs
    # saved before a config key existed (e.g. hinge_mass_fix) still load,
    # with that key at its default (= the behaviour they were trained with).
    def overlay(cfg, saved):
        for k, v in saved.items():
            if isinstance(v, dict) and k in cfg:
                overlay(cfg[k], v)
            else:
                cfg[k] = v
    env_cfg = D.default_config()
    with env_cfg.unlocked():
        overlay(env_cfg, json.loads((run_dir / "env_config.json").read_text()))
    # Size the contact buffers for a single world.
    env_cfg.naconmax = D.NACONMAX_PER_ENV
    env_cfg.naccdmax = D.NACCDMAX_PER_ENV
    env = D.DirectedLocomotionInsect(env_cfg)

    ppo_cfg = json.loads((run_dir / "ppo_config.json").read_text())
    net_cfg = ppo_cfg["network_factory"]
    obs = jax.jit(env.reset)(jax.random.PRNGKey(0)).obs
    nets = ppo_networks.make_ppo_networks(
        observation_size={k: v.shape for k, v in obs.items()},
        action_size=env.action_size,
        preprocess_observations_fn=(
            running_statistics.normalize
            if ppo_cfg.get("normalize_observations", True)
            else (lambda x, y: x)
        ),
        policy_hidden_layer_sizes=tuple(net_cfg["policy_hidden_layer_sizes"]),
        value_hidden_layer_sizes=tuple(net_cfg["value_hidden_layer_sizes"]),
        policy_obs_key=net_cfg.get("policy_obs_key", "state"),
        value_obs_key=net_cfg.get("value_obs_key", "state"),
    )
    params = model.load_params(str(run_dir / "params.pkl"))
    make_policy = ppo_networks.make_inference_fn(nets)
    return env, make_policy, params


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="run directory containing params.pkl + env_config.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stochastic", action="store_true", help="sample actions instead of the mean")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    print(f"loading {run_dir.name}")
    env, make_policy, params = load_run(run_dir)
    policies = {
        True: jax.jit(make_policy(params, deterministic=True)),
        False: jax.jit(make_policy(params, deterministic=False)),
    }
    jit_reset = jax.jit(env.reset)
    jit_step = jax.jit(env.step)

    @jax.jit
    def new_target(state, rng):
        info = dict(state.info)
        xy = state.data.xpos[env.torso_body_id, :2]
        info["target"] = env._sample_target(rng, xy)
        _, _, info["prev_dist"] = env._head_bearing(state.data, info["target"])
        data = env._write_target_marker(state.data, info["target"])
        return state.replace(data=data, info=info)

    mj_model = env.mj_model
    mj_data = mujoco.MjData(mj_model)

    def mirror(state):
        mj_data.qpos[:] = np.asarray(state.data.qpos)
        mj_data.qvel[:] = np.asarray(state.data.qvel)
        mj_data.mocap_pos[:] = np.asarray(state.data.mocap_pos)
        mj_data.time = float(state.data.time)
        mujoco.mj_forward(mj_model, mj_data)

    ui = {"paused": False, "reset": False, "target": False,
          "deterministic": not args.stochastic}

    def key_callback(key: int) -> None:
        if key == 32:            # space
            ui["paused"] = not ui["paused"]
        elif key == ord("R"):
            ui["reset"] = True
        elif key == ord("N"):
            ui["target"] = True
        elif key == ord("S"):
            ui["deterministic"] = not ui["deterministic"]
            print("policy:", "deterministic" if ui["deterministic"] else "stochastic")

    rng = jax.random.PRNGKey(args.seed)
    rng, r = jax.random.split(rng)
    state = jit_reset(r)
    print("compiling (first step takes a few seconds)...")
    act, _ = policies[True](state.obs, r)
    jit_step(state, act)

    reached_total, ep_reached, t_ep = 0, 0, 0.0
    mirror(state)
    print("keys: Space pause | R reset | N new target | S stochastic toggle")
    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=key_callback) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.torso_body_id
        viewer.cam.distance = 2.5
        viewer.cam.elevation = -30
        while viewer.is_running():
            tick = time.perf_counter()
            if ui["reset"]:
                ui["reset"] = False
                rng, r = jax.random.split(rng)
                state = jit_reset(r)
                ep_reached, t_ep = 0, 0.0
            if ui["target"]:
                ui["target"] = False
                rng, r = jax.random.split(rng)
                state = new_target(state, r)
            if not ui["paused"]:
                rng, r = jax.random.split(rng)
                act, _ = policies[ui["deterministic"]](state.obs, r)
                state = jit_step(state, act)
                t_ep += env.dt
                if float(state.metrics["reached"]) > 0:
                    ep_reached += 1; reached_total += 1
                    print(f"target reached  ({ep_reached} this run, t={t_ep:.1f}s)")
                if bool(state.done):
                    print(f"robot flipped after {t_ep:.1f}s, {ep_reached} targets — resetting")
                    rng, r = jax.random.split(rng)
                    state = jit_reset(r)
                    ep_reached, t_ep = 0, 0.0
            with viewer.lock():
                mirror(state)
            # NOT inside viewer.lock(): set_texts takes the same (non-
            # reentrant) simulate mutex and would deadlock the window.
            if hasattr(viewer, "set_texts"):
                viewer.set_texts((
                    mujoco.mjtFontScale.mjFONTSCALE_150,
                    mujoco.mjtGridPos.mjGRID_TOPLEFT,
                    "targets\ntime\ncore z",
                    f"{ep_reached}\n{t_ep:.1f}s\n{mj_data.xpos[env.torso_body_id, 2]:.2f} m",
                ))
            viewer.sync()
            dt_left = env.dt / args.speed - (time.perf_counter() - tick)
            if dt_left > 0:
                time.sleep(dt_left)


if __name__ == "__main__":
    main()
