"""Turn one eval snapshot of a finished run into a restorable parent run.

Writes OUT_DIR/params.pkl (the (normalizer, policy, value) tuple at the
snapshot closest to --step) and OUT_DIR/training_history.json cut at that
step, so `directed_locomotion_ppo_jax.py --restore-params OUT_DIR/params.pkl`
records the right step offset in restored_from.json.

    python extract_snapshot.py RUN_DIR OUT_DIR --step 200000000
"""

import argparse
import json
from pathlib import Path

from brax.io import model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--step", type=int, required=True)
    a = p.parse_args()

    snaps = model.load_params(str(a.run_dir / "params_snapshots.pkl"))
    step, params = min(snaps, key=lambda sp: abs(sp[0] - a.step))
    hist = json.loads((a.run_dir / "training_history.json").read_text())
    k = sum(1 for s in hist["steps"] if s <= step)
    cut = {key: v[:k] for key, v in hist.items() if isinstance(v, list)}

    a.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_params(str(a.out_dir / "params.pkl"), params)
    (a.out_dir / "training_history.json").write_text(json.dumps(cut, indent=2))
    (a.out_dir / "source.json").write_text(json.dumps(
        {"run_dir": str(a.run_dir), "snapshot_step": int(step)}, indent=2))
    print(f"{a.run_dir.name}: snapshot at step {step} -> {a.out_dir}")


if __name__ == "__main__":
    main()
