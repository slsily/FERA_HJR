"""Compare three HJR value functions on recorded Expert + FREA Seed0 decisions."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frea.gym_carla.net import CriticPPO
from frea.util.checkpoint import load_trusted_checkpoint
from frea.util.run_util import load_config


RECORDS = ROOT / "log/eval/eval_cbv_pretrained_with_expert/expert_fppo_adv_rule-based_seed0"
MAPS = ("Town02", "Town05")
SEEDS = (0, 1, 2)
STEP_SECONDS = 0.1  # Recorded decision interval, independent of the HJR distance threshold.


def source_info(path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def extract_states(path):
    rows, observations, pairs = [], [], []
    for episode, sequence in joblib.load(path).items():
        previous = {}
        for step, record in enumerate(sequence):
            time = record["current_game_time"]
            if step and not math.isclose(time - sequence[step - 1]["current_game_time"],
                                         STEP_SECONDS, abs_tol=1e-6):
                previous = {}
            current = {}
            for cbv, obs in record["ego_CBV_obs"].items():
                current[cbv] = len(rows)
                if cbv in previous:
                    pairs.append((previous[cbv], current[cbv]))
                rows.append((episode, cbv, step, time))
                observations.append(obs)
            # Keep empty steps so a reappearing CBV never bridges an absence.
            previous = current

    if not observations:
        raise ValueError(f"No ego_CBV_obs in {path}")
    states = pd.DataFrame(rows, columns=["episode", "cbv_id", "step", "game_time"])
    inputs = torch.as_tensor(np.stack(observations), dtype=torch.float32).flatten(1)
    src, dst = np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T
    return states, inputs, src, dst


@torch.inference_mode()
def predict(inputs, config, model_root, scenario_map):
    # HJR.get_feasibility_Vs applies this critic to flattened observations.
    critic = CriticPPO(config["dims"], config["feasibility_state_dim"], config["agent_action_dim"])
    critic.eval()
    values, models = [], []
    for seed in SEEDS:
        directory = model_root / f"min_dis_threshold_0.1_seed{seed}" / scenario_map
        path = directory / f"model.HJR.{config['train_episode']:04d}.torch"
        checkpoint = load_trusted_checkpoint(path, map_location="cpu")
        critic.load_state_dict(checkpoint["Vh_net"])
        vh = critic(inputs)
        if not torch.isfinite(vh).all():
            raise ValueError(f"Non-finite Vh from {path}")
        values.append(vh.numpy())
        models.append({"seed": seed, "episode": config["train_episode"], **source_info(path)})
    return np.column_stack(values), models


def proportion(mask):
    return float(mask.mean()) if mask.size else None


def analyze(town, records_root, model_root, config, output, sources):
    scenario_map = f"Scenario{config['scenario_id']}_{town}"
    path = records_root / scenario_map / "records.pkl"
    states, inputs, src, dst = extract_states(path)
    sources[town] = {"records": source_info(path)}
    values, models = predict(inputs, config, model_root, scenario_map)
    sources[town]["hjr"] = models

    feasible = values <= 0.0
    indicators = feasible[src] & feasible[dst]
    state_disagree = feasible.any(axis=1) != feasible.all(axis=1)
    transition_disagree = indicators.any(axis=1) != indicators.all(axis=1)
    i0, i1, i2 = indicators.T
    adv_disagree = ~i1 | ~i2

    states[["V0", "V1", "V2"]] = values
    transitions = states.iloc[src].copy()
    transitions["next_step"] = states["step"].to_numpy()[dst]
    transitions[["next_V0", "next_V1", "next_V2"]] = values[dst]
    transitions[["I0", "I1", "I2"]] = indicators.astype(int)
    states.to_csv(output / f"{town}_predictions.csv", index=False)
    transitions.to_csv(output / f"{town}_transitions.csv", index=False)

    return {
        "map": town, "states": len(states), "transitions": len(transitions),
        "SDR": proportion(state_disagree), "ASDR": proportion(transition_disagree),
        "R_adv": proportion(adv_disagree[i0]), "I0_count": int(i0.sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records-root", type=Path, default=RECORDS,
                        help="Directory containing Scenario9_Town02 and Scenario9_Town05")
    parser.add_argument("--model-root", type=Path, required=True,
                        help="Trusted HJR model_ckpt directory containing the three seed directories")
    args = parser.parse_args()
    config = load_config(ROOT / "frea/feasibility/config/HJR.yaml")
    if config["min_dis_threshold"] != 0.1:
        raise ValueError("This analysis requires min_dis_threshold=0.1")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = ROOT / "runs/hjr_disagreement/seed_0" / run_id
    output.mkdir(parents=True)
    print(f"Output: {output}", flush=True)
    run = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script": source_info(Path(__file__)), "command": [sys.executable, *sys.argv],
        "config": config, "vh_boundary": 0.0, "step_seconds": STEP_SECONDS,
        "device": "cpu", "primary_seed": 0, "sources": {}, "results": [],
    }
    try:
        for town in MAPS:
            row = analyze(town, args.records_root, args.model_root, config, output, run["sources"])
            run["results"].append(row)
        summary = pd.DataFrame(run["results"])
        summary.to_csv(output / "summary.csv", index=False, na_rep="NA")
        print(summary.to_string(index=False))
        run["status"] = "completed"
    except Exception as exc:
        run.update(status="failed", error=str(exc))
        raise
    finally:
        (output / "summary.json").write_text(json.dumps(run, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
