# ruff: noqa: E402, T201, S607
"""Run grids with algorithms and collect the results in one table.

Edit the settings below, then from the repository folder run:

    uv run python plug_and_play/run.py

Each run is ToOp's DC optimisation with the chosen algorithm, followed by ToOp's AC check on the best
plans. Results go to plug_and_play/results/<date and time>/:

    runs.csv        one row per grid, algorithm and seed
    candidates.csv  one row per plan sent to the AC check, with the rejection reason
    progress.csv    best DC overload found so far against time, for every run
    settings.json   the settings and code version used
"""

# ---------------------------------------------------------------- settings
GRIDS = [
    "ieee57_k12",  # folder names from plug_and_play/grids, or full paths of grids ToOp has already prepared
]
ALGORITHMS = ["map_elites", "random_search"]  # file names from plug_and_play/algorithms
SEEDS = 3  # runs per grid and algorithm
SECONDS = 60  # DC search time per run
AC_PLANS = 10  # how many of the best DC plans go to the AC check
# -------------------------------------------------------------------------

import json
import shutil
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd
import structlog
from omegaconf import DictConfig
from prepare_grid import prepare_grid
from toop_engine_topology_optimizer.ac.scoring_functions import evaluate_acceptance
from toop_engine_topology_optimizer.benchmark.benchmark_utils import (
    perform_ac_analysis,
    run_dc_optimization_stage,
    set_environment_variables,
    suppress_jax_logs,
)
from toop_engine_topology_optimizer.dc.algorithm_loader import available, has_own_loop
from toop_engine_topology_optimizer.dc.algorithm_loader.own_loop import run_own_loop
from toop_engine_topology_optimizer.dc.main import CLIArgs
from toop_engine_topology_optimizer.interfaces.messages.results import Metrics

OVERLOAD = "overload_energy_artificial_limit_n_1"
GRIDS_FOLDER = Path(__file__).resolve().parent / "grids"
RESULTS = Path(__file__).resolve().parent / "results"


def available_grids() -> list[str]:
    """Return the names of the grids in plug_and_play/grids."""
    return sorted(p.parent.name for p in GRIDS_FOLDER.glob("*/grid.xiidm"))


def grid_data_folder(grid: str) -> Path:
    """Find the prepared data of a grid. Grids in plug_and_play/grids are prepared the first time."""
    if grid in available_grids():
        grid_file = GRIDS_FOLDER / grid / "grid.xiidm"
        prepared = GRIDS_FOLDER / grid / "toop" / "static_information.hdf5"
        # Prepare again if the grid file has been replaced
        if not prepared.exists() or prepared.stat().st_mtime < grid_file.stat().st_mtime:
            prepare_grid(grid_file)
        return prepared.parent

    # Otherwise a path: the folder holding static_information.hdf5, or its parent with a toop/ subfolder
    folder = Path(grid).expanduser().resolve()
    if (folder / "toop" / "static_information.hdf5").exists():
        folder = folder / "toop"
    if not (folder / "static_information.hdf5").exists():
        raise FileNotFoundError(f"No grid {grid!r}. Available: {available_grids()}, or the path of a prepared grid")
    return folder


def load_metrics(path: Path) -> Metrics:
    """Read an AC metrics file written by ToOp's AC stage."""
    data = json.loads(path.read_text())
    return Metrics(fitness=data["fitness"], extra_scores=data["extra_scores"])


def read_progress(stats_dir: Path, start: float) -> list[dict]:
    """Best DC overload so far after each epoch, from the snapshots ToOp writes during the search."""
    rows = []
    for path in stats_dir.glob("res_*.json"):
        snapshot = json.loads(path.read_text())
        rows.append({"seconds": round(path.stat().st_mtime - start, 2), "best_dc_overload": -snapshot["max_fitness"]})
    return sorted(rows, key=lambda r: r["seconds"])


def run_own_loop_stage(dc_config: DictConfig, run_dir: Path) -> None:
    """Do the same as ToOp's run_dc_optimization_stage, for an algorithm with its own loop."""
    set_environment_variables(dc_config)
    args = CLIArgs(
        ga_config=dict(dc_config.ga_config), fixed_files=tuple(dc_config.fixed_files), stats_dir=dc_config.stats_dir
    )
    (run_dir / "res.json").write_text(json.dumps(run_own_loop(args), indent=2, default=str))


def run_one(data_folder: Path, algorithm: str, seed: int, run_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    """One DC optimisation and AC check. Returns the rows for runs.csv, candidates.csv and progress.csv."""
    dc_config = DictConfig(
        {
            "task_name": f"{algorithm}_{seed}",
            "fixed_files": [str(data_folder / "static_information.hdf5")],
            "double_precision": None,
            "tensorboard_dir": str(run_dir / "tensorboard"),
            "stats_dir": str(run_dir / "stats"),
            "summary_frequency": None,
            "checkpoint_frequency": None,
            "num_cuda_devices": 1,
            "omp_num_threads": 1,
            "xla_force_host_platform_device_count": None,
            "lf_config": {"distributed": False},
            "ga_config": {"runtime_seconds": SECONDS, "random_seed": seed, "algorithm": algorithm},
        }
    )
    ac_config = DictConfig(
        {"n_processes": 1, "k_best_topos": AC_PLANS, "critical_voltage_jump_percent": 5.0, "critical_va_diff_degree": 20.0}
    )

    start = time.time()
    if has_own_loop(algorithm):
        run_own_loop_stage(dc_config, run_dir)
    else:
        run_dc_optimization_stage(dc_config, run_dir)
    dc_seconds = time.time() - start
    perform_ac_analysis(data_folder, run_dir, ac_validation_cfg=ac_config)
    ac_seconds = time.time() - start - dc_seconds
    progress = read_progress(run_dir / "stats", start)
    shutil.rmtree(run_dir / "stats", ignore_errors=True)  # per-epoch snapshots, not needed any more

    # ToOp's AC stage only logs whether a plan passes, so it is worked out again here with ToOp's own rule
    res = json.loads((run_dir / "res.json").read_text())
    best_topos = sorted(res["best_topos"], key=lambda t: t["metrics"]["fitness"], reverse=True)
    unsplit = load_metrics(run_dir / "unsplit_ac_metrics.json")
    candidates = []
    for i in range(min(AC_PLANS, len(best_topos))):
        ac = load_metrics(run_dir / f"topology_{i}" / "ac_metrics.json")
        rejection = evaluate_acceptance(metrics_split=ac, metrics_unsplit=unsplit)
        candidates.append(
            {
                "rank": i,
                "splits": len(best_topos[i].get("actions") or []),
                "disconnections": len(best_topos[i].get("disconnections") or []),
                "dc_overload": -best_topos[i]["metrics"]["fitness"],
                "ac_overload": ac.extra_scores.get(OVERLOAD),
                "passed_ac": rejection is None,
                "rejection_reason": "" if rejection is None else rejection.criterion,
            }
        )

    # res.json holds one plan per map cell that beats the unsplit grid
    n_cells = 1
    for descriptor in res["args"]["ga_config"]["me_descriptors"]:
        n_cells *= descriptor["num_cells"]
    improvements = [t["metrics"]["fitness"] - res["initial_fitness"] for t in res["best_topos"]]

    passed = [c for c in candidates if c["passed_ac"]]
    run = {
        "sent_to_ac": len(candidates),
        "passed_ac": len(passed),
        "best_ac_overload_passed": min((c["ac_overload"] for c in passed), default=None),
        "ac_overload_unsplit": unsplit.extra_scores.get(OVERLOAD),
        "dc_overload_best": min((c["dc_overload"] for c in candidates), default=None),
        "dc_overload_unsplit": -res["initial_fitness"],
        "dc_plans_scored": res["total_branch_combis"],
        "dc_plans_per_second": round(res["total_branch_combis"] / dc_seconds),
        "qd_score": sum(improvements),
        "coverage": len(improvements) / n_cells,
        "dc_seconds": round(dc_seconds, 1),
        "ac_seconds": round(ac_seconds, 1),
    }
    return run, candidates, progress


def code_version() -> str:
    """Return the git commit, so a result can be traced back to the code that made it."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        changed = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()
        return commit + (" + uncommitted changes" if changed else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(grids: list[str], algorithms: list[str], seeds: int, out: Path = RESULTS) -> Path:
    """Run every grid with every algorithm and seed. Returns the results folder."""
    unknown = [a for a in algorithms if a not in available()]
    if unknown:
        raise ValueError(f"Unknown algorithms {unknown}. Available: {available()}")
    folders = {grid: grid_data_folder(grid) for grid in grids}

    out = out / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out.mkdir(parents=True)
    settings = {"grids": grids, "algorithms": algorithms, "seeds": seeds, "seconds": SECONDS, "ac_plans": AC_PLANS}
    settings |= {"code_version": code_version(), "started": datetime.now().isoformat()}
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    runs, candidates, progress = [], [], []
    for data_folder in folders.values():
        name = data_folder.parent.name if data_folder.name == "toop" else data_folder.name
        for algorithm in algorithms:
            for seed in range(seeds):
                key = {"grid": name, "algorithm": algorithm, "seed": seed}
                print(f"{name}  {algorithm}  seed {seed} ...", flush=True)
                try:
                    run_dir = out / "runs" / name / algorithm / f"seed_{seed}"
                    row, cands, prog = run_one(data_folder, algorithm, seed, run_dir)
                    runs.append({**key, **row, "error": ""})
                    candidates += [{**key, **c} for c in cands]
                    progress += [{**key, **r} for r in prog]
                    print(f"    {row['passed_ac']} of {row['sent_to_ac']} plans passed AC", flush=True)
                except Exception as exc:  # keep going, and record what went wrong
                    runs.append({**key, "error": repr(exc)})
                    print(f"    FAILED: {exc!r}", flush=True)
                    traceback.print_exc()
                # write after every run, so a crash keeps what was done
                pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)
                pd.DataFrame(candidates).to_csv(out / "candidates.csv", index=False)
                pd.DataFrame(progress).to_csv(out / "progress.csv", index=False)

    print(f"\nResults in {out}")
    table = pd.DataFrame(runs)
    if "passed_ac" in table:
        columns = ["passed_ac", "sent_to_ac", "best_ac_overload_passed", "qd_score", "coverage", "dc_plans_per_second"]
        summary = table.groupby(["grid", "algorithm"])[columns].mean()
        print(summary.round(2).to_string())
    return out


if __name__ == "__main__":
    suppress_jax_logs()
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(30))  # warnings and errors only
    run(GRIDS, ALGORITHMS, SEEDS)
