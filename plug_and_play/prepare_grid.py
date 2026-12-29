# ruff: noqa: T201
"""Turn a grid file into the folder ToOp needs. run.py does this by itself the first time a grid is used.

ToOp's importer expects grids with real substations. Standard test cases (IEEE, PGLib) only have buses, so
every bus gets a second busbar joined by a closed coupler, as ToOp does for its own IEEE 57 example. Splitting
a substation then means opening the coupler and moving some branches to the second busbar.
"""

import datetime
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pypowsybl
from fsspec.implementations.dirfs import DirFileSystem
from toop_engine_dc_solver.example_grids import save_artificial_limits, save_nminus1_definition_from_masks
from toop_engine_dc_solver.preprocess.convert_to_jax import load_grid
from toop_engine_grid_helpers.powsybl.example_grids import create_busbar_b_in_ieee, extract_bus_group_info_powsybl
from toop_engine_grid_helpers.powsybl.loadflow_parameters import CGMES_DISTRIBUTED_SLACK
from toop_engine_grid_helpers.powsybl.powsybl_helpers import load_lf_params_from_fs, save_lf_params_to_fs
from toop_engine_interfaces.folder_structure import NETWORK_MASK_NAMES, PREPROCESSING_PATHS
from toop_engine_interfaces.messages.preprocess.preprocess_commands import PreprocessParameters

MIN_BRANCHES = 4  # only substations with at least this many branches can be split
MAX_SPLITS_PER_SUBSTATION = 256  # how many different splits to keep for each substation


def check_grid(net: pypowsybl.network.Network) -> None:
    """Stop with a clear message if this script cannot handle the grid."""
    if (net.get_voltage_levels(attributes=["topology_kind"])["topology_kind"] == "NODE_BREAKER").any():
        raise ValueError("This grid already has real substations (node-breaker). Prepare it with ToOp's own importer.")
    if net.get_operational_limits().empty:
        raise ValueError("This grid has no line limits, so nothing can be overloaded. Add limits first.")


def substations_to_split(net: pypowsybl.network.Network) -> set[str]:
    """Return the buses with enough branches to split, without the one holding the largest generator."""
    ends = ["bus_breaker_bus1_id", "bus_breaker_bus2_id"]
    branches = Counter()
    for table in (net.get_lines(attributes=ends), net.get_2_windings_transformers(attributes=ends)):
        branches.update(table[ends].to_numpy().ravel())

    generators = net.get_generators(attributes=["bus_breaker_bus_id", "max_p"])
    largest = generators.sort_values("max_p").iloc[-1]["bus_breaker_bus_id"]
    buses = net.get_bus_breaker_view_buses()["bus_id"]
    return {view_bus for bus, view_bus in buses.items() if branches[bus] >= MIN_BRANCHES and bus != largest}


def slack_bus(net: pypowsybl.network.Network) -> str:
    """Return the slack bus ToOp will use, which can never be split."""
    slack = net.get_extensions("slackTerminal")
    if not slack.empty:
        return slack.iloc[0].bus_id
    return pypowsybl.loadflow.run_dc(net, CGMES_DISTRIBUTED_SLACK)[0].reference_bus_id


def save_masks(net: pypowsybl.network.Network, folder: Path, to_split: set[str]) -> None:
    """Save which elements are monitored, taken out in N-1, disconnectable and splittable."""
    folder.mkdir(parents=True)
    lines = np.ones(len(net.get_lines()), dtype=bool)
    trafos = np.ones(len(net.get_2_windings_transformers()), dtype=bool)
    masks = {
        "line_for_nminus1": lines,
        "line_for_optimized": lines,
        "line_disconnectable": lines,
        "trafo_for_nminus1": trafos,
        "trafo_for_optimized": trafos,
        "generator_for_nminus1": np.zeros(len(net.get_generators()), dtype=bool),
        "relevant_subs": np.array([bus in to_split for bus in net.get_buses().index]),
    }
    for name, mask in masks.items():
        np.save(folder / NETWORK_MASK_NAMES[name], mask)


def prepare_grid(grid_file: Path) -> None:
    """Prepare grid_file and save the result in toop/ next to it."""
    print(f"Preparing {grid_file.parent.name} (only needed once) ...", flush=True)
    net = pypowsybl.network.load(str(grid_file))
    check_grid(net)
    # ToOp picks splits at random for substations with too many, so fix the seed to get the same grid everywhere
    np.random.seed(0)

    # Work in a separate folder, so an interrupted run is not mistaken for a finished one
    out = grid_file.parent / "toop_unfinished"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()

    pypowsybl.loadflow.run_dc(net, CGMES_DISTRIBUTED_SLACK)
    to_split = substations_to_split(net)  # counted before the second busbars are added
    create_busbar_b_in_ieee(net)
    pypowsybl.loadflow.run_dc(net, CGMES_DISTRIBUTED_SLACK)
    net.save(out / PREPROCESSING_PATHS["grid_file_path_powsybl"])
    save_masks(net, out / PREPROCESSING_PATHS["masks_path"], to_split - {slack_bus(net)})

    start = out / PREPROCESSING_PATHS["start_datetime_info_file_path"]
    start.parent.mkdir(parents=True, exist_ok=True)
    start.write_text(str(datetime.datetime.now()))
    extract_bus_group_info_powsybl(net, out)
    out_fs = DirFileSystem(str(out))
    lf_params_file = Path(PREPROCESSING_PATHS["loadflow_parameters_file_path"])
    save_lf_params_to_fs(CGMES_DISTRIBUTED_SLACK, out_fs, lf_params_file)
    save_nminus1_definition_from_masks(out)
    save_artificial_limits(out)

    load_grid(
        data_folder_dirfs=out_fs,
        pandapower=False,
        parameters=PreprocessParameters(
            action_set_clip=MAX_SPLITS_PER_SUBSTATION, enable_bb_outage=False, bb_outage_as_nminus1=False
        ),
        lf_params=load_lf_params_from_fs(out_fs, lf_params_file),
    )

    finished = grid_file.parent / "toop"
    shutil.rmtree(finished, ignore_errors=True)
    out.rename(finished)
