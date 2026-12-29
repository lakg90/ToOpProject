"""Load the search algorithm (emitter) named in ga_config.algorithm.

Algorithms are the files in plug_and_play/algorithms at the top of the repository: the file name is the
algorithm name. The file must have a build(ctx) function, or a search(problem) function if the algorithm
needs its own loop (see own_loop.py). map_elites is always available, so ToOp behaves as before if that
folder is missing.
"""

import importlib.util
import os
from pathlib import Path
from types import ModuleType

from qdax.core.emitters.emitter import Emitter
from toop_engine_topology_optimizer.dc.algorithm_loader.context import Context
from toop_engine_topology_optimizer.dc.algorithm_loader.memory import EmitterWithMemory, MemoryState
from toop_engine_topology_optimizer.dc.ga_helpers import TrackingMixingEmitter

__all__ = [
    "Context",
    "EmitterWithMemory",
    "MemoryState",
    "algorithms_folder",
    "available",
    "build_algorithm",
    "has_own_loop",
    "load_algorithm",
]


def algorithms_folder() -> Path:
    """Return the folder with one file per algorithm. Can be changed with the TOOP_ALGORITHMS_DIR variable."""
    if "TOOP_ALGORITHMS_DIR" in os.environ:
        return Path(os.environ["TOOP_ALGORITHMS_DIR"])
    return Path(__file__).resolve().parents[6] / "plug_and_play" / "algorithms"


def available() -> list[str]:
    """Return the names of all algorithms that can be chosen."""
    folder = algorithms_folder()
    names = {p.stem for p in folder.glob("*.py") if not p.stem.startswith("_") and p.stem != "template"}
    return sorted(names | {"map_elites"})


def load_algorithm(name: str) -> ModuleType:
    """Load the file of the named algorithm.

    Parameters
    ----------
    name : str
        The name of a file in the algorithms folder

    Returns
    -------
    ModuleType
        The loaded file, with either a build or a search function

    Raises
    ------
    ValueError
        If no algorithm with that name exists, or its file has not exactly one of the two functions
    """
    path = algorithms_folder() / f"{name}.py"
    if not path.exists():
        raise ValueError(f"Unknown algorithm {name!r}. Available: {available()}")
    spec = importlib.util.spec_from_file_location(f"plug_and_play_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if hasattr(module, "build") == hasattr(module, "search"):
        raise ValueError(f"{path} must have either a build(ctx) or a search(problem) function")
    return module


def has_own_loop(name: str) -> bool:
    """Return True if the named algorithm runs its own loop, so has search(problem) instead of build(ctx)."""
    if name == "map_elites":
        return False
    return hasattr(load_algorithm(name), "search")


def build_algorithm(name: str, ctx: Context) -> Emitter:
    """Build the emitter for the named algorithm.

    Parameters
    ----------
    name : str
        The value of ga_config.algorithm, the name of a file in the algorithms folder
    ctx : Context
        What the algorithm needs to know about the problem

    Returns
    -------
    Emitter
        The emitter that suggests new topologies

    Raises
    ------
    ValueError
        If no algorithm with that name exists, or it needs its own loop
    """
    if name == "map_elites" and not (algorithms_folder() / "map_elites.py").exists():
        return TrackingMixingEmitter(ctx.mutate_fn, ctx.crossover_fn, ctx.crossover_mutation_ratio, ctx.batch_size)
    module = load_algorithm(name)
    if not hasattr(module, "build"):
        raise ValueError(f"{name!r} has its own loop. Run it with plug_and_play/run.py")
    return module.build(ctx)
