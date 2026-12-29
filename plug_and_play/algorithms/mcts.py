"""Monte Carlo tree search (MCTS): STARTER FILE, the tree search is not written yet.

MCTS builds a plan one split at a time and remembers which choices led to good plans. The tree grows
during the search, which does not work inside ToOp's compiled loop, so this file has its own loop.

As it stands every choice is random.
"""

import numpy as np
import structlog
from toop_engine_topology_optimizer.dc.algorithm_loader.own_loop import Plan, Problem

logger = structlog.get_logger(__name__)


def build_plan(problem: Problem, rng: np.random.Generator) -> Plan:
    """Build one plan, one split at a time."""
    substations = list(problem.splits)
    n_splits = rng.integers(1, min(problem.max_num_splits, len(substations)) + 1)
    splits = []
    for _ in range(n_splits):
        # TODO: choose with the tree (e.g. the UCT rule) instead of at random
        substation = substations.pop(rng.integers(len(substations)))
        splits.append(int(rng.choice(problem.splits[substation])))
    return Plan(splits)


def search(problem: Problem) -> None:
    """Build and score plans until the time is up."""
    logger.warning("mcts is a starter file: the tree search is not written yet")
    rng = np.random.default_rng(problem.seed)
    while problem.time_left() > 0:
        plans = [build_plan(problem, rng) for _ in range(problem.batch_size)]
        _fitness, _metrics = problem.score(plans)
        # TODO: use the fitness of each plan to update the tree
