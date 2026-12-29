"""Run algorithms with their own search loop, i.e. a search(problem) function instead of build(ctx).

Only the loop is theirs. The DC load flow, the repertoire and the results file are the same as for MAP-Elites.
"""

import time
from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from fsspec.implementations.local import LocalFileSystem
from toop_engine_dc_solver.jax.types import int_max
from toop_engine_topology_optimizer.dc.algorithm_loader import load_algorithm
from toop_engine_topology_optimizer.dc.ga_helpers import MixingEmitterState
from toop_engine_topology_optimizer.dc.genetic_functions.genotype import Genotype
from toop_engine_topology_optimizer.dc.main import CLIArgs, write_summary
from toop_engine_topology_optimizer.dc.repertoire.discrete_me_repertoire import add_to_repertoire
from toop_engine_topology_optimizer.dc.worker.optimizer import initialize_optimization
from toop_engine_topology_optimizer.interfaces.messages.dc_params import DCOptimizerParameters


class Plan(NamedTuple):
    """One switching plan."""

    splits: Sequence[int] = ()
    """Split numbers from problem.splits, at most one per substation"""

    disconnections: Sequence[int] = ()
    """Numbers of the disconnected branches, from 0 to problem.n_disconnectable - 1"""


class Problem:
    """The grid and the DC load flow, as seen by an algorithm with its own loop."""

    def __init__(self, args: CLIArgs) -> None:
        jax.config.update("jax_enable_x64", True)
        self._args = args
        # Set up as for MAP-Elites, only its search loop is not used
        self._data, _, _ = initialize_optimization(
            params=DCOptimizerParameters(
                ga_config=args.ga_config.model_copy(update={"algorithm": "map_elites", "algorithm_params": {}}),
                loadflow_solver_config=args.lf_config,
            ),
            optimization_id="own_loop",
            static_information_files=args.fixed_files,
            processed_gridfile_fs=LocalFileSystem(),
        )
        jax_data = self._data.jax_data
        self._repertoire = jax_data.repertoire
        self._n_scored = int(jax_data.emitter_state.total_branch_combis)
        self._n_failed = int(jax_data.emitter_state.total_num_splits)
        self._n_batches = 0

        self.seed: int = args.ga_config.random_seed
        self.params: dict = args.ga_config.algorithm_params
        self.batch_size: int = args.lf_config.batch_size
        # Taken from the repertoire, as ToOp lowers the limits on grids with few substations
        genotypes = self._repertoire.genotypes
        self.max_num_splits: int = genotypes.action_index.shape[-1]
        self.max_num_disconnections: int = genotypes.disconnections.shape[-1]
        self.n_disconnectable: int = int(jax_data.dynamic_informations[0].disconnectable_branches.shape[0])
        self.unsplit_fitness: float = self._data.initial_fitness

        # The available splits per substation, without the "do nothing" ones
        action_set = jax_data.dynamic_informations[0].action_set
        self._substation = np.asarray(action_set.substation_correspondence)
        is_split = ~np.asarray(action_set.unsplit_action_mask)
        self.splits: dict[int, list[int]] = {
            int(sub): np.flatnonzero(is_split & (self._substation == sub)).tolist()
            for sub in np.unique(self._substation[is_split])
        }

        scoring_function = self._data.algo._scoring_function

        @jax.jit
        def score_batch(repertoire, genotypes, is_plan, key, dynamic_informations):  # noqa: ANN001, ANN202
            fitness, descriptors, metrics, info, _, genotypes = scoring_function(genotypes, key, dynamic_informations)
            repertoire = add_to_repertoire(
                repertoire, genotypes, descriptors, jnp.where(is_plan, fitness, -jnp.inf), metrics
            )
            return repertoire, fitness, metrics, info["n_split_grids"]

        self._score_batch = score_batch
        self._start = time.time()

    def time_left(self) -> float:
        """Return the seconds left for the search."""
        return self._args.ga_config.runtime_seconds - (time.time() - self._start)

    def score(self, plans: Sequence[Plan]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Score plans with ToOp's DC load flow and keep the good ones for the AC check.

        Parameters
        ----------
        plans : Sequence[Plan]
            Any number of plans. A multiple of batch_size is fastest.

        Returns
        -------
        np.ndarray
            The fitness of each plan, higher is better. -inf if the plan does not work, e.g. it cuts the grid in two
        dict[str, np.ndarray]
            Every metric ToOp computes, with one row per plan
        """
        plans = [Plan(*plan) for plan in plans]
        for plan in plans:
            self._check(plan)

        fitnesses, metrics = [], []
        for start in range(0, len(plans), self.batch_size):
            batch = plans[start : start + self.batch_size]
            n = len(batch)
            self._repertoire, fitness, batch_metrics, n_failed = self._score_batch(
                self._repertoire,
                self._genotypes(batch),
                jnp.arange(self.batch_size) < n,
                self._data.jax_data.random_key,
                self._data.jax_data.dynamic_informations,
            )
            fitness = np.asarray(fitness)[:n]
            fitnesses.append(np.where(np.isfinite(fitness), fitness, -np.inf))
            metrics.append({name: np.asarray(value)[:n] for name, value in batch_metrics.items()})
            self._n_scored += n
            self._n_failed += int(n_failed)
            self._n_batches += 1
            if self._n_batches % self._args.ga_config.iterations_per_epoch == 0:
                self.save(final=False)  # as often as ToOp does, for progress.csv

        if not plans:
            return np.array([]), {}
        return np.concatenate(fitnesses), {name: np.concatenate([m[name] for m in metrics]) for name in metrics[0]}

    def save(self, final: bool) -> dict:
        """Write the kept plans in ToOp's own results format. run_own_loop calls this at the end of the search."""
        counters = MixingEmitterState(
            total_branch_combis=jnp.array(self._n_scored),
            total_inj_combis=jnp.array(self._n_scored),
            total_num_splits=jnp.array(self._n_failed),
        )
        return write_summary(
            optimizer_data=self._data,
            repertoire=self._repertoire,
            emitter_state=counters,
            iteration=self._n_batches,
            folder=self._args.stats_dir,
            cli_args=self._args,
            processed_gridfile_fs=LocalFileSystem(),
            final_results=final,
        )

    def _check(self, plan: Plan) -> None:
        """Stop if a plan is not allowed, as ToOp would silently score something else."""
        if len(plan.splits) > self.max_num_splits or len(plan.disconnections) > self.max_num_disconnections:
            raise ValueError(
                f"{plan} is too long: at most {self.max_num_splits} splits and {self.max_num_disconnections} disconnections"
            )
        if not all(0 <= split < len(self._substation) for split in plan.splits):
            raise ValueError(f"{plan} has a split that does not exist, see problem.splits")
        if len({self._substation[split] for split in plan.splits}) < len(plan.splits):
            raise ValueError(f"{plan} splits the same substation twice")
        if not all(0 <= branch < self.n_disconnectable for branch in plan.disconnections):
            raise ValueError(f"{plan} disconnects a branch that does not exist")
        if len(set(plan.disconnections)) < len(plan.disconnections):
            raise ValueError(f"{plan} disconnects the same branch twice")

    def _genotypes(self, batch: list[Plan]) -> Genotype:
        """Convert at most batch_size plans to ToOp's format, filled up with empty plans."""
        splits = np.full((self.batch_size, self.max_num_splits), int_max(), dtype=int)
        disconnections = np.full((self.batch_size, self.max_num_disconnections), int_max(), dtype=int)
        for i, plan in enumerate(batch):
            # Sorted as in mutate, for the uniqueness check
            splits[i, : len(plan.splits)] = sorted(plan.splits)
            disconnections[i, : len(plan.disconnections)] = sorted(plan.disconnections)
        # The PST taps, if any, stay as in the unsplit grid (the first plan in the repertoire)
        taps = jax.tree_util.tree_map(
            lambda x: jnp.repeat(x[:1], self.batch_size, axis=0),
            self._data.jax_data.repertoire.genotypes.nodal_injections_optimized,
        )
        return Genotype(
            action_index=jnp.asarray(splits),
            disconnections=jnp.asarray(disconnections),
            nodal_injections_optimized=taps,
        )


def run_own_loop(args: CLIArgs) -> dict:
    """Run an algorithm that has a search(problem) function. The counterpart of dc.main.main.

    Parameters
    ----------
    args : CLIArgs
        The same arguments as for dc.main.main, with the algorithm name in ga_config.algorithm

    Returns
    -------
    dict
        The final results of the optimization, in the same format as dc.main.main
    """
    algorithm = load_algorithm(args.ga_config.algorithm)
    problem = Problem(args)
    algorithm.search(problem)
    return problem.save(final=True)
