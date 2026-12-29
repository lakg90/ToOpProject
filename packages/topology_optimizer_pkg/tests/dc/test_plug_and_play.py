import importlib.util
from pathlib import Path

import jax
import numpy as np
import pytest
from fsspec.implementations.local import LocalFileSystem
from toop_engine_topology_optimizer.dc.algorithm_loader import algorithms_folder, available, has_own_loop
from toop_engine_topology_optimizer.dc.algorithm_loader.own_loop import Plan, Problem, run_own_loop
from toop_engine_topology_optimizer.dc.main import CLIArgs, main
from toop_engine_topology_optimizer.dc.worker.optimizer import initialize_optimization, run_epoch
from toop_engine_topology_optimizer.interfaces.messages.dc_params import (
    BatchedMEParameters,
    DCOptimizerParameters,
    LoadflowSolverParameters,
)


EMITTERS = [name for name in available() if not has_own_loop(name)]
OWN_LOOPS = [name for name in available() if has_own_loop(name)]


def own_loop_args(tmp_path: Path, static_information_file: Path, algorithm: str = "mcts", **ga_config) -> CLIArgs:
    return CLIArgs(
        ga_config=BatchedMEParameters(algorithm=algorithm, **ga_config),
        lf_config=LoadflowSolverParameters(batch_size=8, max_num_disconnections=1),
        stats_dir=str(tmp_path / "stats"),
        fixed_files=(str(static_information_file),),
    )


def run_short(static_information_file: Path, algorithm: str, seed: int = 0) -> tuple:
    jax.config.update("jax_enable_x64", True)
    optimizer_data, _, _ = initialize_optimization(
        params=DCOptimizerParameters(
            ga_config=BatchedMEParameters(algorithm=algorithm, random_seed=seed, iterations_per_epoch=5),
            loadflow_solver_config=LoadflowSolverParameters(batch_size=8),
        ),
        optimization_id="test",
        static_information_files=(str(static_information_file),),
        processed_gridfile_fs=LocalFileSystem(),
    )
    optimizer_data = run_epoch(optimizer_data)
    return optimizer_data.jax_data.repertoire, optimizer_data.jax_data.emitter_state


def test_algorithms_folder_found() -> None:
    assert algorithms_folder().is_dir()
    assert {"map_elites", "random_search", "local_search", "cma_me"} <= set(available())


@pytest.mark.parametrize("algorithm", EMITTERS)
def test_algorithm_runs(static_information_file: Path, algorithm: str) -> None:
    repertoire, emitter_state = run_short(static_information_file, algorithm)
    assert np.isfinite(np.asarray(repertoire.fitnesses)).any()
    # 6 batches of 8: one at initialisation, then 5 iterations
    assert int(emitter_state.total_branch_combis) == 48


@pytest.mark.parametrize("algorithm", EMITTERS)
def test_algorithm_same_seed_same_result(static_information_file: Path, algorithm: str) -> None:
    first, _ = run_short(static_information_file, algorithm, seed=3)
    second, _ = run_short(static_information_file, algorithm, seed=3)
    np.testing.assert_array_equal(first.genotypes.action_index, second.genotypes.action_index)
    np.testing.assert_array_equal(first.fitnesses, second.fitnesses)


def test_map_elites_unchanged_by_file(static_information_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from_file, _ = run_short(static_information_file, "map_elites", seed=1)
    monkeypatch.setenv("TOOP_ALGORITHMS_DIR", "/folder/that/does/not/exist")
    built_in, _ = run_short(static_information_file, "map_elites", seed=1)
    np.testing.assert_array_equal(from_file.fitnesses, built_in.fitnesses)


def test_unknown_algorithm(static_information_file: Path) -> None:
    with pytest.raises(ValueError, match="Unknown algorithm"):
        run_short(static_information_file, "does_not_exist")


def test_memory_is_updated(static_information_file: Path) -> None:
    _, emitter_state = run_short(static_information_file, "cma_me")
    # once at initialisation, then once per iteration
    assert int(emitter_state.memory["n_updates"]) == 6
    assert np.isfinite(float(emitter_state.memory["best_fitness"]))


def test_first_front() -> None:
    spec = importlib.util.spec_from_file_location("multi_objective", algorithms_folder() / "multi_objective.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    objectives = jax.numpy.array([[1.0, 5.0], [2.0, 2.0], [3.0, 3.0], [5.0, 1.0], [0.0, 0.0]])
    valid = jax.numpy.array([True, True, True, True, False])
    # [3, 3] is beaten by [2, 2]; the last row is ignored because it is not valid
    np.testing.assert_array_equal(module.first_front(objectives, valid), [True, True, False, True, False])


@pytest.mark.parametrize("algorithm", EMITTERS)
def test_algorithm_full_main(tmp_path: Path, static_information_file: Path, algorithm: str) -> None:
    """The whole DC optimiser, including writing res.json, as run_pipeline and plug_and_play/run.py use it."""
    args = CLIArgs(
        ga_config=BatchedMEParameters(runtime_seconds=5, iterations_per_epoch=2, algorithm=algorithm),
        stats_dir=str(tmp_path / "res_dir"),
        tensorboard_dir=str(tmp_path / "tensorboard"),
        fixed_files=(str(static_information_file),),
    )
    result = main(args, processed_gridfile_fs=LocalFileSystem())
    assert result["total_branch_combis"] > 0
    assert (tmp_path / "res_dir" / "res.json").exists()


@pytest.mark.parametrize("algorithm", OWN_LOOPS)
def test_own_loop_runs(tmp_path: Path, static_information_file: Path, algorithm: str) -> None:
    args = own_loop_args(tmp_path, static_information_file, algorithm, runtime_seconds=5, iterations_per_epoch=2)
    result = run_own_loop(args)
    assert result["total_branch_combis"] > 8
    assert result["best_topos"]
    assert (tmp_path / "stats" / "res.json").exists()
    assert (tmp_path / "stats" / "res_2.json").exists()


def test_own_loop_same_scores_as_toop(tmp_path: Path, static_information_file: Path) -> None:
    """Plans kept by MAP-Elites get the same fitness when scored through Problem."""
    repertoire, _ = run_short(static_information_file, "map_elites")
    problem = Problem(own_loop_args(tmp_path, static_information_file))
    kept = np.flatnonzero(np.isfinite(repertoire.fitnesses))
    actions = np.asarray(repertoire.genotypes.action_index)[kept]
    plans = [Plan([int(a) for a in row if a < len(problem._substation)]) for row in actions]
    assert max(len(plan.splits) for plan in plans) > 1

    fitness, metrics = problem.score(plans)
    np.testing.assert_allclose(fitness, np.asarray(repertoire.fitnesses)[kept])
    np.testing.assert_array_equal(metrics["split_subs"], np.asarray(repertoire.extra_scores["split_subs"])[kept])


def test_own_loop_counts_and_keeps_only_real_plans(tmp_path: Path, static_information_file: Path) -> None:
    problem = Problem(own_loop_args(tmp_path, static_information_file))
    before = problem.save(final=False)["total_branch_combis"]
    first_splits = [splits[0] for splits in problem.splits.values()]
    fitness, _ = problem.score([Plan([split]) for split in first_splits[:3]])
    assert fitness.shape == (3,)
    assert problem.save(final=False)["total_branch_combis"] == before + 3

    # a longer list gives the same scores as one batch at a time
    plans = [Plan([split]) for split in first_splits] * 5
    together, _ = problem.score(plans)
    one_by_one = np.concatenate([problem.score([plan])[0] for plan in plans[:4]])
    np.testing.assert_array_equal(together[:4], one_by_one)


def test_own_loop_refuses_bad_plans(tmp_path: Path, static_information_file: Path) -> None:
    problem = Problem(own_loop_args(tmp_path, static_information_file))
    same_substation = next(splits for splits in problem.splits.values() if len(splits) > 1)[:2]
    one_each = [splits[0] for splits in problem.splits.values()]
    with pytest.raises(ValueError, match="same substation"):
        problem.score([Plan(same_substation)])
    with pytest.raises(ValueError, match="does not exist"):
        problem.score([Plan([10**6])])
    with pytest.raises(ValueError, match="too long"):
        problem.score([Plan((one_each * 5)[:5])])
    with pytest.raises(ValueError, match="does not exist"):
        problem.score([Plan([], [problem.n_disconnectable])])


def test_own_loop_not_used_as_emitter(static_information_file: Path) -> None:
    with pytest.raises(ValueError, match="own loop"):
        run_short(static_information_file, "mcts")


def test_mcts_same_seed_same_plans(tmp_path: Path, static_information_file: Path) -> None:
    spec = importlib.util.spec_from_file_location("mcts", algorithms_folder() / "mcts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    problem = Problem(own_loop_args(tmp_path, static_information_file))
    first, second = (
        [module.build_plan(problem, rng) for _ in range(20)] for rng in (np.random.default_rng(1), np.random.default_rng(1))
    )
    assert first == second


def test_file_needs_build_or_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "empty.py").write_text("")
    monkeypatch.setenv("TOOP_ALGORITHMS_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="must have either"):
        has_own_loop("empty")
