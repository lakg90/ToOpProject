# Plug and play

Run different search algorithms on different grids in ToOp and compare them in one table.

## Quick start

```
git clone https://github.com/lakg90/ToOpProject.git
cd ToOpProject
git checkout plugins
uv sync
uv run python plug_and_play/run.py
```

This runs MAP-Elites and random search on a small grid, three times each, and takes under 10 minutes. The table is printed at the end and saved in `plug_and_play/results/`.

## Choose what to run

Change the settings at the top of `run.py`:

```python
GRIDS = ["ieee57_k12", "ieee118_k105"]
ALGORITHMS = ["map_elites", "random_search"]
SEEDS = 3
SECONDS = 60
```

The names are the folders in `grids/` and the files in `algorithms/`.

| Grid | |
|---|---|
| `ieee57_k12` | IEEE 57-bus case with 20% more load |
| `ieee118_k105` | IEEE 118-bus case with 5% more load |
| `ieee118_k11` | IEEE 118-bus case with 10% more load |

The networks are standard, but the line limits are our own, so these grids are for trying things out.

| Algorithm | |
|---|---|
| `map_elites` | ToOp's own |
| `random_search` | Baseline: random plans |
| `local_search` | Baseline: small changes to the best plan so far |
| `surrogate_map_elites` | Not finished: the model is missing |
| `cma_me` | Not finished: the method is missing |
| `multi_objective` | Not finished: only uses the first Pareto front so far |
| `mcts` | Not finished: picks at random, no tree yet |

The unfinished ones run and print a warning. Look for `TODO` in the file to see what is missing.

## Read the results

For each run, the algorithm searches with ToOp's fast DC model. The 10 best plans then go through ToOp's full AC check. Every use of `run.py` makes a new folder in `results/`:

| File | One row per |
|---|---|
| `runs.csv` | run: plans that passed AC, best overload, plans tried per second |
| `candidates.csv` | plan sent to AC: DC and AC overload, and why it was rejected |
| `progress.csv` | point in time: best DC overload so far |

`settings.json` holds the settings and the code version.

Two columns in `runs.csv` need explaining. ToOp sorts plans into cells by the kind of plan and keeps the best in each. `coverage` is the share of cells with a plan that beats the original grid, and `qd_score` adds up how much those plans improve on it. Both use the DC model.

Every algorithm gets the same time, but not the same number of plans. Check `dc_plans_per_second` before saying one is better than another.

## Add a grid

1. Save it as `grids/my_grid/grid.xiidm`.
2. Put `"my_grid"` in `GRIDS`.

The first run prepares the grid for ToOp. It needs line limits, and buses rather than detailed substations (IEEE and PGLib cases are fine). Grids with detailed substations go through ToOp's importer first. Then put the full path of the prepared folder in `GRIDS`.

## Add an algorithm

Make a file in `algorithms/` and put its name in `ALGORITHMS`. There are two ways to write one.

**Suggest plans inside ToOp's search.** Copy `template.py` and fill in `emit`, which gets the plans kept so far and returns the next batch. This is fast, but it has to be written in JAX: use `jnp` instead of `numpy`, `jnp.where` instead of `if`, and always return `batch_size` plans. If the algorithm has to remember something between batches, start from `cma_me.py`.

**Write your own search.** This suits methods that build a plan step by step or need training, such as MCTS and reinforcement learning. It is normal Python, so usually slower. Start from `mcts.py`:

```python
def search(problem):
    while problem.time_left() > 0:
        plans = [Plan(splits=[12, 85]), Plan(splits=[40])]  # up to you
        fitness, metrics = problem.score(plans)  # higher fitness is better
```

`problem.splits` lists the possible splits of each substation. A plan can use one per substation, up to `problem.max_num_splits` in total. The best plans you score go to the AC check.

To test every algorithm in the folder:

```
uv run pytest packages/topology_optimizer_pkg/tests/dc/test_plug_and_play.py
```
