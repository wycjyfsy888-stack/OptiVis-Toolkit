"""Unit tests for optivis.optimizers (SA, GA, PSO, A*, Dijkstra)."""

from __future__ import annotations

import numpy as np
import pytest

from optivis.optimizers import (
    GA,
    PSO,
    SA,
    AStarPlanner,
    DijkstraPlanner,
    GridMap,
    benchmarks,
)


@pytest.mark.parametrize(
    "optimizer",
    [
        PSO(n_particles=30, max_iter=80, seed=42),
        GA(pop_size=32, max_iter=80, seed=42),
        SA(max_iter=80, t_initial=30.0, cooling_rate=0.94, steps_per_iter=20, seed=42),
    ],
)
def test_heuristic_optimizers_converge_on_sphere(optimizer: object) -> None:
    bounds = [(-5.0, 5.0)] * 3
    res = optimizer.optimize(benchmarks.sphere, bounds, record_snapshots=True)  # type: ignore[attr-defined]
    assert res.best_fitness < 0.5
    assert res.best_position.shape == (3,)
    assert np.all(res.best_position >= -5.0) and np.all(res.best_position <= 5.0)
    assert len(res.history.iterations) == 81
    assert len(res.history.population_snapshots) == 81
    # Best fitness should be monotonically non-increasing for minimization
    diffs = np.diff(res.history.best_fitness)
    assert np.all(diffs <= 1e-12)


def test_maximize_mode_negates_correctly() -> None:
    bounds = [(-4.0, 4.0), (-4.0, 4.0)]
    res = PSO(n_particles=25, max_iter=60, seed=7).optimize(
        lambda x: -float(np.sum((x - np.array([1.5, -1.0])) ** 2)) + 10.0,
        bounds,
        maximize=True,
    )
    assert res.maximize is True
    assert res.best_fitness > 9.8
    assert np.allclose(res.best_position, [1.5, -1.0], atol=0.35)


def test_astar_matches_dijkstra_optimal_cost_with_fewer_expansions() -> None:
    grid, start, goal = GridMap.create_demo_map(rows=30, cols=40, allow_diagonal=True)
    d_res = DijkstraPlanner().plan_grid(grid, start, goal)
    a_res = AStarPlanner(heuristic="octile", weight=1.0).plan_grid(grid, start, goal)

    assert d_res.found and a_res.found
    assert d_res.path[0] == start and d_res.path[-1] == goal
    assert a_res.path[0] == start and a_res.path[-1] == goal
    assert a_res.total_cost == pytest.approx(d_res.total_cost, rel=1e-6)
    assert a_res.nodes_expanded < d_res.nodes_expanded


def test_grid_pathfinding_unsolvable_and_no_corner_cutting() -> None:
    obs = np.zeros((5, 5), dtype=bool)
    obs[:, 2] = True  # Complete vertical wall
    grid = GridMap(obstacles=obs, allow_diagonal=True)
    res = AStarPlanner().plan_grid(grid, (0, 0), (4, 4))
    assert not res.found
    assert res.path == []
    assert np.isinf(res.total_cost)

    # Diagonal squeeze check: wall at (0,1) and (1,0) must block direct move from (0,0) to (1,1)
    obs2 = np.zeros((3, 3), dtype=bool)
    obs2[0, 1] = True
    obs2[1, 0] = True
    grid2 = GridMap(obstacles=obs2, allow_diagonal=True)
    res2 = DijkstraPlanner().plan_grid(grid2, (0, 0), (1, 1))
    assert not res2.found


def test_weighted_graph_dijkstra_and_astar() -> None:
    adj = {
        "S": [("A", 2.0), ("B", 5.0)],
        "A": [("C", 2.0), ("B", 1.0)],
        "B": [("D", 2.0)],
        "C": [("D", 3.0)],
        "D": [],
    }
    coords = {
        "S": (0.0, 0.0),
        "A": (1.0, 1.0),
        "B": (2.0, 0.0),
        "C": (2.0, 2.0),
        "D": (3.0, 1.0),
    }
    d_res = DijkstraPlanner().plan_graph(adj, "S", "D")
    a_res = AStarPlanner().plan_graph(adj, coords, "S", "D")
    assert d_res.found and a_res.found
    assert d_res.path == ["S", "A", "B", "D"]
    assert d_res.total_cost == pytest.approx(5.0)
    assert a_res.total_cost == pytest.approx(5.0)
