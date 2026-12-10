"""Graph & 2D grid path planning algorithms: A* and Dijkstra with exploration tracing."""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Hashable, Literal, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

Coord = tuple[int, int]
HeuristicName = Literal["euclidean", "manhattan", "octile", "chebyshev"]


@dataclass
class GridMap:
    """2D occupancy and optional terrain-cost grid for pathfinding benchmarks.

    Attributes
    ----------
    obstacles:
        Boolean 2D array of shape ``(rows, cols)`` where ``True`` denotes an impassable cell.
    cost_grid:
        Optional positive traversal multiplier per cell (default all ``1.0``).
    allow_diagonal:
        Whether 8-connected diagonal moves (cost ``sqrt(2)``) are permitted.
    """

    obstacles: NDArray[np.bool_]
    cost_grid: NDArray[np.float64] | None = None
    allow_diagonal: bool = True

    def __post_init__(self) -> None:
        self.obstacles = np.asarray(self.obstacles, dtype=bool)
        if self.obstacles.ndim != 2:
            raise ValueError("obstacles must be a 2D boolean array.")
        if self.cost_grid is None:
            self.cost_grid = np.ones(self.obstacles.shape, dtype=float)
        else:
            self.cost_grid = np.asarray(self.cost_grid, dtype=float)
            if self.cost_grid.shape != self.obstacles.shape:
                raise ValueError("cost_grid must have the same shape as obstacles.")
            if np.any(self.cost_grid <= 0):
                raise ValueError("cost_grid values must be strictly positive.")

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.obstacles.shape[0]), int(self.obstacles.shape[1]))

    def in_bounds(self, node: Coord) -> bool:
        r, c = node
        return 0 <= r < self.obstacles.shape[0] and 0 <= c < self.obstacles.shape[1]

    def is_passable(self, node: Coord) -> bool:
        return self.in_bounds(node) and not bool(self.obstacles[node[0], node[1]])

    def neighbors(self, node: Coord) -> list[tuple[Coord, float]]:
        """Yield passable neighbor coordinates and edge traversal costs."""
        assert self.cost_grid is not None
        r, c = node
        cardinals = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]
        diagonals = [
            (-1, -1, math.sqrt(2.0)),
            (-1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)),
            (1, 1, math.sqrt(2.0)),
        ]
        out: list[tuple[Coord, float]] = []

        for dr, dc, base_cost in cardinals:
            nxt = (r + dr, c + dc)
            if self.is_passable(nxt):
                out.append((nxt, base_cost * float(self.cost_grid[nxt[0], nxt[1]])))

        if self.allow_diagonal:
            for dr, dc, base_cost in diagonals:
                nxt = (r + dr, c + dc)
                # Prevent corner-cutting diagonally between two adjacent obstacle cells
                if (
                    self.is_passable(nxt)
                    and self.is_passable((r + dr, c))
                    and self.is_passable((r, c + dc))
                ):
                    out.append((nxt, base_cost * float(self.cost_grid[nxt[0], nxt[1]])))

        return out

    @classmethod
    def create_demo_map(
        cls,
        rows: int = 36,
        cols: int = 48,
        allow_diagonal: bool = True,
    ) -> tuple[GridMap, Coord, Coord]:
        """Construct a structured urban/robotics navigation map with walls, corridors, and hazard zones."""
        obs = np.zeros((rows, cols), dtype=bool)
        cost = np.ones((rows, cols), dtype=float)

        # Structured architectural barriers creating realistic detours & bottlenecks
        obs[4:26, 11:13] = True
        obs[14:17, 11:13] = False  # Narrow central gate

        obs[10:33, 22:24] = True
        obs[28:31, 22:24] = False  # Southern passage

        obs[2:22, 33:35] = True
        obs[6:9, 33:35] = False  # Northern passage

        # Horizontal baffles & urban blocks
        obs[8:10, 13:19] = True
        obs[20:22, 24:31] = True
        obs[26:31, 37:42] = True
        obs[11:16, 3:7] = True
        obs[27:32, 4:9] = True

        # Soft high-cost terrain patches (e.g., rough terrain / congestion zones)
        yy, xx = np.ogrid[:rows, :cols]
        hazard1 = ((yy - 18) ** 2 + (xx - 18) ** 2) <= 18
        hazard2 = ((yy - 14) ** 2 + (xx - 39) ** 2) <= 20
        cost[hazard1] = 2.6
        cost[hazard2] = 2.4

        start: Coord = (rows - 4, 2)
        goal: Coord = (4, cols - 4)
        obs[start] = False
        obs[goal] = False
        cost[start] = 1.0
        cost[goal] = 1.0

        return cls(obstacles=obs, cost_grid=cost, allow_diagonal=allow_diagonal), start, goal


@dataclass
class PathResult:
    """Result returned by grid and graph path planners, including search history for animation."""

    algorithm: str
    found: bool
    path: list[Coord]
    total_cost: float
    nodes_expanded: int
    explored_order: list[Coord]
    g_score_map: NDArray[np.float64]
    elapsed_seconds: float
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class GraphPathResult:
    """Result returned by weighted graph shortest-path solvers."""

    algorithm: str
    found: bool
    path: list[Hashable]
    total_cost: float
    nodes_expanded: int
    explored_order: list[Hashable]
    distances: dict[Hashable, float]
    elapsed_seconds: float


def _grid_heuristic(a: Coord, b: Coord, name: HeuristicName) -> float:
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    if name == "manhattan":
        return float(dr + dc)
    if name == "chebyshev":
        return float(max(dr, dc))
    if name == "octile":
        return float(max(dr, dc) + (math.sqrt(2.0) - 1.0) * min(dr, dc))
    return math.hypot(dr, dc)


class DijkstraPlanner:
    """Classical Dijkstra shortest-path planner for 2D grids and weighted graphs."""

    algorithm_name = "Dijkstra"

    def plan_grid(self, grid: GridMap, start: Coord, goal: Coord) -> PathResult:
        """Find minimum-cost path from ``start`` to ``goal`` on a 2D :class:`GridMap`."""
        if not grid.is_passable(start) or not grid.is_passable(goal):
            raise ValueError("Start and goal must be in bounds and passable.")

        t0 = time.perf_counter()
        g_map = np.full(grid.shape, np.inf, dtype=float)
        g_map[start] = 0.0
        came_from: dict[Coord, Coord] = {}
        explored_order: list[Coord] = []
        closed: set[Coord] = set()

        pq: list[tuple[float, Coord]] = [(0.0, start)]
        found = False

        while pq:
            cost, current = heapq.heappop(pq)
            if current in closed:
                continue
            closed.add(current)
            explored_order.append(current)

            if current == goal:
                found = True
                break

            for nxt, edge_cost in grid.neighbors(current):
                if nxt in closed:
                    continue
                tentative = cost + edge_cost
                if tentative < g_map[nxt]:
                    g_map[nxt] = tentative
                    came_from[nxt] = current
                    heapq.heappush(pq, (tentative, nxt))

        path: list[Coord] = []
        if found:
            cur: Coord | None = goal
            while cur is not None:
                path.append(cur)
                cur = came_from.get(cur)
            path.reverse()

        return PathResult(
            algorithm=self.algorithm_name,
            found=found,
            path=path,
            total_cost=float(g_map[goal]) if found else float("inf"),
            nodes_expanded=len(explored_order),
            explored_order=explored_order,
            g_score_map=g_map,
            elapsed_seconds=time.perf_counter() - t0,
        )

    def plan_graph(
        self,
        adjacency: Mapping[Hashable, Sequence[tuple[Hashable, float]]],
        start: Hashable,
        goal: Hashable,
    ) -> GraphPathResult:
        """Compute shortest path on a general non-negative weighted graph."""
        t0 = time.perf_counter()
        dist: dict[Hashable, float] = {start: 0.0}
        came_from: dict[Hashable, Hashable] = {}
        explored: list[Hashable] = []
        closed: set[Hashable] = set()

        pq: list[tuple[float, int, Hashable]] = [(0.0, 0, start)]
        tie = 0
        found = False

        while pq:
            cost, _, current = heapq.heappop(pq)
            if current in closed:
                continue
            closed.add(current)
            explored.append(current)

            if current == goal:
                found = True
                break

            for nxt, weight in adjacency.get(current, ()):
                if weight < 0:
                    raise ValueError("Dijkstra requires non-negative edge weights.")
                if nxt in closed:
                    continue
                tentative = cost + float(weight)
                if tentative < dist.get(nxt, math.inf):
                    dist[nxt] = tentative
                    came_from[nxt] = current
                    tie += 1
                    heapq.heappush(pq, (tentative, tie, nxt))

        path: list[Hashable] = []
        if found:
            cur: Hashable | None = goal
            while cur is not None:
                path.append(cur)
                cur = came_from.get(cur)
            path.reverse()

        return GraphPathResult(
            algorithm=self.algorithm_name,
            found=found,
            path=path,
            total_cost=dist.get(goal, math.inf) if found else math.inf,
            nodes_expanded=len(explored),
            explored_order=explored,
            distances=dist,
            elapsed_seconds=time.perf_counter() - t0,
        )


class AStarPlanner:
    """Heuristic A* shortest-path planner for 2D grids and Euclidean-embedded graphs.

    Parameters
    ----------
    heuristic:
        Admissible heuristic function: ``"octile"``, ``"euclidean"``, ``"manhattan"``,
        or ``"chebyshev"``.
    weight:
        Heuristic inflation factor (``1.0`` guarantees optimality when heuristic is admissible;
        values ``> 1.0`` yield weighted A* for faster exploration).
    """

    def __init__(
        self,
        heuristic: HeuristicName = "octile",
        weight: float = 1.0,
    ) -> None:
        if heuristic not in ("euclidean", "manhattan", "octile", "chebyshev"):
            raise ValueError(f"Unsupported heuristic '{heuristic}'.")
        if weight < 0:
            raise ValueError("Heuristic weight must be non-negative.")
        self.heuristic: HeuristicName = heuristic
        self.weight = float(weight)
        self.algorithm_name = f"A* ({heuristic})" if weight == 1.0 else f"Weighted A* (w={weight:g})"

    def plan_grid(self, grid: GridMap, start: Coord, goal: Coord) -> PathResult:
        """Find optimal path from ``start`` to ``goal`` on a 2D :class:`GridMap`."""
        if not grid.is_passable(start) or not grid.is_passable(goal):
            raise ValueError("Start and goal must be in bounds and passable.")

        t0 = time.perf_counter()
        min_cell_cost = float(np.min(grid.cost_grid)) if grid.cost_grid is not None else 1.0
        g_map = np.full(grid.shape, np.inf, dtype=float)
        g_map[start] = 0.0
        came_from: dict[Coord, Coord] = {}
        explored_order: list[Coord] = []
        closed: set[Coord] = set()

        h0 = self.weight * min_cell_cost * _grid_heuristic(start, goal, self.heuristic)
        # Priority tuple: (f_score, h_score tie-breaker favoring closer to goal, coord)
        pq: list[tuple[float, float, Coord]] = [(h0, h0, start)]
        found = False

        while pq:
            _, _, current = heapq.heappop(pq)
            if current in closed:
                continue
            closed.add(current)
            explored_order.append(current)

            if current == goal:
                found = True
                break

            cur_g = float(g_map[current])
            for nxt, edge_cost in grid.neighbors(current):
                if nxt in closed:
                    continue
                tentative_g = cur_g + edge_cost
                if tentative_g < g_map[nxt]:
                    g_map[nxt] = tentative_g
                    came_from[nxt] = current
                    h_val = self.weight * min_cell_cost * _grid_heuristic(nxt, goal, self.heuristic)
                    heapq.heappush(pq, (tentative_g + h_val, h_val, nxt))

        path: list[Coord] = []
        if found:
            cur: Coord | None = goal
            while cur is not None:
                path.append(cur)
                cur = came_from.get(cur)
            path.reverse()

        return PathResult(
            algorithm=self.algorithm_name,
            found=found,
            path=path,
            total_cost=float(g_map[goal]) if found else float("inf"),
            nodes_expanded=len(explored_order),
            explored_order=explored_order,
            g_score_map=g_map,
            elapsed_seconds=time.perf_counter() - t0,
            metadata={"heuristic": self.heuristic, "weight": self.weight},
        )

    def plan_graph(
        self,
        adjacency: Mapping[Hashable, Sequence[tuple[Hashable, float]]],
        coords: Mapping[Hashable, tuple[float, float]],
        start: Hashable,
        goal: Hashable,
    ) -> GraphPathResult:
        """Compute shortest path on a spatially embedded weighted graph using Euclidean A*."""
        t0 = time.perf_counter()
        gx, gy = coords[goal]

        def h_fn(node: Hashable) -> float:
            nx, ny = coords[node]
            return self.weight * math.hypot(nx - gx, ny - gy)

        dist: dict[Hashable, float] = {start: 0.0}
        came_from: dict[Hashable, Hashable] = {}
        explored: list[Hashable] = []
        closed: set[Hashable] = set()

        pq: list[tuple[float, int, Hashable]] = [(h_fn(start), 0, start)]
        tie = 0
        found = False

        while pq:
            _, _, current = heapq.heappop(pq)
            if current in closed:
                continue
            closed.add(current)
            explored.append(current)

            if current == goal:
                found = True
                break

            cur_g = dist[current]
            for nxt, weight in adjacency.get(current, ()):
                if weight < 0:
                    raise ValueError("A* requires non-negative edge weights.")
                if nxt in closed:
                    continue
                tentative_g = cur_g + float(weight)
                if tentative_g < dist.get(nxt, math.inf):
                    dist[nxt] = tentative_g
                    came_from[nxt] = current
                    tie += 1
                    heapq.heappush(pq, (tentative_g + h_fn(nxt), tie, nxt))

        path: list[Hashable] = []
        if found:
            cur: Hashable | None = goal
            while cur is not None:
                path.append(cur)
                cur = came_from.get(cur)
            path.reverse()

        return GraphPathResult(
            algorithm=self.algorithm_name,
            found=found,
            path=path,
            total_cost=dist.get(goal, math.inf) if found else math.inf,
            nodes_expanded=len(explored),
            explored_order=explored,
            distances=dist,
            elapsed_seconds=time.perf_counter() - t0,
        )
