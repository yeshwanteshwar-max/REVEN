"""
Path planning playground
========================
Algorithms (each one is a small, separate function):
    Grid based : BFS, DFS, Dijkstra, A*, Greedy Best-First, Potential Field
    Sampling   : RRT, RRT*

Features
    * Click on the map to choose START (1st click) and GOAL (2nd click)
    * Random static obstacles + random moving (dynamic) obstacles
    * Step 1: compare all planners on the initial map (one subplot each)
    * Step 2: animated robot that follows the chosen planner and re-plans
      whenever a moving obstacle blocks its path

Run:
    python path_planners.py                 # click start/goal, animate A*
    python path_planners.py --algo rrt_star # animate another planner
    python path_planners.py --seed 3 --dyn 8 --size 40
    python path_planners.py --auto          # random start/goal (no clicking)

Needs: numpy, matplotlib
"""
import argparse
import heapq
import math
import random
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ----------------------------------------------------------------------------
# 1. MAP + OBSTACLES
# ----------------------------------------------------------------------------
MOVES_8 = [(-1, 0), (1, 0), (0, -1), (0, 1),
           (-1, -1), (-1, 1), (1, -1), (1, 1)]


def make_static_map(size, density=0.15, seed=None):
    """Random scattered blocks. 1 = obstacle, 0 = free."""
    rng = np.random.default_rng(seed)
    grid = np.zeros((size, size), dtype=np.uint8)
    n_blocks = int(size * size * density / 4)
    for _ in range(n_blocks):
        r, c = rng.integers(0, size - 2, size=2)
        h, w = rng.integers(1, 4, size=2)
        grid[r:r + h, c:c + w] = 1
    return grid


class DynamicObstacle:
    """A small square that drifts around and bounces off walls/static blocks."""

    def __init__(self, size, static, rng, block=2):
        self.block = block
        self.limit = size - block
        while True:
            self.pos = rng.uniform(0, self.limit, size=2)
            if not static[self._slice(self.pos)].any():
                break
        angle = rng.uniform(0, 2 * math.pi)
        speed = rng.uniform(0.3, 0.9)
        self.vel = np.array([math.sin(angle), math.cos(angle)]) * speed
        self.rng = rng

    def _slice(self, pos):
        r, c = int(round(pos[0])), int(round(pos[1]))
        return (slice(r, r + self.block), slice(c, c + self.block))

    def step(self, static):
        new = self.pos + self.vel
        hit_wall = (new < 0).any() or (new > self.limit).any()
        if hit_wall or static[self._slice(new)].any():
            angle = self.rng.uniform(0, 2 * math.pi)       # bounce randomly
            speed = np.linalg.norm(self.vel)
            self.vel = np.array([math.sin(angle), math.cos(angle)]) * speed
            return
        self.pos = new

    def paint(self, grid):
        grid[self._slice(self.pos)] = 1


def make_dynamic_obstacles(size, static, count, seed=None):
    rng = np.random.default_rng(None if seed is None else seed + 1)
    return [DynamicObstacle(size, static, rng) for _ in range(count)]


def build_occupancy(static, dyn_obstacles, start=None, goal=None):
    """Static + dynamic obstacles merged; start/goal cells forced free."""
    grid = static.copy()
    for o in dyn_obstacles:
        o.paint(grid)
    for p in (start, goal):
        if p is not None:
            grid[p] = 0
    return grid


# ----------------------------------------------------------------------------
# 2. HELPERS
# ----------------------------------------------------------------------------
def in_bounds(grid, r, c):
    return 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]


def neighbors(grid, node):
    """8-connected neighbours with (cost); no cutting corners."""
    r, c = node
    for dr, dc in MOVES_8:
        nr, nc = r + dr, c + dc
        if not in_bounds(grid, nr, nc) or grid[nr, nc]:
            continue
        if dr and dc and (grid[r + dr, c] or grid[r, c + dc]):
            continue
        yield (nr, nc), math.hypot(dr, dc)


def heuristic(a, b):
    """Octile distance (admissible for 8-connected grid)."""
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (dr + dc) + (math.sqrt(2) - 2) * min(dr, dc)


def reconstruct_path(came_from, current):
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    return path[::-1]


def path_length(path):
    return sum(math.dist(path[i], path[i + 1]) for i in range(len(path) - 1))


def random_free_cell(grid, rng):
    while True:
        r, c = rng.integers(0, grid.shape[0]), rng.integers(0, grid.shape[1])
        if not grid[r, c]:
            return (int(r), int(c))


# ----------------------------------------------------------------------------
# 3. GRID PLANNERS   (all return: path or None, list of expanded nodes)
# ----------------------------------------------------------------------------
def bfs(grid, start, goal):
    queue, came_from, seen, order = deque([start]), {}, {start}, []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        if cur == goal:
            return reconstruct_path(came_from, cur), order
        for nb, _ in neighbors(grid, cur):
            if nb not in seen:
                seen.add(nb)
                came_from[nb] = cur
                queue.append(nb)
    return None, order


def dfs(grid, start, goal):
    stack, came_from, seen, order = [start], {}, {start}, []
    while stack:
        cur = stack.pop()
        order.append(cur)
        if cur == goal:
            return reconstruct_path(came_from, cur), order
        for nb, _ in neighbors(grid, cur):
            if nb not in seen:
                seen.add(nb)
                came_from[nb] = cur
                stack.append(nb)
    return None, order


def _best_first(grid, start, goal, use_g, use_h):
    """Shared core for Dijkstra (g), Greedy (h) and A* (g+h)."""
    open_heap = [(0, start)]
    came_from, g_cost, order, closed = {}, {start: 0.0}, [], set()
    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        order.append(cur)
        if cur == goal:
            return reconstruct_path(came_from, cur), order
        for nb, step in neighbors(grid, cur):
            new_g = g_cost[cur] + step
            if use_g and new_g >= g_cost.get(nb, math.inf):
                continue
            if not use_g and nb in g_cost:
                continue
            g_cost[nb] = new_g
            came_from[nb] = cur
            f = (new_g if use_g else 0) + (heuristic(nb, goal) if use_h else 0)
            heapq.heappush(open_heap, (f, nb))
    return None, order


def dijkstra(grid, start, goal):
    return _best_first(grid, start, goal, use_g=True, use_h=False)


def astar(grid, start, goal):
    return _best_first(grid, start, goal, use_g=True, use_h=True)


def greedy_best_first(grid, start, goal):
    return _best_first(grid, start, goal, use_g=False, use_h=True)


def potential_field(grid, start, goal, max_steps=2000):
    """Attractive pull to goal + repulsive push from nearby obstacles.
    Fast but can get stuck in local minima (returns None then)."""
    obstacles = np.argwhere(grid == 1)
    cur, path, visited = np.array(start, float), [start], {start}
    for _ in range(max_steps):
        force = np.array(goal, float) - cur
        force /= (np.linalg.norm(force) + 1e-9)
        if len(obstacles):
            diff = cur - obstacles
            dist = np.linalg.norm(diff, axis=1)
            near = dist < 3.0
            if near.any():
                push = (diff[near] / dist[near, None] ** 3).sum(axis=0)
                force += 2.0 * push
        force /= (np.linalg.norm(force) + 1e-9)
        nxt = tuple(np.round(cur + force).astype(int))
        if not in_bounds(grid, *nxt) or grid[nxt] or nxt in visited:
            return None, path
        visited.add(nxt)
        path.append(nxt)
        cur = np.array(nxt, float)
        if math.dist(nxt, goal) < 1.5:
            path.append(goal)
            return path, path
    return None, path


# ----------------------------------------------------------------------------
# 4. SAMPLING PLANNERS (RRT, RRT*)
# ----------------------------------------------------------------------------
def segment_free(grid, p, q, res=0.5):
    n = max(2, int(math.dist(p, q) / res))
    for t in np.linspace(0, 1, n):
        r, c = int(round(p[0] + (q[0] - p[0]) * t)), int(round(p[1] + (q[1] - p[1]) * t))
        if not in_bounds(grid, r, c) or grid[r, c]:
            return False
    return True


def steer(frm, to, step):
    d = math.dist(frm, to)
    if d <= step:
        return to
    return (frm[0] + (to[0] - frm[0]) * step / d, frm[1] + (to[1] - frm[1]) * step / d)


def nearest_index(nodes, point):
    return min(range(len(nodes)), key=lambda i: math.dist(nodes[i], point))


def sample_point(grid, goal, goal_bias, rng):
    if rng.random() < goal_bias:
        return goal
    return (rng.uniform(0, grid.shape[0] - 1), rng.uniform(0, grid.shape[1] - 1))


def densify(waypoints):
    """Turn continuous waypoints into a connected list of grid cells."""
    cells = []
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        n = max(1, int(math.ceil(math.dist(a, b))))
        for t in np.linspace(0, 1, n, endpoint=False):
            cell = (int(round(a[0] + (b[0] - a[0]) * t)), int(round(a[1] + (b[1] - a[1]) * t)))
            if not cells or cells[-1] != cell:
                cells.append(cell)
    last = tuple(int(round(v)) for v in waypoints[-1])
    if not cells or cells[-1] != last:
        cells.append(last)
    return cells


def rrt(grid, start, goal, max_iter=3000, step=3.0, goal_bias=0.1, seed=0):
    rng = random.Random(seed)
    nodes, parent = [start], {0: None}
    for _ in range(max_iter):
        sample = sample_point(grid, goal, goal_bias, rng)
        i = nearest_index(nodes, sample)
        new = steer(nodes[i], sample, step)
        if not segment_free(grid, nodes[i], new):
            continue
        nodes.append(new)
        parent[len(nodes) - 1] = i
        if math.dist(new, goal) <= step and segment_free(grid, new, goal):
            nodes.append(goal)
            parent[len(nodes) - 1] = len(nodes) - 2
            return densify(_trace(nodes, parent, len(nodes) - 1)), nodes
    return None, nodes


def _trace(nodes, parent, idx):
    out = []
    while idx is not None:
        out.append(nodes[idx])
        idx = parent[idx]
    return out[::-1]


def _near_indices(nodes, point, radius):
    return [i for i, n in enumerate(nodes) if math.dist(n, point) <= radius]


def rrt_star(grid, start, goal, max_iter=3000, step=3.0, goal_bias=0.1,
             radius=8.0, seed=0):
    """RRT with best-parent choice and rewiring -> shorter paths than RRT."""
    rng = random.Random(seed)
    nodes, parent, cost = [start], {0: None}, {0: 0.0}
    goal_idx = None
    for _ in range(max_iter):
        sample = sample_point(grid, goal, goal_bias, rng)
        i = nearest_index(nodes, sample)
        new = steer(nodes[i], sample, step)
        if not segment_free(grid, nodes[i], new):
            continue
        near = _near_indices(nodes, new, radius)
        best, best_cost = i, cost[i] + math.dist(nodes[i], new)
        for j in near:                                   # choose best parent
            c = cost[j] + math.dist(nodes[j], new)
            if c < best_cost and segment_free(grid, nodes[j], new):
                best, best_cost = j, c
        nodes.append(new)
        k = len(nodes) - 1
        parent[k], cost[k] = best, best_cost
        for j in near:                                   # rewire neighbours
            c = best_cost + math.dist(nodes[j], new)
            if c < cost[j] and segment_free(grid, new, nodes[j]):
                parent[j], cost[j] = k, c
        if math.dist(new, goal) <= step and segment_free(grid, new, goal):
            c = best_cost + math.dist(new, goal)
            if goal_idx is None:
                nodes.append(goal)
                goal_idx = len(nodes) - 1
                parent[goal_idx], cost[goal_idx] = k, c
            elif c < cost[goal_idx]:
                parent[goal_idx], cost[goal_idx] = k, c
    if goal_idx is None:
        return None, nodes
    return densify(_trace(nodes, parent, goal_idx)), nodes


PLANNERS = {
    "bfs": bfs,
    "dfs": dfs,
    "dijkstra": dijkstra,
    "astar": astar,
    "greedy": greedy_best_first,
    "potential": potential_field,
    "rrt": rrt,
    "rrt_star": rrt_star,
}


# ----------------------------------------------------------------------------
# 5. USER INPUT (click start / goal)
# ----------------------------------------------------------------------------
def draw_map(ax, grid, title=""):
    ax.imshow(grid, cmap="Greys", origin="lower", vmin=0, vmax=1.4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def pick_point(ax, grid, label, color):
    """Wait for one valid (free-cell) mouse click and return (row, col)."""
    ax.set_title(f"Click to choose the {label} point", fontsize=12)
    plt.draw()
    while True:
        pts = plt.ginput(1, timeout=0)
        if not pts:
            raise SystemExit("Window closed - no point selected.")
        c, r = int(round(pts[0][0])), int(round(pts[0][1]))
        if in_bounds(grid, r, c) and not grid[r, c]:
            ax.plot(c, r, "o", color=color, markersize=10)
            plt.draw()
            return (r, c)
        ax.set_title("That cell is blocked - click on a white cell", color="red")
        plt.draw()


def pick_start_goal(grid):
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_map(ax, grid)
    start = pick_point(ax, grid, "START (green)", "lime")
    goal = pick_point(ax, grid, "GOAL (red)", "red")
    plt.close(fig)
    return start, goal


# ----------------------------------------------------------------------------
# 6. PLOTTING
# ----------------------------------------------------------------------------
def plot_result(ax, grid, name, start, goal, path, explored):
    draw_map(ax, grid)
    if explored:
        ex = np.array(explored, dtype=float)
        ax.scatter(ex[:, 1], ex[:, 0], s=4, c="skyblue", alpha=0.6)
    if path:
        p = np.array(path, dtype=float)
        ax.plot(p[:, 1], p[:, 0], "-", color="orange", linewidth=2)
        info = f"len={path_length(path):.1f}  explored={len(explored)}"
    else:
        info = "NO PATH"
    ax.plot(start[1], start[0], "o", color="lime", markersize=8)
    ax.plot(goal[1], goal[0], "o", color="red", markersize=8)
    ax.set_title(f"{name}\n{info}", fontsize=9)


def compare_all(grid, start, goal):
    names = list(PLANNERS)
    cols = 4
    rows = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, name in zip(axes, names):
        path, explored = PLANNERS[name](grid, start, goal)
        plot_result(ax, grid, name.upper(), start, goal, path, explored)
    for ax in axes[len(names):]:
        ax.axis("off")
    fig.suptitle("Planner comparison on the initial map (close window to continue)")
    fig.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------
# 7. DYNAMIC SIMULATION (robot follows path, re-plans when blocked)
# ----------------------------------------------------------------------------
def path_is_blocked(grid, path, idx, lookahead=None):
    remaining = path[idx:] if lookahead is None else path[idx:idx + lookahead]
    return any(grid[cell] for cell in remaining)


class Simulation:
    def __init__(self, static, dyn, start, goal, algo_name):
        self.static, self.dyn = static, dyn
        self.goal, self.robot = goal, start
        self.algo_name, self.planner = algo_name, PLANNERS[algo_name]
        self.path, self.idx, self.replans, self.trail = None, 0, 0, [start]
        self.done, self.failed = False, False
        self.replan(build_occupancy(static, dyn, start, goal))

    def replan(self, grid):
        path, _ = self.planner(grid, self.robot, self.goal)
        self.path, self.idx = path, 0
        self.replans += 1

    def step(self):
        if self.done:
            return
        for o in self.dyn:
            o.step(self.static)
        grid = build_occupancy(self.static, self.dyn, self.robot, self.goal)
        if self.path is None or path_is_blocked(grid, self.path, self.idx):
            self.replan(grid)
        if self.path is None:                       # nothing found: wait
            self.failed = True
            return
        self.failed = False
        if self.idx + 1 < len(self.path):
            self.idx += 1
            self.robot = self.path[self.idx]
            self.trail.append(self.robot)
        if self.robot == self.goal:
            self.done = True


def run_simulation(static, dyn, start, goal, algo_name, max_frames=600):
    sim = Simulation(static, dyn, start, goal, algo_name)
    fig, ax = plt.subplots(figsize=(7.5, 7.5))

    def update(_):
        sim.step()
        grid = build_occupancy(static, dyn)
        ax.clear()
        draw_map(ax, grid)
        if sim.path:
            p = np.array(sim.path[sim.idx:], dtype=float)
            ax.plot(p[:, 1], p[:, 0], "--", color="orange", linewidth=1.5)
        t = np.array(sim.trail, dtype=float)
        ax.plot(t[:, 1], t[:, 0], "-", color="royalblue", linewidth=2)
        ax.plot(sim.robot[1], sim.robot[0], "o", color="blue", markersize=9)
        ax.plot(start[1], start[0], "s", color="lime", markersize=9)
        ax.plot(goal[1], goal[0], "*", color="red", markersize=14)
        status = "GOAL REACHED" if sim.done else ("no path - waiting" if sim.failed else "moving")
        ax.set_title(f"{algo_name.upper()}  |  re-plans: {sim.replans}  |  {status}")
        if sim.done:
            anim.event_source.stop()

    anim = FuncAnimation(fig, update, frames=max_frames, interval=120, repeat=False)
    plt.show()
    return anim


# ----------------------------------------------------------------------------
# 8. MAIN
# ----------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Path planning playground")
    ap.add_argument("--size", type=int, default=40, help="grid size (NxN)")
    ap.add_argument("--density", type=float, default=0.15, help="static obstacle density")
    ap.add_argument("--dyn", type=int, default=6, help="number of moving obstacles")
    ap.add_argument("--seed", type=int, default=None, help="random seed")
    ap.add_argument("--algo", choices=list(PLANNERS), default="astar",
                    help="planner used in the dynamic simulation")
    ap.add_argument("--auto", action="store_true", help="random start/goal, no clicking")
    ap.add_argument("--no-compare", action="store_true", help="skip comparison window")
    ap.add_argument("--save", type=str, default=None,
                    help="save comparison figure to this file instead of showing")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.save:
        plt.switch_backend("Agg")
    random.seed(args.seed)
    static = make_static_map(args.size, args.density, args.seed)
    dyn = make_dynamic_obstacles(args.size, static, args.dyn, args.seed)
    grid = build_occupancy(static, dyn)

    if args.auto:
        rng = np.random.default_rng(args.seed)
        start, goal = random_free_cell(grid, rng), random_free_cell(grid, rng)
    else:
        start, goal = pick_start_goal(grid)
    grid = build_occupancy(static, dyn, start, goal)
    print(f"start={start} goal={goal}")

    if not args.no_compare:
        if args.save:
            names = list(PLANNERS)
            for n in names:
                path, ex = PLANNERS[n](grid, start, goal)
                print(f"{n:10s} path={'yes' if path else 'NO '} "
                      f"len={path_length(path) if path else float('nan'):.1f} explored={len(ex)}")
            compare_all(grid, start, goal)
            plt.savefig(args.save, dpi=100)
            return
        compare_all(grid, start, goal)

    run_simulation(static, dyn, start, goal, args.algo)


if __name__ == "__main__":
    main()
