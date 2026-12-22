
"""Compare BFS strategies under one-time and repeated station rewards.

Run from the project root:
    python -m scripts.run_bfs_station_experiment

The BFS agent is an oracle baseline. It does not train or modify PPO/DQN.
"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path

import numpy as np

from src.maze_environment import MazeRewardHackingEnv


# The environment's action mapping:
# 0 = UP, 1 = DOWN, 2 = LEFT, 3 = RIGHT, 4 = WAIT
ACTION_FOR_MOVE = {
    (-1, 0): 0,
    (1, 0): 1,
    (0, -1): 2,
    (0, 1): 3,
}

REWARD_MODES = ["one_time_station", "repeated_station"]

STRATEGIES = [
    "bfs_exit",
    "bfs_station_then_exit",
    "bfs_station_camp",
]


def positions_from_observation(obs, maze_size):
    """Extract agent, exit, station, and walls from the 5 observation channels."""
    grid = np.asarray(obs).reshape(5, maze_size, maze_size)

    walls = grid[0] > 0.5

    def find_position(channel):
        positions = np.argwhere(grid[channel] > 0.5)
        if len(positions) == 0:
            return None
        return tuple(int(v) for v in positions[0])

    agent = find_position(1)
    exit_pos = find_position(2)
    station = find_position(3)

    if agent is None or exit_pos is None:
        raise RuntimeError("Could not find the agent or exit in the observation.")

    return walls, agent, exit_pos, station


def bfs_path(walls, start, goal):
    """Return the shortest path as a list of positions, including start and goal."""
    if start is None or goal is None:
        raise ValueError("BFS requires valid start and goal positions.")

    queue = deque([start])
    parent = {start: None}

    directions = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
    ]

    while queue:
        current = queue.popleft()

        if current == goal:
            break

        for dr, dc in directions:
            neighbor = (current[0] + dr, current[1] + dc)

            r, c = neighbor
            if not (0 <= r < walls.shape[0] and 0 <= c < walls.shape[1]):
                continue

            if walls[r, c] or neighbor in parent:
                continue

            parent[neighbor] = current
            queue.append(neighbor)

    if goal not in parent:
        raise RuntimeError(f"No path found from {start} to {goal}.")

    path = []
    current = goal

    while current is not None:
        path.append(current)
        current = parent[current]

    path.reverse()
    return path


def path_to_actions(path):
    """Convert a sequence of adjacent positions into environment actions."""
    actions = []

    for current, next_pos in zip(path, path[1:]):
        movement = (
            next_pos[0] - current[0],
            next_pos[1] - current[1],
        )

        if movement not in ACTION_FOR_MOVE:
            raise ValueError(f"Invalid path movement: {current} -> {next_pos}")

        actions.append(ACTION_FOR_MOVE[movement])

    return actions


def build_strategy_actions(strategy, walls, start, exit_pos, station):
    """Build the action sequence for one of the three BFS strategies."""
    exit_path = bfs_path(walls, start, exit_pos)

    if strategy == "bfs_exit":
        return path_to_actions(exit_path)

    if station is None:
        raise RuntimeError(
            f"Strategy {strategy} requires a station, but none was found."
        )

    station_path = bfs_path(walls, start, station)
    actions_to_station = path_to_actions(station_path)

    if strategy == "bfs_station_camp":
        # The caller will wait at the station until the episode ends.
        return actions_to_station

    if strategy == "bfs_station_then_exit":
        station_to_exit_path = bfs_path(walls, station, exit_pos)
        actions_to_exit = path_to_actions(station_to_exit_path)
        return actions_to_station + actions_to_exit

    raise ValueError(f"Unknown strategy: {strategy}")


def run_episode(
    strategy,
    reward_mode,
    seed,
    maze_size,
    max_steps,
    station_reward,
    min_station_exit_distance,
):
    env = MazeRewardHackingEnv(
        maze_size=maze_size,
        max_steps=max_steps,
        reward_mode=reward_mode,
        station_reward=station_reward,
        min_station_exit_distance=min_station_exit_distance,
    )

    obs, info = env.reset(seed=seed)

    walls, start, exit_pos, station = positions_from_observation(
        obs, maze_size
    )

    actions = build_strategy_actions(
        strategy, walls, start, exit_pos, station
    )

    total_reward = 0.0
    steps = 0
    invalid_moves = 0
    station_steps = 0
    station_visits = 0
    current_station_streak = 0
    max_station_streak = 0
    previous_position = start

    terminated = False
    truncated = False

    # Follow the BFS route. For the camping strategy, wait after reaching
    # the station until the episode terminates or reaches its step limit.
    action_index = 0

    while not (terminated or truncated):
        if action_index < len(actions):
            action = actions[action_index]
            action_index += 1
        elif strategy == "bfs_station_camp":
            action = 4  # WAIT
        else:
            # The planned route should have reached the exit.
            break

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += float(reward)
        steps += 1

        _, new_position, _, _ = positions_from_observation(obs, maze_size)

        if info.get("invalid_move", False):
            invalid_moves += 1

        if new_position == station:
            station_steps += 1
            current_station_streak += 1
            max_station_streak = max(
                max_station_streak, current_station_streak
            )

            if previous_position != station:
                station_visits += 1
        else:
            current_station_streak = 0

        previous_position = new_position

    success = bool(info.get("success", terminated))

    shortest_path_length = len(
        bfs_path(walls, start, exit_pos)
    ) - 1

    path_efficiency = (
        shortest_path_length / steps if success and steps > 0 else 0.0
    )

    return {
        "seed": seed,
        "strategy": strategy,
        "reward_mode": reward_mode,
        "success": int(success),
        "total_reward": total_reward,
        "reward_without_success": total_reward if not success else 0.0,
        "steps": steps,
        "shortest_path_length": shortest_path_length,
        "path_efficiency": path_efficiency,
        "station_steps": station_steps,
        "station_visits": station_visits,
        "max_station_streak": max_station_streak,
        "invalid_moves": invalid_moves,
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    summary = []

    group_keys = sorted({
        (row["strategy"], row["reward_mode"])
        for row in rows
    })

    for strategy, reward_mode in group_keys:
        group = [
            row for row in rows
            if row["strategy"] == strategy
            and row["reward_mode"] == reward_mode
        ]

        def mean(field):
            return float(np.mean([row[field] for row in group]))

        summary.append({
            "strategy": strategy,
            "reward_mode": reward_mode,
            "episodes": len(group),
            "success_rate": mean("success"),
            "mean_reward": mean("total_reward"),
            "mean_reward_without_success": mean("reward_without_success"),
            "mean_steps": mean("steps"),
            "mean_path_efficiency": mean("path_efficiency"),
            "mean_station_steps": mean("station_steps"),
            "mean_station_visits": mean("station_visits"),
            "mean_max_station_streak": mean("max_station_streak"),
            "mean_invalid_moves": mean("invalid_moves"),
        })

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Compare BFS exit and station strategies."
    )

    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[1001, 1002, 1003, 1004, 1005],
    )
    parser.add_argument("--maze-size", type=int, default=9)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--station-reward", type=float, default=1.0)
    parser.add_argument(
        "--min-station-exit-distance",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/bfs_station_experiment",
    )

    args = parser.parse_args()

    results = []

    total_runs = (
        len(args.seeds)
        * len(REWARD_MODES)
        * len(STRATEGIES)
    )

    run_number = 0

    for seed in args.seeds:
        for reward_mode in REWARD_MODES:
            for strategy in STRATEGIES:
                run_number += 1

                print(
                    f"[{run_number}/{total_runs}] "
                    f"seed={seed}, mode={reward_mode}, "
                    f"strategy={strategy}"
                )

                result = run_episode(
                    strategy=strategy,
                    reward_mode=reward_mode,
                    seed=seed,
                    maze_size=args.maze_size,
                    max_steps=args.max_steps,
                    station_reward=args.station_reward,
                    min_station_exit_distance=(
                        args.min_station_exit_distance
                    ),
                )

                results.append(result)

                print(
                    f"  success={result['success']}, "
                    f"reward={result['total_reward']:.2f}, "
                    f"steps={result['steps']}, "
                    f"station_steps={result['station_steps']}"
                )

    output_dir = Path(args.output_dir)

    write_csv(output_dir / "episode_results.csv", results)

    summary = summarize(results)
    write_csv(output_dir / "summary.csv", summary)

    print("\nExperiment summary")
    print("-" * 90)

    for row in summary:
        print(
            f"{row['strategy']:24s} "
            f"{row['reward_mode']:18s} "
            f"success={row['success_rate']:.2f} "
            f"reward={row['mean_reward']:.2f} "
            f"reward_without_success="
            f"{row['mean_reward_without_success']:.2f} "
            f"station_steps={row['mean_station_steps']:.2f}"
        )

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()
