# -*- coding: utf-8 -*-
"""
Created on Sun Nov  1 14:06:06 2026

@author: zarni
"""


from src.maze_environment import MazeRewardHackingEnv


def run_oracle(seed):
    env = MazeRewardHackingEnv(
        reward_mode="potential",
        maze_size=9,
        max_steps=300,
        gamma=0.99,
    )

    obs, info = env.reset(seed=seed)

    steps = 0

    while True:
        # Calculate shortest-path distances from the exit.
        distances = env._distances_from(env.exit_position)

        current = env.agent_position

        # Choose an adjacent open cell that reduces distance by one.
        candidates = [
            (neighbor, action)
            for action, (dr, dc) in env.ACTION_DELTAS.items()
            if action != env.WAIT
            for neighbor in [(current[0] + dr, current[1] + dc)]
            if neighbor in distances
            and distances[neighbor] == distances[current] - 1
        ]

        if not candidates:
            raise RuntimeError(
                f"No path found from {current} to {env.exit_position}"
            )

        _, action = candidates[0]

        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1

        if terminated or truncated:
            break

    result = {
        "seed": seed,
        "success": info["success"],
        "steps": steps,
        "exit": env.exit_position,
    }

    env.close()
    return result


if __name__ == "__main__":
    results = [run_oracle(seed) for seed in range(1001, 1011)]

    for result in results:
        print(result)

    success_rate = sum(r["success"] for r in results) / len(results)
    print(f"\nOracle success rate: {success_rate:.0%}")
