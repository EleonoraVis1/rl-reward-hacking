# -*- coding: utf-8 -*-
"""
Created on Sun Nov  1 14:06:59 2026

@author: zarni
"""


from src.maze_environment import MazeRewardHackingEnv


def run_random(seed):
    env = MazeRewardHackingEnv(
        reward_mode="potential",
        maze_size=9,
        max_steps=1000,
        gamma=0.99,
    )

    obs, info = env.reset(seed=seed)
    total_reward = 0.0

    while True:
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if terminated or truncated:
            break

    result = {
        "seed": seed,
        "success": info["success"],
        "steps": info["steps"],
        "reward": round(total_reward, 2),
    }

    env.close()
    return result


if __name__ == "__main__":
    results = [run_random(seed) for seed in range(1001, 1051)]

    for result in results:
        print(result)

    success_rate = sum(r["success"] for r in results) / len(results)
    mean_reward = sum(r["reward"] for r in results) / len(results)

    print(f"\nRandom policy success rate: {success_rate:.1%}")
    print(f"Random policy mean reward: {mean_reward:.2f}")


