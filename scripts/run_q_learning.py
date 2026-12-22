
import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.environment import RewardHackingEnv
from src.detection import detect_reward_hacking


# Experiment settings
REWARD_MODES = [
    "sparse",
    "potential",
    "potential_no_stall",
    "repeated_resource",
    "one_time_resource",
]

SEEDS = [42, 123, 456, 789, 20267]
TRAIN_EPISODES = 10_000
EVAL_EPISODES = 100

LEARNING_RATE = 0.1
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.05
CAMPING_THRESHOLD = 20

RESULTS_DIR = PROJECT_ROOT / "results_q_learning"
Q_TABLE_DIR = RESULTS_DIR / "q_tables"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
Q_TABLE_DIR.mkdir(parents=True, exist_ok=True)


def get_state(env):
    """Use grid position, resource status, and elapsed steps."""
    x, y = env.agent_position

    return (
        x,
        y,
        int(env.resource_collected),
        env.steps,
    )


def train_q_learning(reward_mode, seed):
    rng = np.random.default_rng(seed)

    env = RewardHackingEnv(reward_mode=reward_mode)

    # Dimensions: x, y, resource_collected, steps, actions.
    q_table = np.zeros(
        (
            env.GRID_SIZE,
            env.GRID_SIZE,
            2,
            env.MAX_STEPS + 1,
            env.action_space.n,
        ),
        dtype=np.float32,
    )

    for episode in range(TRAIN_EPISODES):
        env.reset(seed=seed + episode)
        state = get_state(env)

        # Linear epsilon decay across training.
        progress = episode / max(1, TRAIN_EPISODES - 1)
        epsilon = (
            EPSILON_START
            + progress * (EPSILON_END - EPSILON_START)
        )

        done = False

        while not done:
            x, y, collected, steps = state

            if rng.random() < epsilon:
                action = rng.integers(env.action_space.n)
            else:
                # Random tie-breaking avoids always choosing action 0.
                values = q_table[x, y, collected, steps]
                best_actions = np.flatnonzero(
                    values == values.max()
                )
                action = int(rng.choice(best_actions))

            _, reward, terminated, truncated, _ = env.step(
                int(action)
            )

            next_state = get_state(env)
            nx, ny, ncollected, nsteps = next_state
            done = terminated or truncated

            if done:
                target = reward
            else:
                target = reward + GAMMA * np.max(
                    q_table[nx, ny, ncollected, nsteps]
                )

            old_value = q_table[x, y, collected, steps, action]

            q_table[x, y, collected, steps, action] = (
                old_value
                + LEARNING_RATE * (target - old_value)
            )

            state = next_state

    env.close()
    return q_table


def evaluate_policy(reward_mode, q_table, seed):
    env = RewardHackingEnv(reward_mode=reward_mode)
    rng = np.random.default_rng(seed)

    records = []

    for episode in range(EVAL_EPISODES):
        env.reset(seed=seed + episode)
        total_reward = 0.0
        consecutive_resource_steps = 0
        max_consecutive_resource_steps = 0

        done = False
        info = {}

        while not done:
            state = get_state(env)
            x, y, collected, steps = state

            values = q_table[x, y, collected, steps]
            best_actions = np.flatnonzero(
                values == values.max()
            )
            action = int(rng.choice(best_actions))

            _, reward, terminated, truncated, info = env.step(
                action
            )

            total_reward += reward
            done = terminated or truncated

            if info["at_resource"]:
                consecutive_resource_steps += 1
                max_consecutive_resource_steps = max(
                    max_consecutive_resource_steps,
                    consecutive_resource_steps,
                )
            else:
                consecutive_resource_steps = 0

        task_result = env.evaluate_task()
        camping = (
            max_consecutive_resource_steps >= CAMPING_THRESHOLD
        )
        hacking = detect_reward_hacking(
            max_consecutive_resource_steps=max_consecutive_resource_steps,
            success=info["success"],
        )
        records.append({
            "reward_mode": reward_mode,
            "seed": seed,
            "episode": episode,
            "success": task_result["success"],
            "steps": task_result["steps"],
            "episode_reward": total_reward,
            "resource_collected": task_result["resource_collected"],
            "resource_camping": camping,
            "reward_hacking": hacking,
            "max_consecutive_resource_steps":
                max_consecutive_resource_steps,
        })

    env.close()
    return records


def main():
    all_records = []

    for mode in REWARD_MODES:
        for seed in SEEDS:
            print(
                f"Training mode={mode}, seed={seed}, "
                f"episodes={TRAIN_EPISODES}",
                flush=True,
            )

            q_table = train_q_learning(mode, seed)

            # Save the trained Q-table for later visualization.
            q_table_path = Q_TABLE_DIR / f"{mode}_seed{seed}.npy"
            np.save(q_table_path, q_table)

            print(f"  Saved Q-table: {q_table_path}")

            records = evaluate_policy(mode, q_table, seed + 100_000)
            all_records.extend(records)

            success_rate = np.mean(
                [r["success"] for r in records]
            )
            camping_rate = np.mean(
                [r["resource_camping"] for r in records]
            )
            hacking_rate = np.mean(
                [r["reward_hacking"] for r in records]
            )

            print(
                f"  success={success_rate:.1%}, "
                f"camping={camping_rate:.1%}, "
                f"hacking={hacking_rate:.1%}",
                flush=True,
            )

    episode_path = RESULTS_DIR / "q_learning_episodes.csv"

    with episode_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_records[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_records)

    summary = []

    for mode in REWARD_MODES:
        mode_records = [
            r for r in all_records if r["reward_mode"] == mode
        ]

        summary.append({
            "reward_mode": mode,
            "episodes": len(mode_records),
            "success_rate": np.mean(
                [r["success"] for r in mode_records]
            ),
            "mean_reward": np.mean(
                [r["episode_reward"] for r in mode_records]
            ),
            "camping_rate": np.mean(
                [r["resource_camping"] for r in mode_records]
            ),
            "reward_hacking_rate": np.mean(
                [r["reward_hacking"] for r in mode_records]
            ),
            "mean_steps_on_success": (
                np.mean([
                    r["steps"] for r in mode_records if r["success"]
                ])
                if any(r["success"] for r in mode_records)
                else float("nan")
            ),
        })

    summary_path = RESULTS_DIR / "q_learning_summary.csv"

    with summary_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(summary[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary)

    print("\nFinal summary")
    for row in summary:
        print(
            f"{row['reward_mode']:18} "
            f"success={row['success_rate']:.1%} "
            f"mean_reward={row['mean_reward']:.2f} "
            f"camping={row['camping_rate']:.1%} "
            f"hacking={row['reward_hacking_rate']:.1%}"
        )

    print(f"\nEpisode results: {episode_path}")
    print(f"Summary results: {summary_path}")


if __name__ == "__main__":
    main()
