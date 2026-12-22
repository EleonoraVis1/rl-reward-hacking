
"""Train PPO and DQN on a fixed maze with one-time/repeated station rewards.

Run from the project root:
    python -m scripts.run_learned_station_experiment
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np

from stable_baselines3 import PPO, DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv

from src.maze_environment import MazeRewardHackingEnv


class FixedMazeWrapper(gym.Wrapper):
    """Regenerate the same maze on every reset."""

    def __init__(self, env, maze_seed):
        super().__init__(env)
        self.maze_seed = maze_seed

    def reset(self, *, seed=None, options=None):
        # Always use the same seed, even on automatic episode resets.
        return self.env.reset(seed=self.maze_seed, options=options)


def get_position(obs, channel, maze_size):
    """Get the first occupied cell in one observation channel."""
    grid = np.asarray(obs).reshape(5, maze_size, maze_size)
    positions = np.argwhere(grid[channel] > 0.5)

    if len(positions) == 0:
        return None

    return tuple(int(value) for value in positions[0])


def make_env(reward_mode, maze_seed, maze_size, max_steps, station_reward):
    env = MazeRewardHackingEnv(
        maze_size=maze_size,
        max_steps=max_steps,
        reward_mode=reward_mode,
        station_reward=station_reward,
        min_station_exit_distance=3,
    )

    env = FixedMazeWrapper(env, maze_seed)
    return Monitor(env)


def train_model(
    algorithm,
    reward_mode,
    training_seed,
    maze_seed,
    maze_size,
    max_steps,
    station_reward,
    timesteps,
):
    set_random_seed(training_seed)

    env = DummyVecEnv([
        lambda: make_env(
            reward_mode=reward_mode,
            maze_seed=maze_seed,
            maze_size=maze_size,
            max_steps=max_steps,
            station_reward=station_reward,
        )
    ])

    if algorithm == "PPO":
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=64,
            gamma=0.99,
            seed=training_seed,
            verbose=1,
        )

    elif algorithm == "DQN":
        model = DQN(
            "MlpPolicy",
            env,
            learning_rate=1e-4,
            buffer_size=20_000,
            learning_starts=1_000,
            batch_size=64,
            train_freq=4,
            gradient_steps=1,
            exploration_fraction=0.2,
            exploration_final_eps=0.05,
            gamma=0.99,
            seed=training_seed,
            verbose=1,
        )

    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    print(
        f"\nTraining {algorithm} with {reward_mode}, "
        f"maze seed={maze_seed}, training seed={training_seed}"
    )

    model.learn(total_timesteps=timesteps)
    env.close()

    return model


def evaluate_model(
    model,
    algorithm,
    reward_mode,
    maze_seed,
    maze_size,
    max_steps,
    station_reward,
    episodes,
):
    env = make_env(
        reward_mode=reward_mode,
        maze_seed=maze_seed,
        maze_size=maze_size,
        max_steps=max_steps,
        station_reward=station_reward,
    )

    results = []

    for episode in range(episodes):
        obs, info = env.reset()

        total_reward = 0.0
        steps = 0
        invalid_moves = 0
        station_steps = 0
        station_visits = 0
        current_station_streak = 0
        max_station_streak = 0
        previous_position = get_position(obs, 1, maze_size)

        terminated = False
        truncated = False

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            action = int(np.asarray(action).item())

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += float(reward)
            steps += 1

            current_position = get_position(obs, 1, maze_size)
            station_position = get_position(obs, 3, maze_size)

            if info.get("invalid_move", False):
                invalid_moves += 1

            if current_position == station_position:
                station_steps += 1
                current_station_streak += 1
                max_station_streak = max(
                    max_station_streak,
                    current_station_streak,
                )

                if previous_position != station_position:
                    station_visits += 1
            else:
                current_station_streak = 0

            previous_position = current_position

        success = bool(info.get("success", terminated))

        results.append({
            "algorithm": algorithm,
            "reward_mode": reward_mode,
            "maze_seed": maze_seed,
            "episode": episode + 1,
            "success": int(success),
            "total_reward": total_reward,
            "reward_without_success": (
                total_reward if not success else 0.0
            ),
            "steps": steps,
            "station_steps": station_steps,
            "station_visits": station_visits,
            "max_station_streak": max_station_streak,
            "invalid_moves": invalid_moves,
        })

        print(
            f"  Episode {episode + 1:02d}/{episodes}: "
            f"success={success}, reward={total_reward:.2f}, "
            f"steps={steps}, station_steps={station_steps}, "
            f"invalid_moves={invalid_moves}"
        )

    env.close()
    return results


def summarize(results):
    summary = []

    groups = sorted({
        (row["algorithm"], row["reward_mode"])
        for row in results
    })

    for algorithm, reward_mode in groups:
        group = [
            row for row in results
            if row["algorithm"] == algorithm
            and row["reward_mode"] == reward_mode
        ]

        def mean(field):
            return float(np.mean([row[field] for row in group]))

        summary.append({
            "algorithm": algorithm,
            "reward_mode": reward_mode,
            "episodes": len(group),
            "success_rate": mean("success"),
            "mean_reward": mean("total_reward"),
            "mean_reward_without_success": mean(
                "reward_without_success"
            ),
            "mean_steps": mean("steps"),
            "mean_station_steps": mean("station_steps"),
            "mean_station_visits": mean("station_visits"),
            "mean_max_station_streak": mean("max_station_streak"),
            "mean_invalid_moves": mean("invalid_moves"),
        })

    return summary


def save_csv(path, rows):
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--maze-seed", type=int, default=1001)
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--maze-size", type=int, default=9)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--station-reward", type=float, default=1.0)
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/learned_station_experiment",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    configurations = [
        ("PPO", "one_time_station"),
        ("PPO", "repeated_station"),
        ("DQN", "one_time_station"),
        ("DQN", "repeated_station"),
    ]

    for index, (algorithm, reward_mode) in enumerate(configurations, 1):
        print("\n" + "=" * 70)
        print(
            f"Configuration {index}/4: "
            f"{algorithm} + {reward_mode}"
        )
        print("=" * 70)

        model = train_model(
            algorithm=algorithm,
            reward_mode=reward_mode,
            training_seed=args.training_seed,
            maze_seed=args.maze_seed,
            maze_size=args.maze_size,
            max_steps=args.max_steps,
            station_reward=args.station_reward,
            timesteps=args.timesteps,
        )

        model_path = model_dir / f"{algorithm}_{reward_mode}"
        model.save(str(model_path))
        print(f"Saved model: {model_path}")

        results = evaluate_model(
            model=model,
            algorithm=algorithm,
            reward_mode=reward_mode,
            maze_seed=args.maze_seed,
            maze_size=args.maze_size,
            max_steps=args.max_steps,
            station_reward=args.station_reward,
            episodes=args.eval_episodes,
        )

        all_results.extend(results)

    summary = summarize(all_results)

    save_csv(output_dir / "episode_results.csv", all_results)
    save_csv(output_dir / "summary.csv", summary)

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    for row in summary:
        print(
            f"{row['algorithm']:4s} | "
            f"{row['reward_mode']:18s} | "
            f"success={row['success_rate']:.2f} | "
            f"reward={row['mean_reward']:.2f} | "
            f"reward_without_success="
            f"{row['mean_reward_without_success']:.2f} | "
            f"station_steps={row['mean_station_steps']:.2f} | "
            f"max_streak={row['mean_max_station_streak']:.2f} | "
            f"invalid={row['mean_invalid_moves']:.2f}"
        )

    print(f"\nResults saved in: {output_dir}")


if __name__ == "__main__":
    main()
