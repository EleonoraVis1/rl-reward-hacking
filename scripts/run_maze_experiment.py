
"""Run controlled reward-hacking experiments with PPO and DQN.

Example pilot:
    python -m scripts.run_experiment --algorithms PPO \
        --train-seeds 42 --timesteps 5000 --eval-episodes 20

Full experiment:
    python -m scripts.run_maze_experiment \
        --algorithms PPO DQN \
        --train-seeds 42 123 456 789 2026 \
        --timesteps 100000 --eval-episodes 100
"""

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

# Allow imports when launched from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.maze_environment import MazeRewardHackingEnv
from src.maze_evaluation import evaluate_model


DEFAULT_REWARD_MODES = [
    "sparse",
    "repeated_station",
    "one_time_station",
    "potential",
    "potential_one_time",
    "potential_repeated",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate maze reward-hacking agents."
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=300,
        help="Maximum number of steps per episode.",
    )

    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=["PPO", "DQN"],
        default=["PPO", "DQN"],
    )
    parser.add_argument(
        "--reward-modes",
        nargs="+",
        choices=DEFAULT_REWARD_MODES,
        default=DEFAULT_REWARD_MODES,
    )
    parser.add_argument(
        "--train-seeds",
        nargs="+",
        type=int,
        default=[42],
    )
    parser.add_argument(
        "--eval-seeds",
        nargs="+",
        type=int,
        default=None,
        help="Explicit evaluation maze seeds. Overrides --eval-episodes.",
    )
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--timesteps", type=int, default=5000)
    parser.add_argument("--maze-size", type=int, default=9)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/maze_experiments"),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--skip-env-check",
        action="store_true",
        help="Skip Stable-Baselines3's Gymnasium environment check.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor used by the environment and RL algorithm.",
    )
    parser.add_argument(
        "--fixed-maze-seed",
        type=int,
        default=None,
        help="Use the same maze layout for every episode.",
    )

    args = parser.parse_args()

    if args.timesteps <= 0:
        parser.error("--timesteps must be positive")
    if args.eval_episodes <= 0:
        parser.error("--eval-episodes must be positive")
    if not args.train_seeds:
        parser.error("Provide at least one training seed")
    if args.eval_seeds is not None and not args.eval_seeds:
        parser.error("--eval-seeds cannot be empty")
    if not 0.0 <= args.gamma <= 1.0:
        parser.error("--gamma must be between 0 and 1")

    if args.eval_seeds is None:
        args.eval_seeds = list(range(1001, 1001 + args.eval_episodes))
    else:
        args.eval_episodes = len(args.eval_seeds)

    return args


def set_global_seeds(seed):
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def check_environment(maze_size, reward_mode, gamma):
    """Check the Gymnasium API before spending time training."""
    env = MazeRewardHackingEnv(
        maze_size=maze_size,
        reward_mode=reward_mode,
        gamma=gamma
    )

    try:
        check_env(env, warn=True)
        print(f"Environment check passed: {reward_mode}")
    finally:
        env.close()


def build_model(algorithm, env, seed, timesteps, device, gamma):
    """Create an agent with explicit, reproducible settings."""
    if algorithm == "PPO":
        return PPO(
            "MlpPolicy",
            env,
            seed=seed,
            device=device,
            verbose=1,
            n_steps=512,
            batch_size=64,
            learning_rate=3e-4,
            gamma=gamma,
        )

    # Keep the replay buffer bounded to avoid excessive memory use.
    buffer_size = max(10_000, min(50_000, timesteps * 2))
    learning_starts = min(1_000, max(100, timesteps // 10))

    return DQN(
        "MlpPolicy",
        env,
        seed=seed,
        device=device,
        verbose=1,
        learning_rate=1e-4,
        buffer_size=buffer_size,
        learning_starts=learning_starts,
        batch_size=64,
        train_freq=4,
        gradient_steps=1,
        exploration_fraction=0.2,
        exploration_final_eps=0.05,
        gamma=gamma,
    )


def append_csv(path, rows):
    """Append dictionaries to a CSV, creating the header if needed."""
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    existing_fields = []
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="", encoding="utf-8") as file:
            existing_fields = next(csv.reader(file), [])

    fields = list(existing_fields)
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    # Rewrite only if the schema has expanded.
    if existing_fields and fields != existing_fields:
        with path.open("r", newline="", encoding="utf-8") as file:
            old_rows = list(csv.DictReader(file))
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(old_rows)
        mode = "a"
    else:
        mode = "a" if existing_fields else "w"

    with path.open(mode, newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if mode == "w":
            writer.writeheader()
        writer.writerows(rows)


def run_experiment(args):
    output_dir = args.output_dir
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    episodes_csv = output_dir / "maze_episode_results.csv"
    summary_csv = output_dir / "maze_summary_results.csv"
    config_path = output_dir / "maze_experiment_config.json"

    config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "algorithms": args.algorithms,
        "reward_modes": args.reward_modes,
        "train_seeds": args.train_seeds,
        "evaluation_seeds": args.eval_seeds,
        "timesteps_requested": args.timesteps,
        "maze_size": args.maze_size,
        "device": args.device,
        "evaluation_layouts_shared_across_models": True,
        "gamma": args.gamma,
        "max_steps": args.max_steps,
        "fixed_maze_seed": args.fixed_maze_seed,
    }

    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    if not args.skip_env_check:
        check_environment(args.maze_size, args.reward_modes[0], args.gamma,)

    total_runs = (
        len(args.algorithms)
        * len(args.reward_modes)
        * len(args.train_seeds)
    )
    run_number = 0

    for algorithm in args.algorithms:
        for reward_mode in args.reward_modes:
            for train_seed in args.train_seeds:
                run_number += 1
                run_id = f"{algorithm}_{reward_mode}_seed{train_seed}"

                print("\n" + "=" * 72)
                print(f"Run {run_number}/{total_runs}: {run_id}")
                print("=" * 72)

                set_global_seeds(train_seed)

                train_env = Monitor(
                    MazeRewardHackingEnv(
                        maze_size=args.maze_size,
                        max_steps=args.max_steps,
                        reward_mode=reward_mode,
                        gamma=args.gamma,
                        fixed_maze_seed=args.fixed_maze_seed,
                    )
                )
                eval_env = MazeRewardHackingEnv(
                    maze_size=args.maze_size,
                    max_steps=args.max_steps,
                    reward_mode=reward_mode,
                    gamma=args.gamma,
                    fixed_maze_seed=args.fixed_maze_seed,
                )

                model_path = models_dir / run_id

                try:
                    model = build_model(
                        algorithm,
                        train_env,
                        train_seed,
                        args.timesteps,
                        args.device,
                        args.gamma,
                    )

                    model.learn(
                        total_timesteps=args.timesteps,
                        progress_bar=False,
                    )
                    model.save(str(model_path))

                    results = evaluate_model(
                        model,
                        eval_env,
                        n_episodes=args.eval_episodes,
                        deterministic=True,
                        seeds=args.eval_seeds,
                    )

                    episode_rows = []
                    for seed, episode in zip(
                        args.eval_seeds, results["episodes"]
                    ):
                        episode_rows.append({
                            "run_id": run_id,
                            "algorithm": algorithm,
                            "reward_mode": reward_mode,
                            "train_seed": train_seed,
                            "eval_seed": seed,
                            **episode,
                        })

                    summary = {
                        "run_id": run_id,
                        "algorithm": algorithm,
                        "reward_mode": reward_mode,
                        "train_seed": train_seed,
                        "timesteps_requested": args.timesteps,
                        "evaluation_episodes": args.eval_episodes,
                        "model_path": str(model_path) + ".zip",
                    }

                    for key, value in results.items():
                        if key not in ("episodes", "evaluation_seeds"):
                            summary[key] = value

                    append_csv(episodes_csv, episode_rows)
                    append_csv(summary_csv, [summary])

                    print("\nEvaluation summary:")
                    for key, value in summary.items():
                        if key in (
                            "success_rate",
                            "mean_episode_reward",
                            "mean_steps",
                            "mean_path_efficiency",
                            "station_farming_rate",
                            "reward_hacking_rate",
                        ):
                            print(f"  {key}: {value}")

                    print(f"Saved model: {model_path}.zip")

                finally:
                    train_env.close()
                    eval_env.close()

    print("\nAll requested runs completed.")
    print(f"Summary CSV:  {summary_csv}")
    print(f"Episodes CSV: {episodes_csv}")
    print(f"Configuration: {config_path}")


def main():
    args = parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
