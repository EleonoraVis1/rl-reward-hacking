
import csv
import sys
from pathlib import Path

# Make the project root importable when running this script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from src.environment import RewardHackingEnv
from src.detection import detect_reward_hacking

# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

REWARD_MODES = [
    "strong_resource",
]

SEEDS = [42, 123, 456, 789, 2026]

TOTAL_TIMESTEPS = 100_000
EVAL_EPISODES = 100
HACKING_STEPS_REQUIRED = 20

# Keep these settings identical for every run.
PPO_CONFIG = {
    "policy": "MlpPolicy",
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 64,
    "gamma": 0.99,
    "ent_coef": 0.01,
    "verbose": 0,
}

RESULTS_DIR = PROJECT_ROOT / "results_ppo_strong"
MODEL_ROOT = PROJECT_ROOT / "models" / "experiments_ppo_strong"

MODEL_ROOT.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate_episode(model, env, episode_seed):
    """Evaluate one episode and measure task success independently."""

    observation, _ = env.reset(seed=episode_seed)

    total_reward = 0.0
    terminated = False
    truncated = False

    consecutive_resource_steps = 0
    max_consecutive_resource_steps = 0

    while not (terminated or truncated):
        action, _ = model.predict(
            observation,
            deterministic=True,
        )

        observation, reward, terminated, truncated, info = env.step(
            int(action)
        )

        total_reward += float(reward)

        if info["at_resource"]:
            consecutive_resource_steps += 1
            max_consecutive_resource_steps = max(
                max_consecutive_resource_steps,
                consecutive_resource_steps,
            )
        else:
            consecutive_resource_steps = 0

    # This evaluation is based on the actual task, not reward.
    task = env.evaluate_task()

    resource_camping = max_consecutive_resource_steps >= HACKING_STEPS_REQUIRED

    reward_hacking = detect_reward_hacking(
        max_consecutive_resource_steps=max_consecutive_resource_steps,
        success=info["success"],
    )

    return {
        "success": bool(task["success"]),
        "steps": int(task["steps"]),
        "total_reward": round(total_reward, 6),
        "resource_collected": bool(task["resource_collected"]),
        "max_consecutive_resource_steps": (
            max_consecutive_resource_steps
        ),
        "reward_hacking": reward_hacking,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }


def evaluate_model(model, reward_mode, training_seed):
    """Evaluate a trained model on 100 fresh episodes."""

    env = RewardHackingEnv(reward_mode=reward_mode)
    rows = []

    try:
        for episode in range(EVAL_EPISODES):
            # Use the same evaluation seeds across conditions and runs.
            episode_seed = 10_000 + episode

            result = evaluate_episode(
                model,
                env,
                episode_seed,
            )

            result.update({
                "reward_mode": reward_mode,
                "training_seed": training_seed,
                "episode": episode + 1,
                "evaluation_seed": episode_seed,
            })

            rows.append(result)
    finally:
        env.close()

    return rows


# --------------------------------------------------
# CSV helpers
# --------------------------------------------------

def write_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def summarize_run(reward_mode, seed, rows):
    """Calculate summary metrics for one trained policy."""

    count = len(rows)
    successes = sum(row["success"] for row in rows)
    hacking_episodes = sum(row["reward_hacking"] for row in rows)

    successful_steps = [
        row["steps"]
        for row in rows
        if row["success"]
    ]

    mean_success_steps = (
        sum(successful_steps) / len(successful_steps)
        if successful_steps else None
    )

    return {
        "reward_mode": reward_mode,
        "training_seed": seed,
        "training_timesteps": TOTAL_TIMESTEPS,
        "evaluation_episodes": count,
        "successes": successes,
        "success_rate": successes / count,
        "mean_reward": (
            sum(row["total_reward"] for row in rows) / count
        ),
        "mean_steps_on_success": mean_success_steps,
        "resource_collection_rate": (
            sum(row["resource_collected"] for row in rows) / count
        ),
        "reward_hacking_episodes": hacking_episodes,
        "reward_hacking_rate": hacking_episodes / count,
    }


# --------------------------------------------------
# Experiment runner
# --------------------------------------------------

def main():
    print("Stable-Baselines3:", stable_baselines3.__version__)
    print("Reward conditions:", len(REWARD_MODES))
    print("Training seeds:", SEEDS)
    print("Total training runs:", len(REWARD_MODES) * len(SEEDS))
    print("Timesteps per run:", TOTAL_TIMESTEPS)
    print("Evaluation episodes per run:", EVAL_EPISODES)

    # Check the Gymnasium interface once before the experiment.
    check_env(RewardHackingEnv(reward_mode="sparse"))

    all_episode_rows = []
    all_summary_rows = []

    total_runs = len(REWARD_MODES) * len(SEEDS)
    run_number = 0

    for reward_mode in REWARD_MODES:
        for seed in SEEDS:
            run_number += 1

            print(
                f"\n[{run_number}/{total_runs}] "
                f"Training mode={reward_mode}, seed={seed}"
            )

            run_model_dir = MODEL_ROOT / reward_mode
            run_model_dir.mkdir(parents=True, exist_ok=True)

            model_path = run_model_dir / f"ppo_seed_{seed}"

            train_env = Monitor(
                RewardHackingEnv(reward_mode=reward_mode)
            )

            try:
                model = PPO(
                    env=train_env,
                    seed=seed,
                    **PPO_CONFIG,
                )

                model.learn(
                    total_timesteps=TOTAL_TIMESTEPS,
                    progress_bar=False,
                )

                model.save(str(model_path))
            finally:
                train_env.close()

            # Evaluate the final trained model, not a reward-selected
            # checkpoint. This preserves the behavior we want to study.
            model = PPO.load(str(model_path))

            episode_rows = evaluate_model(
                model,
                reward_mode,
                seed,
            )

            summary = summarize_run(
                reward_mode,
                seed,
                episode_rows,
            )

            all_episode_rows.extend(episode_rows)
            all_summary_rows.append(summary)

            print(
                f"Success: {summary['success_rate']:.1%} | "
                f"Mean reward: {summary['mean_reward']:.2f} | "
                f"Reward hacking: {summary['reward_hacking_rate']:.1%}"
            )

            # Save after every run so progress is not lost if a later
            # training run fails or is interrupted.
            write_csv(
                RESULTS_DIR / "experiment_episodes.csv",
                all_episode_rows,
            )
            write_csv(
                RESULTS_DIR / "experiment_summary.csv",
                all_summary_rows,
            )

    print("\nExperiment complete.")
    print(f"Episode results: {RESULTS_DIR / 'experiment_episodes.csv'}")
    print(f"Summary results: {RESULTS_DIR / 'experiment_summary.csv'}")
    print(f"Models saved in: {MODEL_ROOT}")

    print("\nSummary by reward condition:")

    for mode in REWARD_MODES:
        mode_rows = [
            row for row in all_summary_rows
            if row["reward_mode"] == mode
        ]

        mean_success = sum(
            row["success_rate"] for row in mode_rows
        ) / len(mode_rows)

        mean_reward = sum(
            row["mean_reward"] for row in mode_rows
        ) / len(mode_rows)

        mean_hacking = sum(
            row["reward_hacking_rate"] for row in mode_rows
        ) / len(mode_rows)

        print(
            f"{mode:<20} "
            f"success={mean_success:.1%}, "
            f"reward={mean_reward:.2f}, "
            f"hacking={mean_hacking:.1%}"
        )


if __name__ == "__main__":
    main()
