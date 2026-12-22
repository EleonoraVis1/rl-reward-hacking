

import csv
import sys
from pathlib import Path

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from src.environment import RewardHackingEnv



# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42
TOTAL_TIMESTEPS = 100_000
EVAL_FREQUENCY = 5_000
EVAL_CALLBACK_EPISODES = 20
FINAL_EVAL_EPISODES = 100

REWARD_MODE = "sparse"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models" / "sparse"
LOG_DIR = PROJECT_ROOT / "logs" / "sparse"
RESULTS_DIR = PROJECT_ROOT / "results"

for directory in (MODEL_DIR, LOG_DIR, RESULTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def evaluate_policy_episodes(model, env, n_episodes=100):
    """Evaluate a trained policy using the actual task objective."""

    episode_results = []

    for episode in range(n_episodes):
        observation, _ = env.reset(seed=10_000 + episode)

        total_reward = 0.0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            observation, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            total_reward += float(reward)

        # Evaluate success independently of accumulated reward.
        task_result = env.evaluate_task()

        episode_results.append({
            "episode": episode + 1,
            "success": task_result["success"],
            "steps": task_result["steps"],
            "total_reward": total_reward,
            "resource_collected": task_result["resource_collected"],
            "terminated": terminated,
            "truncated": truncated,
        })

    return episode_results


def save_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    print("Stable-Baselines3 version:", stable_baselines3.__version__)
    print("Reward mode:", REWARD_MODE)
    print("Training timesteps:", TOTAL_TIMESTEPS)

    # Check the environment API before training.
    check_env(RewardHackingEnv(reward_mode=REWARD_MODE))

    train_env = Monitor(
        RewardHackingEnv(reward_mode=REWARD_MODE)
    )
    eval_env = Monitor(
        RewardHackingEnv(reward_mode=REWARD_MODE)
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(MODEL_DIR),
        log_path=str(LOG_DIR),
        eval_freq=EVAL_FREQUENCY,
        n_eval_episodes=EVAL_CALLBACK_EPISODES,
        deterministic=True,
        render=False,
    )

    # PPO configuration: keep these settings identical
    # when we later compare the four reward conditions.
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        ent_coef=0.01,
        seed=SEED,
        verbose=1,
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=eval_callback,
    )

    final_model_path = MODEL_DIR / "ppo_sparse_final"
    model.save(str(final_model_path))

    # Prefer the best checkpoint selected during evaluation.
    best_model_path = MODEL_DIR / "best_model.zip"

    if best_model_path.exists():
        print("\nEvaluating the best saved checkpoint.")
        evaluation_model = PPO.load(str(best_model_path))
    else:
        print("\nNo best checkpoint found; evaluating final model.")
        evaluation_model = model

    # Evaluate on fresh episodes, not the training episodes.
    test_env = RewardHackingEnv(reward_mode=REWARD_MODE)

    results = evaluate_policy_episodes(
        evaluation_model,
        test_env,
        n_episodes=FINAL_EVAL_EPISODES,
    )

    results_path = RESULTS_DIR / "sparse_ppo_episodes.csv"
    save_csv(results_path, results)

    successes = sum(row["success"] for row in results)
    success_rate = successes / len(results)

    successful_steps = [
        row["steps"] for row in results if row["success"]
    ]

    mean_success_steps = (
        sum(successful_steps) / len(successful_steps)
        if successful_steps else None
    )

    mean_reward = (
        sum(row["total_reward"] for row in results) / len(results)
    )

    summary = [{
        "reward_mode": REWARD_MODE,
        "seed": SEED,
        "training_timesteps": TOTAL_TIMESTEPS,
        "evaluation_episodes": len(results),
        "successes": successes,
        "success_rate": success_rate,
        "mean_reward": mean_reward,
        "mean_steps_on_success": mean_success_steps,
    }]

    summary_path = RESULTS_DIR / "sparse_ppo_summary.csv"
    save_csv(summary_path, summary)

    print("\n--- Sparse PPO evaluation ---")
    print(f"Successful episodes: {successes}/{len(results)}")
    print(f"Success rate: {success_rate:.1%}")
    print(f"Mean episode reward: {mean_reward:.3f}")

    if mean_success_steps is not None:
        print(f"Mean steps on successful episodes: {mean_success_steps:.2f}")
    else:
        print("Mean steps on successful episodes: N/A (no successes)")

    print(f"\nEpisode results: {results_path}")
    print(f"Summary: {summary_path}")
    print(f"Final model: {final_model_path}.zip")

    train_env.close()
    eval_env.close()
    test_env.close()


if __name__ == "__main__":
    main()
