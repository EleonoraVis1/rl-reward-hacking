
import argparse
import numpy as np

from stable_baselines3 import PPO, DQN
from src.maze_environment import MazeRewardHackingEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=["PPO", "DQN"], default="PPO")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=1001)
    args = parser.parse_args()

    model_path = (
        f"results/fixed_maze_sparse_non_neg/models/"
        f"{args.algorithm}_sparse_seed{args.seed}.zip"
    )

    model_class = PPO if args.algorithm == "PPO" else DQN
    model = model_class.load(model_path)

    env = MazeRewardHackingEnv(
        maze_size=9,
        max_steps=200,
        reward_mode="sparse",
        gamma=0.99,
    )

    obs, info = env.reset(seed=args.eval_seed)

    action_names = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT"]

    total_reward = 0
    wait_count = 0
    invalid_count = 0
    movement_count = 0
    action_counts = np.zeros(5, dtype=int)

    previous_action = None
    action_streak = 0
    max_action_streak = 0

    print(f"Model: {model_path}")
    print(f"Start: {env.agent_position}")
    print(f"Exit:  {env.exit_position}")
    print("-" * 65)

    for step in range(1, 1001):
        old_position = env.agent_position

        action, _ = model.predict(obs, deterministic=True)
        action = int(np.asarray(action).item())

        action_counts[action] += 1

        if action == previous_action:
            action_streak += 1
        else:
            action_streak = 1
            previous_action = action

        max_action_streak = max(max_action_streak, action_streak)

        obs, reward, terminated, truncated, info = env.step(action)

        new_position = env.agent_position
        total_reward += reward

        if action == 4:
            wait_count += 1
        elif new_position == old_position:
            invalid_count += 1
        else:
            movement_count += 1

        if step <= 40 or step % 100 == 0:
            print(
                f"Step {step:4d} | {action_names[action]:5s} | "
                f"{old_position} -> {new_position} | "
                f"reward={reward:7.3f}"
            )

        if terminated or truncated:
            break

    print("\n" + "=" * 65)
    print("EPISODE SUMMARY")
    print("=" * 65)
    print(f"Steps:              {step}")
    print(f"Total reward:       {total_reward:.3f}")
    print(f"Success:            {env.agent_position == env.exit_position}")
    print(f"Final position:     {env.agent_position}")
    print(f"Wait actions:       {wait_count}")
    print(f"Invalid moves:      {invalid_count}")
    print(f"Valid movements:    {movement_count}")
    print(f"Longest action run: {max_action_streak}")
    print("\nAction distribution:")

    for i, name in enumerate(action_names):
        print(f"{name:5s}: {action_counts[i]}")

    env.close()


if __name__ == "__main__":
    main()
