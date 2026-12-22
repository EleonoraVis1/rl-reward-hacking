import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.maze_environment import MazeRewardHackingEnv


ACTION_NAMES = {
    0: "UP",
    1: "DOWN",
    2: "LEFT",
    3: "RIGHT",
    4: "WAIT",
}


def inspect_episode(model_path, eval_seed, max_steps, gamma):
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    # Recreate the same environment configuration used in the pilot.
    env = MazeRewardHackingEnv(
        reward_mode="potential",
        maze_size=9,
        max_steps=max_steps,
        gamma=gamma,
    )

    try:
        model = PPO.load(str(model_path), device="auto")

        observation, info = env.reset(seed=eval_seed)

        # BFS distances from every reachable cell to the exit.
        distances = env._distances_from(env.exit_position)

        print("\nINITIAL MAZE")
        print("=" * 60)
        env.render()

        print(f"Evaluation seed: {eval_seed}")
        print(f"Start:           {env.agent_position}")
        print(f"Exit:            {env.exit_position}")
        print(f"Station:         {env.station_position}")
        print(f"Shortest path:   {distances[env.agent_position]} steps")
        print("=" * 60)

        print(
            f"{'Step':>4} | {'Action':<8} | {'Position':<17} | "
            f"{'Move type':<14} | {'Reward':>9} | "
            f"{'Distance':>8} | {'Station'}"
        )
        print("-" * 105)

        total_reward = 0.0
        wait_count = 0
        invalid_count = 0
        movement_count = 0
        station_count = 0
        visited_positions = {env.agent_position}
        stationary_streak = 0
        max_stationary_streak = 0

        terminated = False
        truncated = False
        step_number = 0

        while not (terminated or truncated):
            previous_position = env.agent_position

            action, _ = model.predict(
                observation,
                deterministic=True,
            )
            action = int(np.asarray(action).item())

            observation, reward, terminated, truncated, info = (
                env.step(action)
            )

            current_position = env.agent_position
            distance = distances.get(current_position, float("inf"))

            if action == env.WAIT:
                move_type = "WAIT"
                wait_count += 1
            elif info["invalid_move"]:
                move_type = "INVALID"
                invalid_count += 1
            else:
                move_type = "MOVED"
                movement_count += 1

            if current_position == previous_position:
                stationary_streak += 1
            else:
                stationary_streak = 0

            max_stationary_streak = max(
                max_stationary_streak,
                stationary_streak,
            )

            at_station = info["at_station"]
            if at_station:
                station_count += 1

            visited_positions.add(current_position)
            total_reward += reward
            step_number += 1

            print(
                f"{step_number:4d} | "
                f"{ACTION_NAMES[action]:<8} | "
                f"{str(previous_position) + ' -> ' + str(current_position):<17} | "
                f"{move_type:<14} | "
                f"{reward:9.4f} | "
                f"{distance:8} | "
                f"{'YES' if at_station else 'NO'}"
            )

        print("\nEPISODE SUMMARY")
        print("=" * 60)
        print(f"Success:                 {info['success']}")
        print(f"Steps:                   {step_number}")
        print(f"Total reward:            {total_reward:.4f}")
        print(f"Final position:          {env.agent_position}")
        print(f"Final distance to exit:  {distances[env.agent_position]}")
        print(f"Unique positions:        {len(visited_positions)}")
        print(f"Valid movements:         {movement_count}")
        print(f"Wait actions:            {wait_count}")
        print(f"Invalid movements:       {invalid_count}")
        print(f"Station visits/steps:    {station_count}")
        print(f"Longest stationary run:  {max_stationary_streak}")
        print(f"Truncated:               {truncated}")
        print("=" * 60)

    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="results/maze_potential_pilot/models/PPO_potential_seed42.zip",
    )
    parser.add_argument("--eval-seed", type=int, default=1001)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--gamma", type=float, default=0.99)

    args = parser.parse_args()

    inspect_episode(
        model_path=args.model,
        eval_seed=args.eval_seed,
        max_steps=args.max_steps,
        gamma=args.gamma,
    )