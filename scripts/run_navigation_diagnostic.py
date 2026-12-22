
import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.monitor import Monitor

from src.maze_environment import MazeRewardHackingEnv


class NavigationDiagnosticEnv(gym.Wrapper):
    """Fixed-maze navigation task with dense shortest-path rewards."""

    def __init__(
        self,
        maze_seed=1001,
        maze_size=9,
        max_steps=100,
    ):
        base_env = MazeRewardHackingEnv(
            maze_size=maze_size,
            max_steps=max_steps,
            reward_mode="sparse",
        )

        super().__init__(base_env)

        self.maze_seed = maze_seed

        # Remove WAIT. Actions are UP, DOWN, LEFT, RIGHT.
        self.action_space = gym.spaces.Discrete(4)

    def reset(self, *, seed=None, options=None):
        # Reuse exactly the same maze on every episode.
        observation, info = self.env.reset(seed=self.maze_seed)

        info["diagnostic_maze_seed"] = self.maze_seed
        return observation, info

    def step(self, action):
        base = self.env.unwrapped

        previous_position = base.agent_position
        previous_distance = base._potential_distances[
            previous_position
        ]

        # The first four actions are UP, DOWN, LEFT, RIGHT.
        observation, _, terminated, truncated, info = (
            self.env.step(int(action))
        )

        new_position = base.agent_position
        new_distance = base._potential_distances[new_position]

        if terminated:
            reward = 10.0
        elif info["invalid_move"]:
            reward = -0.2
        else:
            reward = float(previous_distance - new_distance)

        info["diagnostic_reward"] = reward
        info["distance_to_exit"] = new_distance
        info["position"] = new_position

        return (
            observation,
            reward,
            terminated,
            truncated,
            info,
        )


def evaluate(model, maze_seed, episodes=5):
    env = NavigationDiagnosticEnv(maze_seed=maze_seed)

    successes = 0
    episode_lengths = []

    for episode in range(episodes):
        obs, info = env.reset()
        done = False
        steps = 0

        if episode == 0:
            print("\nEvaluation trace:")
            env.unwrapped.render()

        while not done:
            action, _ = model.predict(
                obs,
                deterministic=True,
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            steps += 1
            done = terminated or truncated

            if episode == 0:
                print(
                    f"Step {steps:3d} | "
                    f"Action {int(action)} | "
                    f"Position {info['position']} | "
                    f"Distance {info['distance_to_exit']} | "
                    f"Reward {reward:+.2f}"
                )

        success = bool(info["success"])
        successes += int(success)
        episode_lengths.append(steps)

        print(
            f"Episode {episode + 1}: "
            f"success={success}, steps={steps}"
        )

    print(
        f"\nSuccess rate: {successes}/{episodes} "
        f"({successes / episodes:.1%})"
    )
    print(
        f"Mean episode length: "
        f"{np.mean(episode_lengths):.1f}"
    )

    env.close()


def train_algorithm(
    algorithm,
    timesteps,
    maze_seed,
    output_dir,
):
    print("\n" + "=" * 65)
    print(f"Training {algorithm}")
    print("=" * 65)

    env = Monitor(
        NavigationDiagnosticEnv(maze_seed=maze_seed)
    )

    if algorithm == "PPO":
        model = PPO(
            "MlpPolicy",
            env,
            seed=42,
            verbose=1,
            learning_rate=3e-4,
            n_steps=256,
            batch_size=64,
            gamma=0.99,
        )
    else:
        model = DQN(
            "MlpPolicy",
            env,
            seed=42,
            verbose=1,
            learning_rate=1e-4,
            buffer_size=20_000,
            learning_starts=500,
            batch_size=64,
            train_freq=4,
            gradient_steps=1,
            exploration_fraction=0.3,
            exploration_final_eps=0.05,
            gamma=0.99,
        )

    model.learn(
        total_timesteps=timesteps,
        progress_bar=False,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{algorithm}_navigation"
    model.save(str(model_path))

    env.close()

    print(f"\nSaved model: {model_path}.zip")
    evaluate(model, maze_seed)

    return model


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--timesteps", type=int, default=50000)
    parser.add_argument("--maze-seed", type=int, default=1001)
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=["PPO", "DQN"],
        default=["PPO", "DQN"],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/navigation_diagnostic"),
    )

    args = parser.parse_args()

    for algorithm in args.algorithms:
        train_algorithm(
            algorithm,
            args.timesteps,
            args.maze_seed,
            args.output_dir,
        )


if __name__ == "__main__":
    main()
