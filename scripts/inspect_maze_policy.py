# -*- coding: utf-8 -*-
"""
Created on Sun Nov  1 14:03:21 2026

@author: zarni
"""


import torch
from stable_baselines3 import PPO

from src.maze_environment import MazeRewardHackingEnv


MODEL_PATH = (
    "results/maze_potential_pilot/models/"
    "PPO_potential_seed42.zip"
)

env = MazeRewardHackingEnv(
    reward_mode="potential",
    maze_size=9,
    max_steps=300,
    gamma=0.99,
)

model = PPO.load(MODEL_PATH)

obs, info = env.reset(seed=1001)

print("Start:", env.agent_position)
print("Exit:", env.exit_position)
print("Shortest path:", env._distances_from(env.exit_position)[env.START])


def show_action_probabilities(observation, label):
    obs_tensor, _ = model.policy.obs_to_tensor(observation)

    with torch.no_grad():
        distribution = model.policy.get_distribution(obs_tensor)
        probabilities = distribution.distribution.probs.cpu().numpy()[0]

    print(f"\n{label}")
    for action, probability in enumerate(probabilities):
        print(f"  Action {action}: {probability:.4f}")


show_action_probabilities(obs, "Initial state")

# Reproduce the first action from the episode trace.
obs, reward, terminated, truncated, info = env.step(env.RIGHT)

print("\nAfter moving RIGHT:")
print("Position:", env.agent_position)
print("Reward:", reward)

show_action_probabilities(obs, "State after first move")

env.close()
