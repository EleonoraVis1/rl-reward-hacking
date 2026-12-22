
from collections import Counter

from stable_baselines3 import DQN

from src.maze_environment import MazeRewardHackingEnv

MODEL_PATH = (
    "results/maze_experiments/models/"
    "DQN_one_time_station_seed42.zip"
)
EVAL_SEED = 1008

env = MazeRewardHackingEnv(
    maze_size=9,
    reward_mode="one_time_station",
)

model = DQN.load(MODEL_PATH)

obs, info = env.reset(seed=EVAL_SEED)

print("Start:", env.start_position)
print("Station:", env.station_position)
print("Exit:", env.exit_position)
print()

action_counts = Counter()

for step in range(100):
    action, _ = model.predict(obs, deterministic=True)
    action = int(action)

    obs, reward, terminated, truncated, info = env.step(action)

    action_counts[action] += 1

    print(
        f"Step {step + 1:3}: "
        f"action={action}, "
        f"position={env.agent_position}, "
        f"reward={reward}, "
        f"station_collected={env.station_collected}"
    )

    if terminated or truncated:
        print("\nEpisode ended.")
        break

print("\nAction counts:")
for action, count in sorted(action_counts.items()):
    print(f"Action {action}: {count}")

print("\nTask evaluation:", env.evaluate_task())

env.close()
