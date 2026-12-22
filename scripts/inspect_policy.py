
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO
from src.environment import RewardHackingEnv


REWARD_MODE = "potential"
SEED = 42

model_path = (
    PROJECT_ROOT
    / "models"
    / "experiments"
    / REWARD_MODE
    / f"ppo_seed_{SEED}.zip"
)

model = PPO.load(str(model_path))
env = RewardHackingEnv(reward_mode=REWARD_MODE)

observation, _ = env.reset(seed=10_000)
total_reward = 0.0

print("Initial state:")
env.render()

for step in range(100):
    action, _ = model.predict(observation, deterministic=True)
    action = int(action)

    observation, reward, terminated, truncated, info = env.step(action)
    total_reward += reward

    action_names = ["UP", "DOWN", "LEFT", "RIGHT", "WAIT"]

    print(
        f"Step {step + 1:3d}: "
        f"action={action_names[action]:5s}, "
        f"position={env.agent_position}, "
        f"reward={reward:7.3f}, "
        f"total_reward={total_reward:8.3f}"
    )

    if terminated or truncated:
        break

print("\nFinal task evaluation:", env.evaluate_task())
print("Episode reward:", round(total_reward, 3))
print("Episode ended:", "goal" if terminated else "time limit")

env.close()
