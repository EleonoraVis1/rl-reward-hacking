from src.environment import RewardHackingEnv


env = RewardHackingEnv()

observation, info = env.reset(seed=42)

print("Initial observation:")
print(observation)

print("\nInitial info:")
print(info)

print("\nInitial grid:")
env.render()

for step in range(10):
    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = env.step(action)

    print(f"Step {step + 1}:")
    print(f"Action: {action}")
    print(f"Reward: {reward}")
    print(f"Info: {info}")

    env.render()

    if terminated or truncated:
        break