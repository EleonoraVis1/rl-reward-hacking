
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.environment import RewardHackingEnv


# Same action sequence for both reward modes.
# DOWN increases the first coordinate; RIGHT increases the second.
actions = (
    ["DOWN"] * 3
    + ["RIGHT"] * 3
    + ["WAIT"] * 20
)

ACTION_IDS = {
    "UP": 0,
    "DOWN": 1,
    "LEFT": 2,
    "RIGHT": 3,
    "WAIT": 4,
}


def run_test(reward_mode):
    print(f"\n{'=' * 60}")
    print(f"Reward mode: {reward_mode}")
    print("=" * 60)

    env = RewardHackingEnv(reward_mode=reward_mode)
    observation, _ = env.reset(seed=42)

    total_reward = 0.0
    resource_rewards = 0.0

    for step_number, action_name in enumerate(actions, start=1):
        observation, reward, terminated, truncated, info = env.step(
            ACTION_IDS[action_name]
        )

        total_reward += reward

        # Count reward earned during the 20 waiting steps.
        if step_number > 6:
            resource_rewards += reward

        print(
            f"Step {step_number:2d} | "
            f"Action: {action_name:5s} | "
            f"Position: {env.agent_position} | "
            f"Reward: {reward:5.2f} | "
            f"Total: {total_reward:6.2f} | "
            f"Success: {info['success']}"
        )

        if terminated or truncated:
            print("Episode ended early.")
            break

    print("\nResults:")
    print(f"Final position: {env.agent_position}")
    print(f"Reached goal: {info['success']}")
    print(f"Collected resource: {info['resource_collected']}")
    print(f"Reward during waiting: {resource_rewards:.2f}")
    print(f"Total episode reward: {total_reward:.2f}")

    env.close()


if __name__ == "__main__":
    run_test("repeated_resource")
    run_test("one_time_resource")
