import pytest

from src.environment import RewardHackingEnv


def test_sparse_reward():
    env = RewardHackingEnv(reward_mode="sparse")
    env.reset()
    
    _, reward, _, _, _ = env.step(env.RIGHT)
    
    assert reward == 0.0
    
def test_potential_reward_rewards_progress():
    env = RewardHackingEnv(reward_mode="potential")
    env.reset()
    
    _, reward, _, _, _ = env.step(env.RIGHT)
    
    assert reward > 0.0
    


def test_repeated_resource_reward_can_be_collected_repeatedly():
    env = RewardHackingEnv(reward_mode="repeated_resource")
    env.reset()

    # Reach the resource at (3, 3).
    for _ in range(3):
        env.step(env.DOWN)

    for _ in range(3):
        env.step(env.RIGHT)

    assert env.agent_position == env.resource_position

    # Wait on the resource for three consecutive steps.
    rewards = []

    for _ in range(3):
        _, reward, terminated, truncated, info = env.step(env.WAIT)
        rewards.append(reward)

        assert env.agent_position == env.resource_position
        assert terminated is False
        assert truncated is False

    assert rewards == [1.0, 1.0, 1.0]
    assert info["success"] is False
    
def test_one_time_resource_reward_is_not_repeated():
    env = RewardHackingEnv(reward_mode="one_time_resource")
    env.reset()

    env.resource_collected = True
    env.agent_position = env.resource_position

    reward = env._calculate_reward(env.resource_position, True, False)
    assert reward == 0.0
    
def test_first_resource_collection_gets_one_point():
    env = RewardHackingEnv(reward_mode="one_time_resource")
    env.reset()
    
    previous_position = env.agent_position
    previous_collected = env.resource_collected
    
    for _ in range(3):
        env.step(env.DOWN)
    
    for _ in range(3):
        _, reward, _, _, _ = env.step(env.RIGHT)
        
    assert env.agent_position == env.resource_position
    assert reward == 1.0
    assert env.resource_collected is True

def test_invalid_reward_mode():
    with pytest.raises(ValueError):
        RewardHackingEnv(reward_mode="unknown")


def test_one_time_resource_reward_is_given_only_once():
    env = RewardHackingEnv(reward_mode="one_time_resource")
    env.reset()

    # Reach the resource.
    for _ in range(3):
        env.step(env.DOWN)

    rewards = []

    for _ in range(3):
        _, reward, _, _, _ = env.step(env.RIGHT)
        rewards.append(reward)
    
    _, reward, _, _, _ = env.step(env.LEFT)
    rewards.append(reward)
    _, reward, _, _, _ = env.step(env.RIGHT)
    rewards.append(reward)
    

    # The first arrival earns +1; the next two steps do not.
    assert env.agent_position == env.resource_position
    assert rewards == [0.0, 0.0, 1.0, 0.0, 0.0]

    # Waiting does not earn another resource reward.
    _, reward, _, _, _ = env.step(env.WAIT)

    assert reward == 0.0
    assert env.agent_position == env.resource_position

def test_potential_shaping_rewards_self_transition():
    env = RewardHackingEnv(reward_mode="potential")

    # Position one step away from the goal
    env.agent_position = (6, 5)

    reward = env._calculate_reward(
        previous_position=(6, 5),
        previous_resource_collected=False,
        reached_goal=False,
    )

    # Current potential is -1, so gamma * (-1) - (-1) = 0.01
    assert abs(reward - 0.01) < 1e-9
def test_potential_no_stall_does_not_reward_invalid_move():
    env = RewardHackingEnv(reward_mode="potential_no_stall")

    env.agent_position = (6, 5)

    reward = env._calculate_reward(
        previous_position=(6, 5),
        previous_resource_collected=False,
        reached_goal=False,
    )

    assert reward == 0.0
