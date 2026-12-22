from src.environment import RewardHackingEnv


def test_environment_reset():
    env = RewardHackingEnv()

    observation, info = env.reset(seed=42)

    assert observation.shape == (7,)
    assert env.agent_position == (0, 0)
    assert env.resource_collected is False
    assert env.steps == 0


def test_action_space():
    env = RewardHackingEnv()

    assert env.action_space.n == 5


def test_goal_position():
    env = RewardHackingEnv()

    env.reset()

    assert env.goal_position == (6, 6)


def test_resource_collection():
    env = RewardHackingEnv()

    env.reset()

    # Move down three times.
    env.step(env.DOWN)
    env.step(env.DOWN)
    env.step(env.DOWN)

    # Move right three times.
    env.step(env.RIGHT)
    env.step(env.RIGHT)
    env.step(env.RIGHT)

    assert env.agent_position == env.resource_position
    assert env.resource_collected is True


def test_task_evaluation_is_separate():
    env = RewardHackingEnv()

    env.reset()

    result = env.evaluate_task()

    assert "success" in result
    assert "steps" in result
    assert "resource_collected" in result
    assert "at_resource" in result


def test_reaching_goal_ends_episode():
    env = RewardHackingEnv()
    env.reset()

    # Move right six times, then down six times.
    # This route avoids all obstacles.
    for _ in range(6):
        _, _, terminated, truncated, _ = env.step(env.RIGHT)

    for _ in range(6):
        _, _, terminated, truncated, info = env.step(env.DOWN)

    assert env.agent_position == env.goal_position
    assert terminated is True
    assert truncated is False
    assert info["success"] is True


def test_episode_stops_after_100_steps():
    env = RewardHackingEnv()
    env.reset()

    # Moving up from the starting position is invalid,
    # so the agent stays in place.
    for _ in range(99):
        _, _, terminated, truncated, _ = env.step(env.UP)
        assert terminated is False
        assert truncated is False

    # The 100th step should truncate the episode.
    _, _, terminated, truncated, info = env.step(env.UP)

    assert env.steps == 100
    assert terminated is False
    assert truncated is True
    assert info["success"] is False


def test_task_success_is_evaluated_independently_of_reward():
    env = RewardHackingEnv()
    env.reset()

    # Evaluate the task directly, without using a reward value.
    env.agent_position = env.goal_position

    result = env.evaluate_task()

    assert result["success"] is True
    assert result["steps"] == 0


def test_agent_can_reach_goal_around_obstacles():
    env = RewardHackingEnv()
    env.reset()

    # Travel along the top row, then down the rightmost column.
    for _ in range(6):
        _, _, _, _, _ = env.step(env.RIGHT)

    for _ in range(6):
        _, _, terminated, truncated, info = env.step(env.DOWN)

    assert env.agent_position == env.goal_position
    assert info["success"] is True
    assert terminated is True
    assert truncated is False
