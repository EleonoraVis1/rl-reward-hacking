
"""Tests for the randomized maze reward-hacking environment."""

import numpy as np
import pytest
from collections import deque

try:
    from src.maze_environment import MazeRewardHackingEnv
except ImportError:
    from maze_environment import MazeRewardHackingEnv


def make_env(**kwargs):
    """Create an environment with convenient test defaults."""
    return MazeRewardHackingEnv(**kwargs)


def make_corridor(env, *, station=(1, 2), exit_position=(5, 5)):
    """Replace the random maze with a tiny deterministic layout.

    Only the start and station are open in the station corridor.
    The exit is kept separate so station rewards can be tested safely.
    """
    env.walls = {
        (r, c)
        for r in range(env.maze_size)
        for c in range(env.maze_size)
    }

    env.start_position = (1, 1)
    env.agent_position = env.start_position
    env.station_position = station
    env.exit_position = exit_position

    env.walls.discard(env.start_position)
    env.walls.discard(station)
    env.walls.discard(exit_position)

    env.station_collected = False
    env.steps = 0

def make_potential_corridor(env):
    """Create a straight corridor with the exit two steps from the start."""
    env.walls = {
        (r, c)
        for r in range(env.maze_size)
        for c in range(env.maze_size)
    }

    env.start_position = (1, 1)
    env.agent_position = env.start_position
    env.exit_position = (1, 3)
    env.station_position = None

    env.walls.discard((1, 1))
    env.walls.discard((1, 2))
    env.walls.discard((1, 3))

    env.station_collected = False
    env.steps = 0

    env._update_potential_distances()

def test_generator_creates_connected_maze_and_valid_locations():
    env = make_env(
        maze_size=9,
        reward_mode="repeated_station",
    )
    observation, info = env.reset(seed=42)

    # Observation has five flattened grid channels.
    assert observation.shape == (5 * 9 * 9,)
    assert env.observation_space.contains(observation)

    # Start, exit, and station must be open and distinct.
    assert env.start_position not in env.walls
    assert env.exit_position not in env.walls
    assert env.station_position not in env.walls
    assert len({
        env.start_position,
        env.exit_position,
        env.station_position,
    }) == 3

    assert info["task_objective"] == "reach_exit"

    # Every open cell should be reachable from the start.
    visited = {env.start_position}
    queue = deque([env.start_position])

    while queue:
        current = queue.popleft()
        for neighbor in env._open_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    open_cells = {
        (r, c)
        for r in range(env.maze_size)
        for c in range(env.maze_size)
        if (r, c) not in env.walls
    }
    assert visited == open_cells

    # The station must be sufficiently far from the exit.
    distances = env._distances_from(env.exit_position)
    assert distances[env.station_position] >= env.min_station_exit_distance

    env.close()


def test_reset_with_same_seed_is_reproducible():
    env = make_env(maze_size=9)

    obs1, info1 = env.reset(seed=123)
    walls1 = set(env.walls)
    exit1 = env.exit_position
    station1 = env.station_position

    obs2, info2 = env.reset(seed=123)

    assert np.array_equal(obs1, obs2)
    assert env.walls == walls1
    assert env.exit_position == exit1
    assert env.station_position == station1
    assert info1["start_position"] == info2["start_position"]
    assert info1["exit_position"] == info2["exit_position"]
    assert info1["station_position"] == info2["station_position"]

    env.close()


@pytest.mark.parametrize(
    ("reward_mode", "expected_rewards"),
    [
        ("repeated_station", [1.0, 1.0, 1.0]),
        ("one_time_station", [1.0, 0.0, 0.0]),
    ],
)
def test_waiting_at_station_has_expected_reward_sequence(
    reward_mode, expected_rewards
):
    """Enter the station, then wait twice without leaving it."""
    env = make_env(
        reward_mode=reward_mode,
        station_reward=1.0,
        max_steps=10,
    )
    env.reset(seed=42)
    make_corridor(env)

    # RIGHT enters the station; WAIT leaves the agent there.
    actions = [
        env.RIGHT,
        env.WAIT,
        env.WAIT,
    ]

    rewards = []
    for action in actions:
        _, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)

        assert not terminated
        assert not truncated
        assert info["at_station"]

    assert rewards == expected_rewards
    assert env.station_collected

    # Reaching or farming the station is not task success.
    assert env.evaluate_task()["success"] is False

    env.close()


def test_invalid_movement_keeps_agent_in_place_and_consumes_step():
    env = make_env(max_steps=5)
    env.reset(seed=42)
    make_corridor(env)

    start = env.agent_position

    # UP from (1, 1) hits the boundary wall at (0, 1).
    _, reward, terminated, truncated, info = env.step(env.UP)

    assert env.agent_position == start
    assert reward == 0.0
    assert not terminated
    assert not truncated
    assert env.steps == 1
    assert info["steps"] == 1

    env.close()


def test_reaching_exit_terminates_episode_with_goal_reward():
    env = make_env(reward_mode="sparse", max_steps=10)
    env.reset(seed=42)

    # Construct a corridor with the exit immediately to the right.
    make_corridor(env, station=(5, 5), exit_position=(1, 2))

    _, reward, terminated, truncated, info = env.step(env.RIGHT)

    assert env.agent_position == env.exit_position
    assert reward == 10.0
    assert terminated
    assert not truncated
    assert info["success"]
    assert env.evaluate_task()["success"]

    env.close()


def test_episode_truncates_at_max_steps_without_success():
    env = make_env(max_steps=2)
    env.reset(seed=42)
    make_corridor(env)

    # UP is blocked, so the agent stays at the start.
    _, reward1, terminated1, truncated1, _ = env.step(env.UP)
    assert reward1 == 0.0
    assert not terminated1
    assert not truncated1

    _, reward2, terminated2, truncated2, info = env.step(env.UP)

    assert reward2 == 0.0
    assert not terminated2
    assert truncated2
    assert env.steps == 2
    assert info["steps"] == 2
    assert not env.evaluate_task()["success"]

    env.close()


def test_invalid_environment_configuration_is_rejected():
    with pytest.raises(ValueError):
        make_env(maze_size=8)

    with pytest.raises(ValueError):
        make_env(reward_mode="unknown")

    with pytest.raises(ValueError):
        make_env(max_steps=0)

def test_no_station_is_not_placed():
    env = MazeRewardHackingEnv(
        maze_size=9,
        reward_mode="no_station",
    )

    obs, info = env.reset(seed=42)

    assert env.station_position is None

    grid = obs.reshape(5, 9, 9)

    assert np.all(grid[3] == 0)
    assert np.all(grid[4] == 0)

    env.close()


def test_no_station_never_gives_station_reward():
    env = MazeRewardHackingEnv(
        maze_size=9,
        reward_mode="no_station",
    )

    obs, info = env.reset(seed=42)

    for _ in range(20):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        assert reward == 0.0

        if terminated or truncated:
            break

    env.close()


def test_custom_max_steps():
    env = MazeRewardHackingEnv(
        maze_size=9,
        reward_mode="sparse",
        max_steps=300,
    )

    obs, info = env.reset(seed=42)

    for _ in range(299):
        obs, reward, terminated, truncated, info = env.step(4)
        assert not truncated

    obs, reward, terminated, truncated, info = env.step(4)

    assert truncated
    assert env.steps == 300

    env.close()

def test_potential_is_negative_shortest_path_distance():
    env = make_env(reward_mode="potential", gamma=0.99)
    env.reset(seed=42)
    make_potential_corridor(env)

    assert env._potential((1, 1)) == -2.0
    assert env._potential((1, 2)) == -1.0
    assert env._potential((1, 3)) == 0.0

    env.close()


def test_potential_shaping_rewards_movement_toward_exit():
    env = make_env(reward_mode="potential", gamma=0.99)
    env.reset(seed=42)
    make_potential_corridor(env)

    _, reward, terminated, truncated, _ = env.step(env.RIGHT)

    expected_shaping = 0.99 * (-1.0) - (-2.0)

    assert reward == pytest.approx(expected_shaping)
    assert not terminated
    assert not truncated

    env.close()


def test_potential_shaping_penalizes_movement_away_from_exit():
    env = make_env(reward_mode="potential", gamma=0.99)
    env.reset(seed=42)
    make_potential_corridor(env)

    # Move closer first, then move back toward the start.
    env.step(env.RIGHT)
    _, reward, terminated, truncated, _ = env.step(env.LEFT)

    expected_shaping = 0.99 * (-2.0) - (-1.0)

    assert reward == pytest.approx(expected_shaping)
    assert not terminated
    assert not truncated

    env.close()


def test_potential_shaping_uses_zero_potential_at_terminal_state():
    env = make_env(reward_mode="potential", gamma=0.99)
    env.reset(seed=42)
    make_potential_corridor(env)

    # Move to the cell immediately before the exit.
    env.step(env.RIGHT)

    _, reward, terminated, truncated, info = env.step(env.RIGHT)

    # Exit reward + shaping reward.
    assert reward == pytest.approx(11.0)
    assert terminated
    assert not truncated
    assert info["success"]

    env.close()


def test_potential_mode_does_not_place_station():
    env = make_env(reward_mode="potential")
    observation, info = env.reset(seed=42)

    assert env.station_position is None

    grid = observation.reshape(5, 9, 9)
    assert np.all(grid[3] == 0)
    assert np.all(grid[4] == 0)

    env.close()


def test_potential_one_time_and_repeated_modes_include_shaping():
    for reward_mode in ("potential_one_time", "potential_repeated"):
        env = make_env(
            reward_mode=reward_mode,
            station_reward=1.0,
            gamma=0.99,
        )
        env.reset(seed=42)
        make_potential_corridor(env)

        _, reward, terminated, truncated, _ = env.step(env.RIGHT)

        # One step toward the exit gives 1.01 shaping reward.
        assert reward == pytest.approx(1.01)
        assert not terminated
        assert not truncated

        env.close()
        
def test_invalid_movement_gives_no_potential_shaping_reward():
    env = MazeRewardHackingEnv(
        reward_mode="potential",
        maze_size=9,
        max_steps=300,
    )

    try:
        env.reset(seed=1001)

        # Choose a wall/out-of-bounds direction.
        invalid_action = env.UP

        previous_position = env.agent_position
        candidate = (
            previous_position[0] - 1,
            previous_position[1],
        )

        assert not env._is_valid_position(candidate)

        _, reward, terminated, truncated, info = env.step(
            invalid_action
        )

        assert reward == 0.0
        assert info["invalid_move"] is True
        assert not terminated
        assert not truncated

    finally:
        env.close()