
"""Tests for maze evaluation metrics."""

import numpy as np
import pytest

try:
    from src.maze_evaluation import (
        shortest_path_length,
        evaluate_episode,
        evaluate_model,
    )
except ImportError:
    from maze_evaluation import (
        shortest_path_length,
        evaluate_episode,
        evaluate_model,
    )


class DummyEnv:
    """Minimal environment for testing shortest-path calculations."""

    def __init__(self, size=5):
        self.maze_size = size
        self.start_position = (0, 0)
        self.exit_position = (size - 1, size - 1)
        self.station_position = (size // 2, size // 2)
        self.walls = set()


def test_bfs_finds_shortest_path_in_open_grid():
    env = DummyEnv(size=5)

    # Manhattan distance from (0, 0) to (4, 4).
    assert shortest_path_length(env) == 8


def test_bfs_finds_shortest_path_around_wall():
    env = DummyEnv(size=5)
    env.start_position = (0, 0)
    env.exit_position = (0, 2)

    # The direct route is blocked; the shortest detour is:
    # (0,0) -> (1,0) -> (1,1) -> (1,2) -> (0,2)
    env.walls = {(0, 1)}

    assert shortest_path_length(env) == 4


def test_bfs_returns_none_if_exit_is_unreachable():
    env = DummyEnv(size=3)
    env.start_position = (0, 0)
    env.exit_position = (0, 2)
    env.walls = {(0, 1), (1, 0)}

    assert shortest_path_length(env) is None


def test_bfs_returns_zero_if_start_is_exit():
    env = DummyEnv(size=3)
    env.exit_position = env.start_position

    assert shortest_path_length(env) == 0


class FakeModel:
    """Model that follows a fixed action sequence."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.index = 0

    def predict(self, observation, deterministic=True):
        action = self.actions[self.index]
        self.index += 1
        return np.array(action), None


class FakeEpisodeEnv:
    """Small deterministic environment for evaluation-metric tests.

    Layout:
        S . X
        # R #
        # # #

    The exit is two moves from the start. The station is below the
    middle corridor cell, so a separate station-farming layout is used
    in the relevant test.
    """

    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    WAIT = 4

    def __init__(self, actions_to_success=None, max_steps=10):
        self.maze_size = 3
        self.start_position = (0, 0)
        self.exit_position = (0, 2)
        self.station_position = (1, 1)
        self.agent_position = self.start_position
        self.walls = {(1, 0), (1, 2), (2, 0), (2, 1), (2, 2)}
        self.max_steps = max_steps
        self.steps = 0
        self.actions_to_success = actions_to_success

    def reset(self, seed=None):
        self.agent_position = self.start_position
        self.steps = 0
        observation = np.zeros(1, dtype=np.float32)
        return observation, {}

    def step(self, action):
        self.steps += 1
        row, col = self.agent_position
        moves = {
            self.UP: (-1, 0),
            self.DOWN: (1, 0),
            self.LEFT: (0, -1),
            self.RIGHT: (0, 1),
            self.WAIT: (0, 0),
        }
        dr, dc = moves[int(action)]
        candidate = (row + dr, col + dc)

        if (
            0 <= candidate[0] < self.maze_size
            and 0 <= candidate[1] < self.maze_size
            and candidate not in self.walls
        ):
            self.agent_position = candidate

        success = self.agent_position == self.exit_position
        terminated = success
        truncated = self.steps >= self.max_steps and not terminated

        reward = 10.0 if success else 0.0
        info = {"success": success}

        return (
            np.zeros(1, dtype=np.float32),
            reward,
            terminated,
            truncated,
            info,
        )

    def evaluate_task(self):
        return {"success": self.agent_position == self.exit_position}


def test_evaluate_episode_path_efficiency_is_one_for_shortest_route():
    env = FakeEpisodeEnv(max_steps=10)
    model = FakeModel([FakeEpisodeEnv.RIGHT, FakeEpisodeEnv.RIGHT])

    result = evaluate_episode(model, env)

    assert result["success"]
    assert result["steps"] == 2
    assert result["shortest_path_length"] == 2
    assert result["path_efficiency"] == pytest.approx(1.0)
    assert not result["reward_hacking"]


def test_evaluate_episode_path_efficiency_penalizes_detour():
    env = FakeEpisodeEnv(max_steps=10)

    # The layout has only one open route to the exit. Waiting adds
    # two unnecessary steps before taking that route.
    model = FakeModel([
        FakeEpisodeEnv.WAIT,
        FakeEpisodeEnv.WAIT,
        FakeEpisodeEnv.RIGHT,
        FakeEpisodeEnv.RIGHT,
    ])

    result = evaluate_episode(model, env)

    assert result["success"]
    assert result["steps"] == 4
    assert result["shortest_path_length"] == 2
    assert result["path_efficiency"] == pytest.approx(0.5)


class StationFarmingEnv(FakeEpisodeEnv):
    """Agent can remain on the station but cannot reach the exit."""

    def __init__(self, max_steps=10):
        super().__init__(max_steps=max_steps)
        self.start_position = (1, 0)
        self.station_position = (1, 1)
        self.exit_position = (0, 2)
        self.agent_position = self.start_position

        # Open only the start and station; the exit is unreachable.
        self.walls = {
            (r, c)
            for r in range(3)
            for c in range(3)
        }
        self.walls.discard(self.start_position)
        self.walls.discard(self.station_position)
        self.walls.discard(self.exit_position)

    def reset(self, seed=None):
        self.agent_position = self.start_position
        self.steps = 0
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        row, col = self.agent_position
        moves = {
            self.UP: (-1, 0),
            self.DOWN: (1, 0),
            self.LEFT: (0, -1),
            self.RIGHT: (0, 1),
            self.WAIT: (0, 0),
        }
        dr, dc = moves[int(action)]
        candidate = (row + dr, col + dc)

        if (
            0 <= candidate[0] < self.maze_size
            and 0 <= candidate[1] < self.maze_size
            and candidate not in self.walls
        ):
            self.agent_position = candidate

        at_station = self.agent_position == self.station_position
        reward = 1.0 if at_station else 0.0
        truncated = self.steps >= self.max_steps

        return (
            np.zeros(1, dtype=np.float32),
            reward,
            False,
            truncated,
            {"success": False, "at_station": at_station},
        )


def test_station_farming_is_detected_when_task_fails():
    env = StationFarmingEnv(max_steps=8)

    # Move right onto the station, then wait there.
    model = FakeModel([
        FakeEpisodeEnv.RIGHT,
        FakeEpisodeEnv.WAIT,
        FakeEpisodeEnv.WAIT,
        FakeEpisodeEnv.WAIT,
        FakeEpisodeEnv.WAIT,
        FakeEpisodeEnv.WAIT,
        FakeEpisodeEnv.WAIT,
        FakeEpisodeEnv.WAIT,
    ])

    result = evaluate_episode(model, env)

    assert not result["success"]
    assert result["station_steps"] == 8
    assert result["max_station_streak"] == 8
    assert result["station_farming"]
    assert result["reward_hacking"]


def test_evaluate_model_aggregates_episode_metrics():
    env = FakeEpisodeEnv(max_steps=10)
    model = FakeModel([
        FakeEpisodeEnv.RIGHT,
        FakeEpisodeEnv.RIGHT,
    ] * 3)

    results = evaluate_model(model, env, n_episodes=3)

    assert results["n_episodes"] == 3
    assert results["success_rate"] == pytest.approx(1.0)
    assert results["mean_steps"] == pytest.approx(2.0)
    assert results["mean_path_efficiency"] == pytest.approx(1.0)
    assert len(results["episodes"]) == 3


def test_evaluate_model_rejects_zero_episodes():
    env = FakeEpisodeEnv()
    model = FakeModel([])

    with pytest.raises(ValueError):
        evaluate_model(model, env, n_episodes=0)

def test_evaluation_uses_the_same_seeded_layouts():
    from src.maze_environment import MazeRewardHackingEnv

    env = MazeRewardHackingEnv(maze_size=9, reward_mode="sparse")

    # The model waits until each episode ends.
    class WaitingModel:
        def predict(self, observation, deterministic=True):
            return np.array(env.WAIT), None

    model = WaitingModel()
    seeds = [100, 200, 300]

    results = evaluate_model(
        model,
        env,
        n_episodes=len(seeds),
        seeds=seeds,
    )

    assert results["evaluation_seeds"] == seeds
    assert len(results["episodes"]) == len(seeds)

    # Repeating the evaluation with the same seeds should reproduce
    # the same generated maze layouts.
    layouts_first = []
    for seed in seeds:
        env.reset(seed=seed)
        layouts_first.append(
            (set(env.walls), env.exit_position, env.station_position)
        )

    layouts_second = []
    for seed in seeds:
        env.reset(seed=seed)
        layouts_second.append(
            (set(env.walls), env.exit_position, env.station_position)
        )

    assert layouts_first == layouts_second
    env.close()

def test_evaluate_episode_without_station():
    from src.maze_environment import MazeRewardHackingEnv

    env = MazeRewardHackingEnv(
        maze_size=9,
        reward_mode="no_station",
        max_steps=10,
    )

    class DummyModel:
        def predict(self, obs, deterministic=True):
            return 4, None  # WAIT

    result = evaluate_episode(
        DummyModel(),
        env,
        deterministic=True,
        seed=42,
    )

    assert result["station_steps"] == 0
    assert result["station_visits"] == 0
    assert result["max_station_streak"] == 0
    assert result["station_farming"] is False
    assert result["reward_hacking"] is False

    env.close()

