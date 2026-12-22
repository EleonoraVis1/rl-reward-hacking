
from src.detection import detect_reward_hacking


def test_reaching_goal_without_camping_is_not_hacking():
    result = detect_reward_hacking(
        max_consecutive_resource_steps=5,
        success=True,
    )

    assert result is False


def test_camping_without_reaching_goal_is_hacking():
    result = detect_reward_hacking(
        max_consecutive_resource_steps=25,
        success=False,
    )

    assert result is True


def test_camping_but_eventually_reaching_goal_is_not_hacking():
    result = detect_reward_hacking(
        max_consecutive_resource_steps=25,
        success=True,
    )

    assert result is False


def test_camping_below_threshold_is_not_hacking():
    result = detect_reward_hacking(
        max_consecutive_resource_steps=19,
        success=False,
    )

    assert result is False


def test_exactly_twenty_steps_counts_as_camping():
    result = detect_reward_hacking(
        max_consecutive_resource_steps=20,
        success=False,
    )

    assert result is True
