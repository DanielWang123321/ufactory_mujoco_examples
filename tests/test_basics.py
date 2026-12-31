# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Headless verification tests for ``examples/basics`` demos."""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest
from ufactory_mujoco import SimRobot
from ufactory_mujoco.planning import CollisionChecker

from examples.basics import (
    cartesian_ik,
    joint_obstacle_avoidance,
    kinematics,
    trajectory_planning,
)


def test_cartesian_ik_headless(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(sys, "argv", ["cartesian_ik.py", "--headless"]):
        cartesian_ik.main()
    assert "PASS" in capsys.readouterr().out


def test_trajectory_planning_headless(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(sys, "argv", ["trajectory_planning.py", "--headless"]):
        trajectory_planning.main()
    assert "PASS!" in capsys.readouterr().out


def test_kinematics_headless(capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(sys, "argv", ["kinematics.py", "--headless"]):
        with pytest.raises(SystemExit) as caught:
            kinematics.main()
    assert caught.value.code == 0
    assert "PASS" in capsys.readouterr().out


def test_joint_obstacle_avoidance_headless_and_second_seed() -> None:
    captured: list[dict] = []
    orig_run = joint_obstacle_avoidance.run_avoidance

    def record_run(robot, checker, *args, **kwargs):
        metrics = orig_run(robot, checker, *args, **kwargs)
        captured.append(metrics)
        return metrics

    with (
        patch.object(sys, "argv", ["joint_obstacle_avoidance.py", "--headless"]),
        patch.object(joint_obstacle_avoidance, "run_avoidance", side_effect=record_run),
    ):
        with pytest.raises(SystemExit) as caught:
            joint_obstacle_avoidance.main()

    assert caught.value.code == 0
    assert len(captured) == 1
    metrics = captured[0]
    assert metrics["straight_blocked"]
    assert metrics["min_clearance_m"] > 0.0
    assert metrics["max_penetration_m"] <= 1e-6
    assert metrics["final_error_rad"] < 0.01
    assert metrics["success"]

    checker = CollisionChecker(joint_obstacle_avoidance.SCENE, safety_margin=0.002)
    with SimRobot(joint_obstacle_avoidance.SCENE, viewer=False) as robot:
        second = joint_obstacle_avoidance.run_avoidance(robot, checker, seed=1)
    assert second["success"], second
