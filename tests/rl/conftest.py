# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, UFACTORY Inc.
"""Mark tests under ``tests/rl`` with ``@pytest.mark.rl``."""

from __future__ import annotations

from pathlib import Path

import pytest

_RL_TESTS_DIR = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if Path(item.path).resolve().is_relative_to(_RL_TESTS_DIR):
            item.add_marker(pytest.mark.rl)
