"""Tests for cross-platform install planning (no network)."""

from __future__ import annotations

import pytest

from distributed_trainer.bootstrap import resolve_install_plan, select_cuda_tag


def test_select_cuda_tag_prefers_newest_supported() -> None:
    assert select_cuda_tag((12, 8), None) == "cu128"
    assert select_cuda_tag((13, 2), None) == "cu128"
    assert select_cuda_tag((12, 4), None) == "cu124"
    assert select_cuda_tag((11, 8), None) == "cu118"


def test_linux_nvidia_selects_cuda() -> None:
    plan = resolve_install_plan(
        force_cpu=False,
        force_cuda=None,
        driver_cuda=(13, 2),
        macos=False,
        apple_silicon=False,
    )
    assert plan.backend == "cuda"
    assert plan.cuda_tag == "cu128"


def test_windows_forced_cuda() -> None:
    plan = resolve_install_plan(
        force_cpu=False,
        force_cuda=(12, 4),
        driver_cuda=None,
        macos=False,
        apple_silicon=False,
    )
    assert plan.backend == "cuda"
    assert plan.cuda_tag == "cu124"


def test_apple_silicon_selects_mps() -> None:
    plan = resolve_install_plan(
        force_cpu=False,
        force_cuda=None,
        driver_cuda=None,
        macos=True,
        apple_silicon=True,
    )
    assert plan.backend == "mps"
    assert plan.cuda_tag is None


def test_macos_intel_selects_cpu() -> None:
    plan = resolve_install_plan(
        force_cpu=False,
        force_cuda=None,
        driver_cuda=None,
        macos=True,
        apple_silicon=False,
    )
    assert plan.backend == "cpu"


def test_macos_rejects_forced_cuda() -> None:
    with pytest.raises(ValueError, match="not supported on macOS"):
        resolve_install_plan(
            force_cpu=False,
            force_cuda=(12, 8),
            driver_cuda=None,
            macos=True,
            apple_silicon=True,
        )


def test_force_cpu_overrides_gpu() -> None:
    plan = resolve_install_plan(
        force_cpu=True,
        force_cuda=None,
        driver_cuda=(12, 8),
        macos=False,
        apple_silicon=False,
    )
    assert plan.backend == "cpu"
    assert plan.cuda_tag is None


def test_no_gpu_linux_is_cpu() -> None:
    plan = resolve_install_plan(
        force_cpu=False,
        force_cuda=None,
        driver_cuda=None,
        macos=False,
        apple_silicon=False,
    )
    assert plan.backend == "cpu"
    assert plan.cuda_tag is None
