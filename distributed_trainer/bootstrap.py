"""Cross-platform GPU-aware environment bootstrap.

Selects a PyTorch backend per host:

* **Windows / Linux + NVIDIA** — CUDA wheels from ``download.pytorch.org``
* **macOS Apple Silicon** — default macOS PyPI wheels (**MPS**)
* **CPU-only hosts** — default PyPI wheels

Entry points:
    python install.py [--dev] [--cpu] [--cuda 12.8]
    python -m distributed_trainer.bootstrap [--dev] ...
    python -m distributed_trainer setup-torch
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Repo root when this file lives at <repo>/distributed_trainer/bootstrap.py
REPO_ROOT = Path(__file__).resolve().parents[1]

Backend = Literal["cuda", "mps", "cpu"]

_CUDA_WHEEL_CANDIDATES: tuple[tuple[tuple[int, int], str], ...] = (
    ((12, 8), "cu128"),
    ((12, 6), "cu126"),
    ((12, 4), "cu124"),
    ((12, 1), "cu121"),
    ((11, 8), "cu118"),
)

_TORCH_INDEX = "https://download.pytorch.org/whl/{tag}"
_UNSET = object()


@dataclass(frozen=True, slots=True)
class InstallPlan:
    """Resolved install target for this machine."""

    backend: Backend
    cuda_tag: str | None = None
    reason: str = ""


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check, text=True)


def is_macos() -> bool:
    return platform.system() == "Darwin"


def is_apple_silicon() -> bool:
    """True on macOS arm64 (including Python under Rosetta reporting via sysctl)."""
    if not is_macos():
        return False
    machine = platform.machine().lower()
    if machine in {"arm64", "aarch64"}:
        return True
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "hw.optional.arm64"],
            check=False,
            capture_output=True,
            text=True,
        )
        return proc.returncode == 0 and proc.stdout.strip() == "1"
    except OSError:
        return False


def _nvidia_smi_cuda_version() -> tuple[int, int] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        proc = subprocess.run(
            ["nvidia-smi"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", proc.stdout)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _parse_cuda_arg(value: str) -> tuple[int, int]:
    parts = value.strip().lower().removeprefix("cu").split(".")
    if len(parts) == 1 and parts[0].isdigit() and len(parts[0]) >= 3:
        major, minor = int(parts[0][:-1]), int(parts[0][-1])
        return major, minor
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected CUDA like 12.8 or cu128, got {value!r}")
    return int(parts[0]), int(parts[1])


def select_cuda_tag(
    driver_cuda: tuple[int, int] | None,
    forced: tuple[int, int] | None,
) -> str | None:
    """Choose a PyTorch CUDA wheel tag, or ``None`` when CUDA is not requested."""
    target = forced if forced is not None else driver_cuda
    if target is None:
        return None
    for minimum, tag in _CUDA_WHEEL_CANDIDATES:
        if target >= minimum:
            return tag
    return _CUDA_WHEEL_CANDIDATES[-1][1]


def resolve_install_plan(
    *,
    force_cpu: bool = False,
    force_cuda: tuple[int, int] | None = None,
    driver_cuda: object = _UNSET,
    macos: bool | None = None,
    apple_silicon: bool | None = None,
) -> InstallPlan:
    """Decide cuda / mps / cpu without performing any installs.

    Pass ``driver_cuda=None`` explicitly to simulate a machine without NVIDIA
    (``_UNSET`` means “probe nvidia-smi on non-macOS”).
    """
    if macos is None:
        macos = is_macos()
    if apple_silicon is None:
        apple_silicon = is_apple_silicon()

    detected: tuple[int, int] | None
    if driver_cuda is _UNSET:
        if macos or force_cpu or force_cuda is not None:
            detected = None
        else:
            detected = _nvidia_smi_cuda_version()
    else:
        detected = driver_cuda  # type: ignore[assignment]

    if force_cpu and force_cuda is not None:
        raise ValueError("pass only one of --cpu / --cuda")

    if force_cpu:
        return InstallPlan(backend="cpu", reason="forced CPU")

    if macos:
        if force_cuda is not None:
            raise ValueError(
                "CUDA wheels are not supported on macOS; omit --cuda "
                "(Apple Silicon uses MPS via the default macOS PyTorch wheel)."
            )
        if apple_silicon:
            return InstallPlan(
                backend="mps",
                reason="macOS Apple Silicon → default PyPI torch (MPS)",
            )
        return InstallPlan(
            backend="cpu",
            reason="macOS Intel → CPU PyTorch (no MPS)",
        )

    if force_cuda is not None:
        tag = select_cuda_tag(None, force_cuda)
        return InstallPlan(
            backend="cuda",
            cuda_tag=tag,
            reason=f"forced CUDA {force_cuda[0]}.{force_cuda[1]} → {tag}",
        )

    if detected is not None:
        tag = select_cuda_tag(detected, None)
        return InstallPlan(
            backend="cuda",
            cuda_tag=tag,
            reason=f"detected NVIDIA (driver CUDA {detected[0]}.{detected[1]}) → {tag}",
        )

    return InstallPlan(backend="cpu", reason="no NVIDIA GPU detected → CPU PyTorch")


def _purge_torch_modules() -> None:
    doomed = [name for name in sys.modules if name == "torch" or name.startswith("torch.")]
    for name in doomed:
        del sys.modules[name]


def current_torch_summary() -> str:
    try:
        import torch  # type: ignore

        cuda_ok = torch.cuda.is_available()
        mps_ok = bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        )
        if cuda_ok:
            device = torch.cuda.get_device_name(0)
        elif mps_ok:
            device = "Apple MPS"
        else:
            device = "CPU"
        return (
            f"torch={torch.__version__} cuda_built={torch.version.cuda} "
            f"cuda={cuda_ok} mps={mps_ok} device={device}"
        )
    except Exception as exc:  # noqa: BLE001
        return f"torch not importable ({exc})"


def install_torch(*, plan: InstallPlan, torch_version: str | None) -> None:
    """Install torch/torchvision for the resolved backend."""
    py = sys.executable
    for _ in range(2):
        _run(
            [py, "-m", "pip", "uninstall", "-y", "torch", "torchvision", "torchaudio"],
            check=False,
        )

    packages = ["torch", "torchvision"]
    if torch_version:
        packages = [f"torch=={torch_version}", "torchvision"]

    if plan.backend == "cuda":
        assert plan.cuda_tag is not None
        index = _TORCH_INDEX.format(tag=plan.cuda_tag)
        print(f"Installing CUDA PyTorch ({plan.cuda_tag}) from {index} …", flush=True)
        _run(
            [
                py,
                "-m",
                "pip",
                "install",
                "--upgrade",
                "--force-reinstall",
                *packages,
                "--index-url",
                index,
            ]
        )
        return

    if plan.backend == "mps":
        print(
            "Installing macOS PyTorch from PyPI (MPS-enabled default wheel)…",
            flush=True,
        )
    else:
        print("Installing CPU PyTorch from PyPI…", flush=True)
    _run([py, "-m", "pip", "install", "--upgrade", "--force-reinstall", *packages])


def install_project(*, dev: bool) -> None:
    """Editable-install this repo (caller should ``chdir`` to ``REPO_ROOT``)."""
    spec = ".[dev]" if dev else "."
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "pip",
            "setuptools>=68,<82",
            "wheel",
        ]
    )
    _run(
        [sys.executable, "-m", "pip", "install", "-e", spec, "--upgrade"],
        check=True,
    )


def verify_torch(*, plan: InstallPlan) -> int:
    """Confirm the installed wheel matches the planned backend."""
    _purge_torch_modules()
    summary = current_torch_summary()
    print(f"Verify: {summary}", flush=True)
    try:
        import torch  # type: ignore
    except ImportError:
        print("ERROR: torch failed to import after install.", flush=True)
        return 1

    if plan.backend == "cuda":
        if not torch.cuda.is_available():
            print(
                "ERROR: CUDA backend planned but torch.cuda.is_available() is False.\n"
                f"  Installed build: {torch.__version__} (cuda={torch.version.cuda})",
                flush=True,
            )
            return 2
        x = torch.zeros(1, device="cuda")
        _ = x + 1
        torch.cuda.synchronize()
        print(f"GPU OK (CUDA): {torch.cuda.get_device_name(0)}", flush=True)
        return 0

    if plan.backend == "mps":
        mps_ok = bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        )
        if not mps_ok:
            print(
                "ERROR: MPS backend planned but torch.backends.mps.is_available() is False.\n"
                f"  Installed build: {torch.__version__}\n"
                "  Use an arm64 Python on Apple Silicon (not a Rosetta-only env).",
                flush=True,
            )
            return 2
        x = torch.zeros(1, device="mps")
        _ = x + 1
        print("GPU OK (MPS): Apple Silicon", flush=True)
        return 0

    print("CPU torch OK", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python install.py",
        description="Install distributed-trainer with the right PyTorch backend for this host.",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Also install [dev] extras (pytest, ruff, mypy).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU PyTorch even if a GPU backend is available.",
    )
    parser.add_argument(
        "--cuda",
        type=_parse_cuda_arg,
        default=None,
        metavar="VER",
        help="Force a CUDA toolkit target like 12.8 or cu128 (Linux/Windows only).",
    )
    parser.add_argument(
        "--torch-version",
        default=None,
        help="Optional exact torch version pin (e.g. 2.6.0).",
    )
    parser.add_argument(
        "--skip-project",
        action="store_true",
        help="Only (re)install torch/torchvision; do not pip install -e .",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(REPO_ROOT)

    print(f"Interpreter: {sys.executable}", flush=True)
    print(f"Platform: {platform.system()} {platform.machine()}", flush=True)
    print(f"Before: {current_torch_summary()}", flush=True)

    try:
        plan = resolve_install_plan(force_cpu=args.cpu, force_cuda=args.cuda)
    except ValueError as exc:
        print(f"ERROR: {exc}", flush=True)
        return 1

    print(f"Mode: {plan.reason}", flush=True)

    # Project first, torch last — avoids a later pip step overwriting CUDA with CPU.
    if not args.skip_project:
        install_project(dev=args.dev)
    install_torch(plan=plan, torch_version=args.torch_version)

    return verify_torch(plan=plan)


if __name__ == "__main__":
    raise SystemExit(main())
