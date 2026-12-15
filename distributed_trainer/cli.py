"""Command-line interface for distributed_trainer."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from distributed_trainer import __version__
from distributed_trainer.config import load_config
from distributed_trainer.data import build_dataloaders, download_dataset, list_datasets
from distributed_trainer.device import resolve_device
from distributed_trainer.models import build_model, list_models
from distributed_trainer.training import build_trainer

app = typer.Typer(
    name="dtrain",
    help="Baselines for full-network SGD and Independent Subnetwork Training.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Distributed trainer CLI."""
    _configure_logging(verbose)


@app.command("version")
def version() -> None:
    """Print package version."""
    console.print(__version__)


@app.command("setup-torch")
def setup_torch_cmd(
    cpu: bool = typer.Option(False, "--cpu", help="Force CPU wheels."),
    cuda: Optional[str] = typer.Option(
        None,
        "--cuda",
        help="Force CUDA target like 12.8 or cu128 (Linux/Windows; ignored/rejected on macOS).",
    ),
    torch_version: Optional[str] = typer.Option(
        None,
        "--torch-version",
        help="Optional exact torch version pin.",
    ),
) -> None:
    """Install / repair PyTorch for this host (CUDA, MPS, or CPU).

    Prefer ``python install.py`` for first-time setup. Use this command to
    replace a wrong torch wheel afterward.
    """
    from distributed_trainer.bootstrap import main as bootstrap_main

    argv: list[str] = ["--skip-project"]
    if cpu:
        argv.append("--cpu")
    if cuda:
        argv.extend(["--cuda", cuda])
    if torch_version:
        argv.extend(["--torch-version", torch_version])
    raise typer.Exit(bootstrap_main(argv))


@app.command("device-info")
def device_info(
    preference: str = typer.Option("auto", help="auto | cuda | mps | cpu"),
) -> None:
    """Show the resolved compute device."""
    info = resolve_device(preference)  # type: ignore[arg-type]
    table = Table(title="Device")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("kind", info.kind)
    table.add_row("name", info.name)
    table.add_row("torch.device", str(info.device))
    table.add_row("cuda_available", str(info.cuda_available))
    table.add_row("mps_available", str(info.mps_available))
    console.print(table)


@app.command("list-datasets")
def list_datasets_cmd() -> None:
    """List registered datasets."""
    table = Table(title="Datasets")
    table.add_column("Name")
    table.add_column("Modality")
    table.add_column("Classes")
    table.add_column("Description")
    for spec in list_datasets():
        table.add_row(spec.name, spec.modality, str(spec.num_classes), spec.description)
    console.print(table)


@app.command("list-models")
def list_models_cmd() -> None:
    """List registered model architectures."""
    for name in list_models():
        console.print(f"- {name}")


@app.command("download")
def download_cmd(
    dataset: str = typer.Option(..., "--dataset", "-d", help="Registered dataset name."),
    data_dir: Path = typer.Option(Path("./data"), "--data-dir", help="Download root."),
) -> None:
    """Download a registered image or text dataset."""
    path = download_dataset(dataset, data_dir)
    console.print(f"[green]Ready:[/green] {dataset} → {path}")


@app.command("train")
def train_cmd(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML config."),
) -> None:
    """Train Baseline 1 (full_sgd) or Baseline 2 (ist) from a config file."""
    cfg = load_config(config)
    device = resolve_device(cfg.experiment.device)
    console.print(f"Device: {device}")

    data = build_dataloaders(
        cfg.data,
        seed=cfg.experiment.seed,
        vocab_size=cfg.model.vocab_size,
    )
    # Align model hyperparams with dataset when sensible.
    if cfg.model.num_classes != data.num_classes:
        console.print(
            f"[yellow]Overriding model.num_classes[/yellow] "
            f"{cfg.model.num_classes} → {data.num_classes}"
        )
        cfg.model.num_classes = data.num_classes
    if data.spec.default_in_channels is not None:
        cfg.model.in_channels = data.spec.default_in_channels

    model = build_model(cfg.model, extras=data.extras)
    trainer = build_trainer(model, data, cfg, device_info=device)
    try:
        history = trainer.fit()
        console.print(f"[green]Finished.[/green] Logs: {trainer.run_dir}")
        if history.get("val/accuracy"):
            console.print(f"Final val accuracy: {history['val/accuracy'][-1]:.4f}")
    finally:
        trainer.close()


@app.command("evaluate")
def evaluate_cmd(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML config."),
    checkpoint: Optional[Path] = typer.Option(
        None,
        "--checkpoint",
        "-k",
        help="Checkpoint path (defaults to runs/<name>/checkpoints/best.pt).",
    ),
) -> None:
    """Evaluate a checkpoint on the validation split."""
    import torch

    cfg = load_config(config)
    device = resolve_device(cfg.experiment.device)
    data = build_dataloaders(cfg.data, seed=cfg.experiment.seed, vocab_size=cfg.model.vocab_size)
    cfg.model.num_classes = data.num_classes
    if data.spec.default_in_channels is not None:
        cfg.model.in_channels = data.spec.default_in_channels

    model = build_model(cfg.model, extras=data.extras)
    trainer = build_trainer(model, data, cfg, device_info=device)
    ckpt_path = checkpoint or (trainer.ckpt_dir / "best.pt")
    if not ckpt_path.is_file():
        raise typer.BadParameter(f"Checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device.device, weights_only=False)
    trainer.model.load_state_dict(payload["model"])
    stats = trainer.evaluate()
    trainer.close()
    console.print(stats)


if __name__ == "__main__":
    app()
