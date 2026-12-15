"""Allow ``python -m distributed_trainer`` to invoke the CLI."""

from distributed_trainer.cli import app

if __name__ == "__main__":
    app()
