"""Build the desktop executable on its target OS with uv run --group build build.py."""

from pathlib import Path

from PyInstaller.__main__ import run

if __name__ == "__main__":
    run(
        [
            "--name",
            "VNACompare",
            "--onefile",
            "--windowed",
            "--collect-data",
            "skrf",
            "--noconfirm",
            str(Path(__file__).with_name("main.py")),
        ]
    )
