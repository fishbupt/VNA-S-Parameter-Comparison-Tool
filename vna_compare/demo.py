"""Generate a synthetic DUT with a known gain/phase shift and asymmetric S12/S21."""

import sys
from pathlib import Path

import numpy as np

from .data import AFTER, BEFORE, suggest


def generate(root, points=1001):
    groups = {
        "ADC Filter": ["Auto", "Narrow", "Wide"],
        "IF Attenuator": [f"{n}dB" for n in range(0, 31, 5)],
        "IF BW Shape": ["Gaussian", "Rectangular", "Standard"],
        "IF Filter": ["Narrow", "Wide"],
        "IF Gain": ["0", "2", "4", "6", "8", "10", "11", "13", "15", "Auto"],
        "IFBW": ["1k", "10k", "20k", "100k", "600k", "1M", "5M", "10M"],
        "Receiver Attenuator": [f"{n}dB" for n in range(0, 51, 10)],
        "Source Attenuator": [f"{n}dB" for n in range(0, 51, 10)],
        "Sweep Time": ["Auto", "x2", "x5", "x10"],
        "power": [f"{n}dBm" for n in range(-20, 21, 5)],
        "步进扫模拟扫切换": ["Auto", "stepped"],
        "扫频点数（插值）": ["101", "201", "1001", "10000", "20000"],
    }
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("演示目录必须为空，避免覆盖已有测量。")
    for state in (BEFORE, AFTER):
        for g, names in groups.items():
            sweep = g.startswith("扫频点数")
            if sweep and state == BEFORE:
                continue
            folder = root / state / g
            folder.mkdir(parents=True)
            for i, name in enumerate(names):
                if state == AFTER and g == "IF Gain" and name == "0":
                    continue
                f = np.linspace(10e6, 67e9, int(name) if sweep else points)
                x = f / 67e9
                shift = (i - names.index(suggest(g, names))) * (1 if state == AFTER else 2)
                ripple = shift * (1 + 0.5 * np.sin(x * 30))
                mag = (
                    np.array([-18, -3, -5, -22])
                    - x[:, None] * [4, 1, 2, 5]
                    + ripple[:, None] * [0.03, 0.01, 0.02, 0.04]
                )
                # Deep S11 null for exercising the reference magnitude gate.
                mag[:, 0] -= 38 * np.exp(-(((x - 0.45) / 0.075) ** 2))
                delay = np.array([0.08, 0.22, 0.19, 0.10])
                angle = -360 * f[:, None] * 1e-9 * delay + ripple[:, None] * [0.4, 0.2, 0.3, 0.5]
                table = np.column_stack([f, np.stack([mag, angle], axis=2).reshape(len(f), 8)])
                np.savetxt(
                    folder / (name + ".s2p"),
                    table,
                    fmt="%.15g",
                    comments="",
                    header="! Synthetic example, not measurements\n# Hz S DB R 50",
                )


if __name__ == "__main__":
    generate(sys.argv[1] if len(sys.argv) > 1 else "demo-data")
