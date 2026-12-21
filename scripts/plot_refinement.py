"""Plot the two different errors in a fixed-horizon refinement sweep."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize


def plot(path, output, split, resolution):
    with path.open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["split"] == split
            and (resolution is None or int(r["resolution"]) == resolution)
        ]
    if not rows:
        raise ValueError("No matching rows. Check split and resolution.")
    ks = sorted({int(r["K"]) for r in rows})
    ms = sorted({int(r["m"]) for r in rows})
    lookup = {(int(r["K"]), int(r["m"])): r for r in rows}
    if len(lookup) != len(rows) or len(rows) != len(ks) * len(ms):
        raise ValueError(
            "Use a complete grid for one model, dataset, split and resolution."
        )
    meta = rows[0]
    fig, axes = plt.subplots(
        1, 2, figsize=(max(10, 2 * len(ms) + 1), 2.3 + len(ks) * 0.65)
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.77, bottom=0.15, wspace=0.24)
    fig.suptitle(
        f"{meta['equation']}   /   model {meta['model']}   /   {split}   /   "
        f"{meta['resolution']} points per axis   /   {meta['trials']} seed(s)",
        y=0.95,
        fontsize=14,
        weight="bold",
        color="#14263b",
    )
    panels = [
        ("final_rel_l2_mean", "Final relative L2 error", "Blues"),
        ("defect_mean", "Mean relative fixed-point residual", "Purples"),
    ]
    for ax, (metric, title, palette) in zip(axes, panels):
        data = np.array(
            [[float(lookup[k, m][metric] or "nan") for m in ms] for k in ks]
        )
        finite = data[np.isfinite(data)]
        if not len(finite):
            raise ValueError(f"No finite values for {metric}")
        residual = metric == "defect_mean"
        # Keep zero visible even with logarithmic colors.
        image = np.maximum(1.0e-12, data) if residual else data
        norm = LogNorm() if residual else Normalize()
        ax.imshow(image, norm=norm, cmap=palette, aspect="auto")
        for (i, j), v in np.ndenumerate(data):
            label = (
                (f"{v:.1e}" if residual else f"{v:.4f}") if np.isfinite(v) else "failed"
            )
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=10,
                color="white" if norm(image[i, j]) > 0.58 else "#14263b",
            )
        ax.set_xticks(range(len(ms)), ms)
        ax.set_yticks(range(len(ks)), ks)
        ax.set_xlabel("Picard corrections m")
        ax.set_ylabel("Outer steps K")
        ax.set_title(title, loc="left", pad=10)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--split", choices=("test", "ood"), default="test")
    parser.add_argument("--resolution", type=int)
    args = parser.parse_args()
    plot(
        args.summary,
        args.out or args.summary.with_name("refinement.png"),
        args.split,
        args.resolution,
    )
