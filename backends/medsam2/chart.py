"""A debug chart of a batch prediction: predicted IoU and object score per Label Studio frame."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#2a74d4", "#e0631f"


def save_chart(out: str, title: str, rows: dict, threshold: float):
    """rows: {Label Studio frame: {"hand": bool, "iou": float | None, "object_score": float | None,
    "left_out": bool}}. Hand-labelled frames are gaps (SAM2 reports fixed values there); frames
    without a polygon are orange. threshold: the label's object score threshold (not drawn if infinite)."""
    frames = sorted(rows)
    hand = [f for f in frames if rows[f]["hand"]]
    x = np.array(frames)
    value = lambda f, key: np.nan if rows[f]["hand"] or rows[f][key] is None else rows[f][key]
    iou = np.array([value(f, "iou") for f in frames])
    obj = np.array([value(f, "object_score") for f in frames])
    left_out = np.array([rows[f]["left_out"] for f in frames])

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 9.4), sharex=True, facecolor="#fcfcfa")
    for ax in (a1, a2):
        ax.set_facecolor("#fcfcfa")
        ax.grid(axis="y", color="#e2e2e2")
        # A labelled gridline every 5 frames (10 or 20 on longer videos, so the numbers fit), a faint
        # one on every frame; frame numbers under both panels
        step = 5 if len(x) <= 100 else 10 if len(x) <= 200 else 20
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
        ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(1))
        ax.grid(axis="x", which="major", color="#cfcfcf", lw=0.9)
        ax.grid(axis="x", which="minor", color="#ececec", lw=0.5)
        ax.tick_params(axis="x", which="both", labelbottom=True, labelsize=9)
        y = iou if ax is a1 else obj
        ax.plot(x, y, color=BLUE, lw=2.2)
        # A frame between two gaps (hand labels) has no neighbour to draw a line to: mark it
        padded = np.concatenate([[np.nan], y, [np.nan]])
        alone = ~np.isnan(y) & np.isnan(padded[:-2]) & np.isnan(padded[2:])
        ax.plot(x[alone], y[alone], "o", color=BLUE, ms=5)
        # Frames without a polygon in the prediction
        ax.plot(x[left_out], y[left_out], "o", color=ORANGE, ms=6, zorder=3)
        for f in hand:
            ax.axvline(f, ymin=0, ymax=0.06, color="#9a9a9a", lw=1.5)
    a1.set_ylim(0, 1)
    a1.set_title("Predicted IoU (best candidate mask)", loc="left", fontsize=14)
    a2.axhline(0, color="#555", lw=1.2)
    a2.text(x[-1], 0.2, "0: SAM2 empties the mask below this", ha="right", va="bottom", fontsize=10, color="#333")
    if np.isfinite(threshold):
        a2.axhline(threshold, color=ORANGE, lw=1.2)
        a2.text(x[0], threshold + 0.2, f"Threshold {threshold:.2f}", ha="left",
                va="bottom", fontsize=10, color=ORANGE, zorder=4,
                bbox={"facecolor": "#fcfcfa", "edgecolor": "none", "pad": 1})
    a2.set_title("Object score (logit)", loc="left", fontsize=14)
    a2.set_xlabel("Label Studio frame", fontsize=12)
    a2.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    fig.suptitle(title, x=0.045, ha="left", fontsize=15)
    fig.text(0.045, 0.01, "Grey ticks: hand-labelled frames (gaps in the lines; SAM2 reports fixed values there). "
             "Orange: frames with no polygon for this label (an incomplete frame, or cut off by one).",
             fontsize=10, color="#444")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
