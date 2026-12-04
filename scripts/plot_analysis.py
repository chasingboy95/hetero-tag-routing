import json
import os

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

DATASETS = ["Roman-Empire", "Amazon-Ratings", "History", "Children"]
COLORS = {
    "Roman-Empire": "#1f77b4",
    "Amazon-Ratings": "#ff7f0e",
    "History": "#2ca02c",
    "Children": "#d62728",
}
MARKERS = {
    "Roman-Empire": "o",
    "Amazon-Ratings": "s",
    "History": "^",
    "Children": "D",
}


def load_all_json(log_dir="results/analysis"):
    data = {}
    for ds in DATASETS:
        path = os.path.join(log_dir, f"analysis_{ds}.json")
        with open(path, "r", encoding="utf-8") as f:
            data[ds] = json.load(f)
    return data


def plot_sensitivity(all_data, out_dir="figs"):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), dpi=300)
    configs = [
        ("knn_k", r"Semantic $k$-NN Neighbors ($k$)", ["5", "10", "15", "20"]),
        (
            "keep_ratio",
            r"Semantic Pruning Ratio ($\rho$)",
            ["0.25", "0.5", "0.75", "1.0"],
        ),
        ("num_layers", r"Number of Layers ($L$)", ["1", "2", "3", "4"]),
    ]

    for ax, (key, xlabel, x_keys) in zip(axes, configs):
        x_pos = np.arange(len(x_keys))
        for ds in DATASETS:
            sens = all_data[ds]["sensitivity"][key]
            means = np.array([sens[k]["mean"] for k in x_keys])
            stds = np.array([sens[k]["std"] for k in x_keys])
            # Normalize relative to first point or plot raw? Raw is clearer on dual/shared scale,
            # here we plot raw accuracy with light std band.
            ax.plot(
                x_pos,
                means,
                label=ds,
                color=COLORS[ds],
                marker=MARKERS[ds],
                linewidth=1.8,
                markersize=5.5,
            )
            ax.fill_between(
                x_pos, means - stds, means + stds, color=COLORS[ds], alpha=0.12
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_keys)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Test Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.04),
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("pdf", "png"):
        plt.savefig(
            os.path.join(out_dir, f"fig_sensitivity.{ext}"), bbox_inches="tight"
        )
    plt.close(fig)


def plot_routing(all_data, out_dir="figs"):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), dpi=300)
    channels = ["Self", "Orig_LP", "Orig_HP", "Sem_LP"]
    ch_colors = ["#4c72b0", "#55a868", "#c44e52", "#8172b2"]

    # Left: Macro routing weights across datasets (L=4 10-split means)
    macro_gates = {
        "Roman-Empire\n(H=0.047)": [0.060, 0.155, 0.528, 0.257],
        "Amazon-Ratings\n(H=0.380)": [0.134, 0.150, 0.494, 0.222],
        "Children\n(H=0.422)": [0.088, 0.184, 0.532, 0.197],
        "History\n(H=0.640)": [0.148, 0.220, 0.384, 0.249],
    }
    ax = axes[0]
    ds_labels = list(macro_gates.keys())
    x = np.arange(len(ds_labels))
    bottom = np.zeros(len(ds_labels))
    for i, ch in enumerate(channels):
        vals = np.array([macro_gates[d][i] for d in ds_labels])
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=0.55,
            label=ch,
            color=ch_colors[i],
            edgecolor="white",
        )
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=8.5)
    ax.set_ylabel("Mean Routing Weight")
    ax.set_ylim(0, 1.02)
    ax.set_title("(a) Cross-Dataset Macro Routing ($L=4$)")

    # Right: Micro node-level routing on Amazon-Ratings
    ax = axes[1]
    nr = all_data["Amazon-Ratings"]["node_routing"]
    buckets = ["[0.0, 0.2)", "[0.2, 0.4)", "[0.4, 0.6)", "[0.6, 0.8)", "[0.8, 1.0]"]
    x2 = np.arange(len(buckets))
    bottom2 = np.zeros(len(buckets))
    for i, ch in enumerate(channels):
        vals = np.array([nr[b][ch] for b in buckets])
        ax.bar(
            x2, vals, bottom=bottom2, width=0.55, color=ch_colors[i], edgecolor="white"
        )
        bottom2 += vals
    ax.set_xticks(x2)
    ax.set_xticklabels(buckets, fontsize=8.5)
    ax.set_xlabel("Node Local Homophily Ratio")
    ax.set_ylim(0, 1.02)
    ax.set_title("(b) Node-Level Routing on Amazon-Ratings")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.05),
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("pdf", "png"):
        plt.savefig(os.path.join(out_dir, f"fig_routing.{ext}"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("figs", exist_ok=True)
    all_data = load_all_json("results/analysis")
    plot_sensitivity(all_data, "figs")
    plot_routing(all_data, "figs")
    print("[Done] Saved figures to figs/fig_sensitivity.pdf and figs/fig_routing.pdf")
