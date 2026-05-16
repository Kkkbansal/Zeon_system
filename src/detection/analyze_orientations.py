"""
src/analyze_orientations.py  --  STEP 0 (Orientation EDA)
==========================================================
Explore the angle_deg distribution in annotations.csv BEFORE
running the orientation pipeline.

Produces:
    results/orientation_eda/angle_histogram.png
    results/orientation_eda/angle_polar.png
    results/orientation_eda/bbox_rotation_scatter.png
    results/orientation_eda/eda_summary.txt

Run from project root:
    python src/analyze_orientations.py
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # non-interactive backend (no display needed)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ANNOTATIONS_CSV = "annotations.csv"
EDA_DIR         = os.path.join("results", "orientation_eda")

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_annotations():
    if not os.path.exists(ANNOTATIONS_CSV):
        print(f"[ERROR] {ANNOTATIONS_CSV} not found. Run from project root.")
        sys.exit(1)
    df = pd.read_csv(ANNOTATIONS_CSV)
    print(f"[OK] Loaded {len(df)} tube annotations across {df['image'].nunique()} images")
    return df


def classify_sub_population(df):
    """Tag each row as 'axis_aligned' or 'rotated_box'."""
    df = df.copy()
    df["sub_pop"] = np.where(df["bbox_rotation"].abs() < 1.0, "axis_aligned", "rotated_box")
    return df


# ── Plot 1 — Angle Histogram ──────────────────────────────────────────────────

def plot_histogram(df, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("angle_deg Distribution", fontsize=14, fontweight="bold")

    ax1, ax2 = axes

    # All tubes
    ax1.hist(df["angle_deg"], bins=36, color="#4C72B0", edgecolor="white",
             linewidth=0.5, range=(0, 360))
    ax1.set_title("All 372 tubes")
    ax1.set_xlabel("angle_deg (degrees)")
    ax1.set_ylabel("Count")
    ax1.set_xlim(0, 360)
    ax1.set_xticks(range(0, 361, 45))
    ax1.grid(axis="y", alpha=0.3)

    # By sub-population
    colors = {"axis_aligned": "#2196F3", "rotated_box": "#FF5722"}
    for sub, grp in df.groupby("sub_pop"):
        ax2.hist(grp["angle_deg"], bins=36, alpha=0.65, label=f"{sub} (n={len(grp)})",
                 color=colors[sub], edgecolor="white", linewidth=0.5, range=(0, 360))
    ax2.set_title("By Sub-population")
    ax2.set_xlabel("angle_deg (degrees)")
    ax2.set_ylabel("Count")
    ax2.set_xlim(0, 360)
    ax2.set_xticks(range(0, 361, 45))
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(out_dir, "angle_histogram.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  [saved] {path}")


# ── Plot 2 — Polar Plot ───────────────────────────────────────────────────────

def plot_polar(df, out_dir):
    fig = plt.figure(figsize=(12, 5))
    fig.suptitle("Polar Distribution of angle_deg", fontsize=13, fontweight="bold")

    gs = gridspec.GridSpec(1, 2)

    for col_idx, (sub, title) in enumerate([("all", "All Tubes"),
                                             ("rotated_box", "Rotated-box Only")]):
        ax = fig.add_subplot(gs[col_idx], projection="polar")
        subset = df if sub == "all" else df[df["sub_pop"] == sub]

        angles_rad = np.deg2rad(subset["angle_deg"].values)
        # Bin into 36 segments (10° each)
        bin_edges  = np.linspace(0, 2 * np.pi, 37)
        counts, _  = np.histogram(angles_rad, bins=bin_edges)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        width       = bin_edges[1] - bin_edges[0]

        bars = ax.bar(bin_centers, counts, width=width, bottom=0,
                      color="#4C72B0", edgecolor="white", linewidth=0.4, alpha=0.8)

        # Colour by intensity
        max_c = max(counts) if max(counts) > 0 else 1
        cm    = plt.cm.viridis
        for bar, cnt in zip(bars, counts):
            bar.set_facecolor(cm(cnt / max_c))

        ax.set_title(f"{title}\n(n={len(subset)})", pad=15)
        ax.set_theta_zero_location("N")    # 0° at top
        ax.set_theta_direction(-1)         # clockwise

    plt.tight_layout()
    path = os.path.join(out_dir, "angle_polar.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  [saved] {path}")


# ── Plot 3 — bbox_rotation scatter ───────────────────────────────────────────

def plot_rotation_scatter(df, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"axis_aligned": "#2196F3", "rotated_box": "#FF5722"}
    for sub, grp in df.groupby("sub_pop"):
        ax.scatter(grp["bbox_rotation"], grp["angle_deg"],
                   alpha=0.35, s=18, c=colors[sub], label=f"{sub} (n={len(grp)})")
    ax.set_xlabel("bbox_rotation (degrees)")
    ax.set_ylabel("angle_deg (degrees)")
    ax.set_title("bbox_rotation  vs  angle_deg")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(out_dir, "bbox_rotation_scatter.png")
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  [saved] {path}")


# ── Quadrant table ────────────────────────────────────────────────────────────

def quadrant_table(df):
    bins   = [0, 90, 180, 270, 360]
    labels = ["0-90 deg", "90-180 deg", "180-270 deg", "270-360 deg"]
    df2    = df.copy()
    df2["quadrant"] = pd.cut(df2["angle_deg"], bins=bins, labels=labels,
                              include_lowest=True, right=True)
    tbl = df2.groupby("quadrant", observed=True).size().reset_index(name="count")
    tbl["pct"] = (tbl["count"] / len(df2) * 100).round(1)
    return tbl


# ── Summary text ──────────────────────────────────────────────────────────────

def write_summary(df, out_dir):
    df   = classify_sub_population(df)
    tbl  = quadrant_table(df)
    aa   = df[df["sub_pop"] == "axis_aligned"]
    rb   = df[df["sub_pop"] == "rotated_box"]

    lines = [
        "=" * 60,
        "  ORIENTATION EDA SUMMARY",
        "=" * 60,
        f"  Total tubes       : {len(df)}",
        f"  Images            : {df['image'].nunique()}",
        f"  Avg tubes / image : {len(df) / df['image'].nunique():.1f}",
        "",
        "  SUB-POPULATIONS",
        f"    axis_aligned (bbox_rotation ~0)   : {len(aa):>4}  ({100*len(aa)/len(df):.1f}%)",
        f"    rotated_box  (bbox_rotation != 0) : {len(rb):>4}  ({100*len(rb)/len(df):.1f}%)",
        "",
        "  angle_deg STATS",
        f"    Min    : {df['angle_deg'].min():.1f}°",
        f"    Max    : {df['angle_deg'].max():.1f}°",
        f"    Mean   : {df['angle_deg'].mean():.1f}°",
        f"    Median : {df['angle_deg'].median():.1f}°",
        f"    Std    : {df['angle_deg'].std():.1f}°",
        "",
        "  QUADRANT DISTRIBUTION",
    ]
    for _, row in tbl.iterrows():
        lines.append(f"    {row['quadrant']}  :  {row['count']:>4} tubes  ({row['pct']:.1f}%)")

    lines += [
        "",
        "  bbox_rotation STATS (rotated-box sub-pop only)",
        f"    Min    : {rb['bbox_rotation'].min():.1f}°",
        f"    Max    : {rb['bbox_rotation'].max():.1f}°",
        f"    Mean   : {rb['bbox_rotation'].mean():.1f}°",
        "",
        "  IMPLICATION FOR ORIENTATION PIPELINE",
        "    Majority of tubes are axis-aligned -> PCA + tab detection applies directly.",
        "    Rotated-box tubes have a skewed crop; orient_pipeline.py",
        "    accounts for this via padded crop + contour-level PCA.",
        "=" * 60,
    ]

    summary = "\n".join(lines)
    print("\n" + summary)

    path = os.path.join(out_dir, "eda_summary.txt")
    with open(path, "w") as f:
        f.write(summary + "\n")
    print(f"\n  [saved] {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  STEP 0: Orientation EDA  (analyze_orientations.py)")
    print("=" * 60)

    os.makedirs(EDA_DIR, exist_ok=True)

    df = load_annotations()
    df = classify_sub_population(df)

    print(f"\n  Sub-populations:")
    print(f"    axis_aligned : {(df['sub_pop']=='axis_aligned').sum()}")
    print(f"    rotated_box  : {(df['sub_pop']=='rotated_box').sum()}")

    print("\n  Generating plots...")
    plot_histogram(df, EDA_DIR)
    plot_polar(df, EDA_DIR)
    plot_rotation_scatter(df, EDA_DIR)

    write_summary(df, EDA_DIR)

    print(f"\n{'=' * 60}")
    print(f"  [DONE] EDA complete. Plots saved to {EDA_DIR}/")
    print(f"  Next step -> python src/orient_pipeline.py (then infer_orientation.py)")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
