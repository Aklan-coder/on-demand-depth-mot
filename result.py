"""Plot and summarise the results (run from the repository root after run.py).

    python result.py

Reads the experiment outputs in data/results/ and writes to data/figures/:
  main_results.csv        held-out table: no depth / always-on / on-demand (selected tau)
  savings.csv             depth calls avoided, latency reduction and speed-up vs always-on
  accuracy_vs_latency.png HOTA vs mean latency for every depth schedule (held-out)
  threshold_sweep.png     tuning HOTA and depth rate vs tau, with the selected tau
  latency_bars.png        latency per frame of no depth / always-on / on-demand
  significance.png        paired-bootstrap HOTA difference vs no depth (95% CI)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
RES = ROOT / "data" / "results"
OUT = ROOT / "data" / "figures"

BENCH = {  # name: (tuning split folder, held-out split folder)
    "MOT17": (RES / "train_half", RES / "val_half"),
    "MOT20": (RES / "mot20" / "train_half", RES / "mot20" / "val_half"),
    "DanceTrack": (RES / "dancetrack" / "train", RES / "dancetrack" / "val"),
}
GARNET, BLUE, GREY = "#73000A", "#2B6CB0", "#7A7A7A"


def selected_policy(report_dir: Path) -> tuple[str, float]:
    sel = pd.read_csv(report_dir / "main" / "selected_thresholds.csv")
    row = sel[sel["family"] == "od_margin"].iloc[0]
    return row["policy"], float(row["threshold"])


def load(split_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(split_dir / "main" / "summary_grouped.csv")
    return df[df["type"] != "oracle"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, savings = [], []
    fig_c, axes_c = plt.subplots(1, 3, figsize=(15, 4.2))
    fig_t, axes_t = plt.subplots(1, 3, figsize=(15, 4.0))
    fig_l, ax_l = plt.subplots(figsize=(7, 4))
    fig_s, ax_s = plt.subplots(figsize=(7, 3))
    lat = {}

    for k, (name, (tune_dir, rep_dir)) in enumerate(BENCH.items()):
        pol, tau = selected_policy(rep_dir)
        rep = load(rep_dir).set_index("policy")
        none, always, ours = rep.loc["no_depth"], rep.loc["always_depth"], rep.loc[pol]

        for label, r in [("No depth", none), ("Always-on depth", always),
                         (f"On-demand (tau={tau:.2f})", ours)]:
            rows.append({"benchmark": name, "strategy": label, "HOTA": r.HOTA, "IDF1": r.IDF1,
                         "AssA": r.AssA, "IDSW": r.IDSW, "depth_rate_%": 100 * r.depth_rate,
                         "latency_ms": r.latency_mean_ms, "FPS": r.fps})
        savings.append({"benchmark": name,
                        "depth_calls_avoided_%": 100 * (1 - ours.depth_rate),
                        "latency_reduction_%": 100 * (1 - ours.latency_mean_ms / always.latency_mean_ms),
                        "speedup_vs_always": always.latency_mean_ms / ours.latency_mean_ms,
                        "extra_ms_vs_no_depth": ours.latency_mean_ms - none.latency_mean_ms})
        lat[name] = (none.latency_mean_ms, always.latency_mean_ms, ours.latency_mean_ms)

        # accuracy vs latency (held-out)
        ax = axes_c[k]
        for typ, col, mk, lab in [("fixed", GREY, "o", "Fixed-rate"), ("random", "#A0AEC0", "s", "Random"),
                                  ("pseudo", "#D69E2E", "D", "Pseudo-depth")]:
            d = rep[rep["type"] == typ]
            ax.scatter(d.latency_mean_ms, d.HOTA, c=col, marker=mk, s=30, label=lab)
        ax.scatter(none.latency_mean_ms, none.HOTA, c="black", marker="o", s=60, label="No depth")
        ax.scatter(always.latency_mean_ms, always.HOTA, c=BLUE, marker="^", s=80, label="Always-on")
        ax.scatter(ours.latency_mean_ms, ours.HOTA, c=GARNET, marker="*", s=220, label="On-demand (ours)")
        ax.set_ylim(none.HOTA - 1.2, none.HOTA + 1.2)
        ax.set_title(name)
        ax.set_xlabel("Mean latency (ms/frame)")
        ax.grid(alpha=0.3)
        if k == 0:
            ax.set_ylabel("HOTA (held-out)")

        # threshold sweep (tuning)
        tune = load(tune_dir)
        sweep = tune[tune["policy"].str.match(r"^od_margin_thr[0-9.]+$")].sort_values("threshold")
        ax = axes_t[k]
        ax.plot(sweep.threshold, sweep.HOTA, "-o", c=GARNET, ms=4, label="Tuning HOTA")
        ax.axhline(tune.set_index("policy").loc["no_depth", "HOTA"], ls=":", c=GREY, label="No depth")
        ax.axvline(tau, c="green", label=f"Selected tau = {tau:.2f}")
        ax.set_xlabel("Ambiguity threshold tau")
        ax.set_title(name)
        ax2 = ax.twinx()
        ax2.plot(sweep.threshold, 100 * sweep.depth_rate, "--", c=BLUE, label="Depth used (%)")
        ax2.set_ylabel("Depth used (% of frames)", color=BLUE)
        if k == 0:
            ax.set_ylabel("HOTA (tuning)")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")

        # significance vs no depth
        sig = pd.read_csv(rep_dir / "main" / "significance.csv").set_index("policy").loc[pol]
        ax_s.errorbar(sig.dHOTA_vs_none, k,
                      xerr=[[sig.dHOTA_vs_none - sig.dHOTA_vs_none_lo],
                            [sig.dHOTA_vs_none_hi - sig.dHOTA_vs_none]],
                      fmt="o", c=GARNET, capsize=4)

    axes_c[0].legend(fontsize=8, loc="lower left")
    fig_c.suptitle("Accuracy vs. computational cost (held-out splits)")
    fig_c.tight_layout()
    fig_c.savefig(OUT / "accuracy_vs_latency.png", dpi=200)
    fig_t.suptitle("Threshold sweep on the tuning splits")
    fig_t.tight_layout()
    fig_t.savefig(OUT / "threshold_sweep.png", dpi=200)

    names = list(lat)
    w = 0.27
    for i, (lab, col) in enumerate([("No depth", "black"), ("Always-on", BLUE), ("On-demand (ours)", GARNET)]):
        vals = [lat[n][i] for n in names]
        bars = ax_l.bar([x + (i - 1) * w for x in range(len(names))], vals, w, color=col, label=lab)
        ax_l.bar_label(bars, fmt="%.1f", fontsize=8)
    ax_l.set_xticks(range(len(names)), names)
    ax_l.set_ylabel("Mean latency (ms/frame)")
    ax_l.set_title("Latency per frame (held-out)")
    ax_l.legend()
    fig_l.tight_layout()
    fig_l.savefig(OUT / "latency_bars.png", dpi=200)

    ax_s.axvline(0, c=GREY, ls="--")
    ax_s.set_yticks(range(len(BENCH)), list(BENCH))
    ax_s.invert_yaxis()
    ax_s.set_xlabel("HOTA difference vs no depth (95% bootstrap CI)")
    ax_s.set_title("On-demand vs no depth")
    fig_s.tight_layout()
    fig_s.savefig(OUT / "significance.png", dpi=200)

    main_df = pd.DataFrame(rows).round(2)
    sav_df = pd.DataFrame(savings).round(2)
    main_df.to_csv(OUT / "main_results.csv", index=False)
    sav_df.to_csv(OUT / "savings.csv", index=False)
    pd.set_option("display.width", 160)
    print(main_df.to_string(index=False))
    print()
    print(sav_df.to_string(index=False))
    print(f"\nFigures and tables written to {OUT}")


if __name__ == "__main__":
    main()
