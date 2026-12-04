"""Figures and LaTeX tables for the final report, generated only from recorded result CSVs."""
import shutil
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/tmp/r3/results/"
F = "/home/claude/report/figs/"
T = "/home/claude/report/tables/"
M = "#73000A"
plt.rcParams.update({"font.family": "DejaVu Sans"})
HO = {"MOT17": "val_half/main", "MOT20": "mot20/val_half/main", "DanceTrack": "dancetrack/val/main"}
TU = {"MOT17": "train_half/main", "MOT20": "mot20/train_half/main", "DanceTrack": "dancetrack/train/main"}
SEL = {"MOT17": 0.85, "MOT20": 0.80, "DanceTrack": 0.80}
od = lambda b: f"od_margin_thr{SEL[b]:g}"
load = lambda p: pd.read_csv(R + p + "/summary_grouped.csv").set_index("policy")
sig = lambda p: pd.read_csv(R + p + "/significance.csv").set_index("policy")
pct = lambda r: "0" if r == 0 else f"{r*100:.1f}"

# ---------------- figures ----------------
shutil.copy("/mnt/user-data/uploads/d2b444c4-image.png", F + "overview.png")
shutil.copy("/home/claude/fp/img/threshold_chart.png", F + "threshold.png")
shutil.copy("/home/claude/fp/img/forest.png", F + "forest.png")
shutil.copy("/home/claude/fp/img/ablation_simple.png", F + "ablation.png")

fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (b, p) in zip(axs, HO.items()):
    d = load(p); fx = d[d.type == "fixed"]; rd = d[d.type == "random"]
    ax.scatter(fx.latency_mean_ms, fx.HOTA, marker="o", s=45, c="#4a78b0", label="Fixed-rate (N = 2…50)", zorder=3)
    ax.scatter(rd.latency_mean_ms, rd.HOTA, marker="s", s=40, c="#9c7bb5", label="Random (p = 0.05…0.3)", zorder=3)
    def pt(k, c, mk, lab, s=100, z=4):
        x = d.loc[k]; ax.scatter(x.latency_mean_ms, x.HOTA, c=c, marker=mk, s=s, zorder=z, label=lab, edgecolors="black", linewidths=.6); return x
    n = pt("no_depth", "#9E9E9E", "o", "No depth")
    pt("pseudo_depth", "#c9a43a", "D", "Pseudo-depth", s=60)
    a = pt("always_depth", "#1f4e8c", "^", "Always-on depth")
    o = pt(od(b), M, "*", "On-demand (ours)", s=330, z=6)
    ax.annotate(f"{o.HOTA:.2f} HOTA, {o.latency_mean_ms:.1f} ms\ndepth on {o.depth_rate*100:.1f}%", (o.latency_mean_ms, o.HOTA),
                xytext=(22, 38), textcoords="offset points", fontsize=10, color=M, weight="bold", arrowprops=dict(arrowstyle="-", color=M))
    ax.annotate(f"{a.HOTA:.2f} HOTA\n{a.latency_mean_ms:.1f} ms", (a.latency_mean_ms, a.HOTA), xytext=(-95, 28), textcoords="offset points",
                fontsize=10, color="#1f4e8c", weight="bold", arrowprops=dict(arrowstyle="-", color="#1f4e8c"))
    ax.set_ylim(n.HOTA - 1.4, n.HOTA + 1.0); ax.set_title(b, fontsize=14, weight="bold")
    ax.set_xlabel("Mean latency (ms/frame)", fontsize=11); ax.grid(alpha=.3); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("HOTA", fontsize=11)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=6, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(F + "acc_vs_cost.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------- tables ----------------
def w(name, s): open(T + name, "w").write(s)

# main table
L = []
for b, p in HO.items():
    d = load(p)
    for i, (k, lab) in enumerate([("no_depth", "No depth"), ("always_depth", "Always-on"), (od(b), f"On-demand ($\\tau{{=}}{SEL[b]:.2f}$)")]):
        x = d.loc[k]
        row = [lab, f"{x.HOTA:.2f}", f"{x.IDF1:.2f}", f"{x.AssA:.2f}", f"{int(round(x.IDSW))}", pct(x.depth_rate), f"{x.latency_mean_ms:.1f}", f"{x.fps:.1f}"]
        if k.startswith("od_"): row = ["\\textbf{" + c + "}" for c in row]
        L.append((f"\\multirow{{3}}{{*}}{{{b}}}" if i == 0 else "") + " & " + " & ".join(row) + " \\\\")
    L.append("\\midrule" if b != "DanceTrack" else "")
w("main.tex", "\n".join(l for l in L if l))

# savings
L = []
for b, p in HO.items():
    d = load(p); a, o, n = d.loc["always_depth"], d.loc[od(b)], d.loc["no_depth"]
    L.append(f"{b} & {(1-o.depth_rate)*100:.1f} & {a.latency_mean_ms:.1f} & {o.latency_mean_ms:.1f} & {(1-o.latency_mean_ms/a.latency_mean_ms)*100:.1f} & "
             f"{a.latency_mean_ms/o.latency_mean_ms:.2f}$\\times$ & +{o.latency_mean_ms-n.latency_mean_ms:.1f} \\\\")
w("savings.tex", "\n".join(L))

# all strategies (no oracle)
rep = [("no_depth", "No depth"), ("always_depth", "Always-on"), ("fixed_N20", "Fixed, every 20"), ("fixed_N10", "Fixed, every 10"),
       ("fixed_N5", "Fixed, every 5"), ("random_r0.1", "Random, $p{=}0.1$"), ("pseudo_depth", "Pseudo-depth"), ("OD", "On-demand (ours)")]
L = []
for k, lab in rep:
    cells = [lab]
    for b, p in HO.items():
        x = load(p).loc[od(b) if k == "OD" else k]
        cells += [pct(x.depth_rate), f"{x.HOTA:.2f}", f"{int(round(x.IDSW))}", f"{x.latency_mean_ms:.1f}"]
    if k == "OD": cells = ["\\textbf{" + c + "}" for c in cells]
    L.append(" & ".join(cells) + " \\\\")
w("strategies.tex", "\n".join(L))

# threshold 0.70 vs selected
L = []
for b in HO:
    for j, (split, P) in enumerate([("Tuning", TU), ("Held-out", HO)]):
        d = load(P[b])
        for tau in [0.7, SEL[b]]:
            x = d.loc[f"od_margin_thr{tau:g}"]
            first = f"\\multirow{{4}}{{*}}{{{b}}}" if (j == 0 and tau == 0.7) else ""
            sp = f"\\multirow{{2}}{{*}}{{{split}}}" if tau == 0.7 else ""
            cells = [f"{tau:.2f}", f"{x.HOTA:.3f}", pct(x.depth_rate), f"{x.latency_mean_ms:.1f}"]
            if tau != 0.7: cells = ["\\textbf{" + c + "}" for c in cells]
            L.append(f"{first} & {sp} & " + " & ".join(cells) + " \\\\")
        if j == 0: L.append("\\cmidrule(l){2-6}")
    if b != "DanceTrack": L.append("\\midrule")
w("threshold.tex", "\n".join(L))

# helped / hurt
import json
dj = json.load(open("/home/claude/deck/data.json"))
L = []
for b in HO:
    r = dj[b]["rate"]
    L.append(f"{b} & {r['changed']*100:.2f} & {r['helped']*100:.2f} & {r['hurt']*100:.2f} & {dj[b]['auc_helped']:.3f} \\\\")
w("helped.tex", "\n".join(L))

# significance numbers for text
for b, p in HO.items():
    s = sig(p)
    print(b, "od", s.loc[od(b), ["dHOTA_vs_none", "dHOTA_vs_none_lo", "dHOTA_vs_none_hi", "dHOTA_vs_fixed", "dHOTA_vs_fixed_lo", "dHOTA_vs_fixed_hi"]].round(2).tolist(),
          "always", s.loc["always_depth", ["dHOTA_vs_none", "dHOTA_vs_none_lo", "dHOTA_vs_none_hi"]].round(2).tolist(),
          "pseudo", s.loc["pseudo_depth", ["dHOTA_vs_none", "dHOTA_vs_none_lo", "dHOTA_vs_none_hi"]].round(2).tolist())
a = sig("dancetrack/val/ablation")
for k in ["abl_weight_w0.25", "abl_weight_w1", "abl_weight_w2", "abl_stale_stale1", "abl_fallback", "abl_hold_hold10", "always_depth", "abl_weight_always_w0.25"]:
    print(k, a.loc[k, ["dHOTA_vs_none", "dHOTA_vs_none_lo", "dHOTA_vs_none_hi"]].round(2).tolist(), round(load("dancetrack/val/ablation").loc[k].depth_rate * 100, 1))
print("done")
