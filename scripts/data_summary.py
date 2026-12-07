"""Aggregate data summaries for the report's Data section. Prints and writes aggregates only.

Reads the 10 Hz feature cache (index.json + <session>.meta.npy) and split.json, and applies the
same target rules as experiments/sparse_run.py: a target frame has finite steering and speed,
speed above 3 m/s, 29 earlier frames, and no step longer than 0.2 s inside its 30-frame window.
Targets that pass every rule except the last are counted separately as "natural-gap" windows.

No session identifier is printed or written; per-split totals and pooled distributions only.

    python scripts/data_summary.py --cache /path/to/features \
        --split /path/to/split --out /path/to/output
"""
import argparse
import json
import os
import sys

import numpy as np

MOVING = 3.0          # m/s, as in sparse_run.py
STEPS = 30            # window length
MAX_STEP = 0.2        # s, the window filter in sparse_run.py
BIN_EDGES = (5.0, 15.0)
BIN_NAMES = ("[0,5)", "[5,15)", "[15,inf)")


def refuse_inside_git(path):
    d = os.path.abspath(path)
    while True:
        if os.path.exists(os.path.join(d, ".git")):
            sys.exit(f"refusing to write HDD-derived output inside a git working tree ({d})")
        parent = os.path.dirname(d)
        if parent == d:
            return
        d = parent


def bins(a):
    a = np.abs(a)
    if not a.size:
        return [float("nan")] * 3
    return [float((a < BIN_EDGES[0]).mean()), float(((a >= BIN_EDGES[0]) & (a < BIN_EDGES[1])).mean()),
            float((a >= BIN_EDGES[1]).mean())]


def session_stats(t, steer, speed):
    n = t.size
    finite = np.isfinite(steer) & np.isfinite(speed)
    ok = finite & (speed > MOVING)
    tgt = np.flatnonzero(ok)
    tgt = tgt[tgt >= STEPS - 1]
    if tgt.size:
        win = tgt[:, None] - np.arange(STEPS - 1, -1, -1)[None]
        long_step = np.diff(t[win], axis=1).max(1) > MAX_STEP
    else:
        long_step = np.zeros(0, bool)
    dt = np.diff(t)
    return dict(frames=n, finite=int(finite.sum()), moving=int(ok.sum()),
                kept=tgt[~long_step], gap=tgt[long_step], dt=dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", required=True, help="directory holding split.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val"],
                    help="add test only once the group agrees; default train and val")
    a = ap.parse_args()
    out = os.path.expanduser(a.out)
    refuse_inside_git(out)
    os.makedirs(out, exist_ok=True)
    os.chmod(out, 0o700)

    idx = json.load(open(os.path.join(a.cache, "index.json")))
    split = json.load(open(os.path.join(a.split, "split.json")))

    res = {"base_hz": idx["base_hz"], "rules": dict(moving_mps=MOVING, window=STEPS, max_step_s=MAX_STEP),
           "split_totals": {k: v for k, v in split["totals"].items() if k in a.splits or k == "dropped"},
           "splits": {}}
    pooled = {}
    for name in a.splits:
        agg = dict(sessions=0, clusters=set(), frames=0, finite=0, moving=0, kept=0, gap=0)
        y_kept, y_gap, v_kept, v_gap, dts = [], [], [], [], []
        for s, meta in sorted(idx["sessions"].items()):
            if meta["split"] != name:
                continue
            m = np.load(os.path.join(a.cache, f"{s}.meta.npy"), mmap_mode="r")
            t, steer, speed = (np.asarray(m[:, i], dtype=np.float64) for i in range(3))
            st = session_stats(t, steer, speed)
            agg["sessions"] += 1
            agg["clusters"].add(meta["cluster"])
            for k in ("frames", "finite", "moving"):
                agg[k] += st[k]
            agg["kept"] += st["kept"].size
            agg["gap"] += st["gap"].size
            y_kept.append(steer[st["kept"]]); y_gap.append(steer[st["gap"]])
            v_kept.append(speed[st["kept"]]); v_gap.append(speed[st["gap"]])
            dts.append(st["dt"])
        y_kept, y_gap = np.concatenate(y_kept), np.concatenate(y_gap)
        v_kept, v_gap = np.concatenate(v_kept), np.concatenate(v_gap)
        dt = np.concatenate(dts)
        med = float(np.median(dt))
        eligible = agg["kept"] + agg["gap"]
        res["splits"][name] = dict(
            sessions=agg["sessions"], route_groups=len(agg["clusters"]),
            frames_10hz=agg["frames"], frames_with_labels=agg["finite"], frames_moving=agg["moving"],
            target_windows=agg["kept"], natural_gap_windows=agg["gap"],
            natural_gap_share=agg["gap"] / eligible if eligible else float("nan"),
            steer_bins_kept=dict(zip(BIN_NAMES, bins(y_kept))),
            steer_bins_gap=dict(zip(BIN_NAMES, bins(y_gap))),
            abs_steer_pcts_kept=np.percentile(np.abs(y_kept), [50, 90, 99]).round(2).tolist(),
            speed_pcts_kept=np.percentile(v_kept, [10, 50, 90]).round(2).tolist(),
            speed_pcts_gap=np.percentile(v_gap, [10, 50, 90]).round(2).tolist() if v_gap.size else None,
            median_step_s=round(med, 4),
            steps_over_0p2s=int((dt > MAX_STEP).sum()), steps_over_1s=int((dt > 1.0).sum()),
            share_steps_over_0p2s=float((dt > MAX_STEP).mean()),
        )
        pooled[name] = dict(y=y_kept, v=v_kept)

    fd = os.path.join(a.split, "frame_distance.npz")
    if os.path.exists(fd):
        z = np.load(fd)
        for name in ("val", "test"):
            if name not in a.splits:
                continue
            ds = [z[s] for s, meta in split["sessions"].items() if meta["split"] == name and s in z.files]
            if ds:
                d = np.concatenate(ds)
                res["splits"][name]["frames_beyond_50m_of_train"] = float(np.mean(d > 50))
                res["splits"][name]["frames_beyond_200m_of_train"] = float(np.mean(d > 200))

    json.dump(res, open(os.path.join(out, "data_summary.json"), "w"), indent=1, default=list)
    print_table(res)
    plot(pooled, out)


def print_table(res):
    print(f"{'split':>6} {'sess':>5} {'groups':>6} {'hours':>6} {'targets':>9} {'gap win':>8} {'gap %':>6}"
          f" {'[0,5)':>6} {'[5,15)':>7} {'[15,)':>6}")
    for name, s in res["splits"].items():
        h = res["split_totals"].get(name, {}).get("hours", float("nan"))
        b = list(s["steer_bins_kept"].values())
        print(f"{name:>6} {s['sessions']:5d} {s['route_groups']:6d} {h:6.2f} {s['target_windows']:9,d}"
              f" {s['natural_gap_windows']:8,d} {100 * s['natural_gap_share']:5.1f}%"
              f" {100 * b[0]:5.1f}% {100 * b[1]:6.1f}% {100 * b[2]:5.1f}%")
    for name, s in res["splits"].items():
        g = list(s["steer_bins_gap"].values())
        print(f"{name}: |steer| bins in natural-gap windows " + ", ".join(f"{n} {100 * v:.1f}%" for n, v in zip(BIN_NAMES, g))
              + f"; speed p10/p50/p90 kept {s['speed_pcts_kept']} gap {s['speed_pcts_gap']}")
        if "frames_beyond_50m_of_train" in s:
            print(f"{name}: frames beyond 50 m / 200 m of any training track "
                  f"{100 * s['frames_beyond_50m_of_train']:.1f}% / {100 * s['frames_beyond_200m_of_train']:.1f}%")
    if "dropped" in res["split_totals"]:
        d = res["split_totals"]["dropped"]
        print(f"dropped by the sync rule: {d['sessions']} sessions, {d['hours']} h")


def plot(pooled, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: figures skipped (pip install matplotlib)")
        return
    # Drawn at the size it appears in the report (5.5 in wide), so the text stays near body size.
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
    styles = {"train": "-", "val": "--", "test": ":"}
    fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.75))
    edges = np.arange(0, 181, 5)
    for name, d in pooled.items():
        ls = styles.get(name, "-")
        ax[0].hist(np.clip(np.abs(d["y"]), 0, 180), bins=edges, density=True,
                   histtype="step", ls=ls, lw=1.0, label=name)
        ax[1].hist(d["v"], bins=np.arange(MOVING, 36, 1), density=True,
                   histtype="step", ls=ls, lw=1.0, label=name)
    ax[0].set_yscale("log")
    for e in BIN_EDGES:
        ax[0].axvline(e, color="grey", lw=0.6, ls=":")
    ax[0].set_xlabel("|steering angle| (deg), clipped at 180")
    ax[1].set_xlabel("speed (m/s)")
    for x in ax:
        x.set_ylabel("density")
        x.legend(frameon=False, handlelength=1.8)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "data_distributions.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(out, "data_distributions.pdf"), bbox_inches="tight")
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
