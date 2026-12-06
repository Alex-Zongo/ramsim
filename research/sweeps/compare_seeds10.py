"""
Three seeds vs ten: does any reported number or claim move? (2026-12-01)

Reads the 10-seed study (research/sweeps/out/seeds10_2026-12-01/, written by
run_seeds10.sh) and the 3-seed outputs the paper currently uses
(research/sweeps/out/). It does three things:

  1. merges the per-seed demand-sweep folders into one vhatt_sweep.csv /
     vhatt_detail.json inside the 10-seed folder;
  2. checks that seeds 5-7 in the 10-seed study equal the stored 3-seed runs
     exactly (same code, same schedules: the two studies are comparable);
  3. for every reported quantity, prints the 3-seed mean, the 10-seed mean,
     SD and 95% confidence half-width (t, 9 dof), and flags a 3-seed mean
     that falls outside the 10-seed interval. Then checks the qualitative
     claims seed by seed.

Writes a markdown report to <seeds10>/compare_3_vs_10.md.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD = os.path.join(ROOT, "research", "sweeps", "out")
NEW = os.path.join(OLD, "seeds10_2026-12-01")
T95 = {9: 2.262, 2: 4.303}
OUT_LINES: list[str] = []


def say(s=""):
    print(s)
    OUT_LINES.append(s)


# ---------------------------------------------------------------- 1. merge sweep
def merge_sweep():
    dirs = sorted(glob.glob(os.path.join(NEW, "sweep_seed*")),
                  key=lambda p: int(p.rsplit("seed", 1)[1]))
    frames, det = [], {}
    for d in dirs:
        frames.append(pd.read_csv(os.path.join(d, "vhatt_sweep.csv")))
        for k, v in json.load(open(os.path.join(d, "vhatt_detail.json"))).items():
            det.setdefault(k, []).extend(v)
    df = pd.concat(frames, ignore_index=True)
    # restore the serial script's row order: net, strategic, rate, seed
    order = {"direct": 0, "routed": 1}
    sorder = {"terminal": 0, "rbs": 1, "scm2": 2}
    df = df.assign(_n=df.config.map(order), _s=df.strategic.map(sorder)) \
           .sort_values(["_n", "_s", "rate", "seed"]).drop(columns=["_n", "_s"])
    df.to_csv(os.path.join(NEW, "vhatt_sweep.csv"), index=False)
    json.dump(det, open(os.path.join(NEW, "vhatt_detail.json"), "w"))
    return df


# ---------------------------------------------------------------- 2. subset check
SUBSET = [("vhatt_sweep.csv", ["config", "strategic", "rate", "seed"]),
          ("scheduler_risk.csv", ["config", "strategic", "seed"]),
          ("scheduler_risk_ports.csv", None),
          ("tlof_sensitivity.csv", ["config", "strategic", "seed"]),
          ("dep_slot_sensitivity.csv", ["dep_slot_s", "config", "strategic", "seed"]),
          ("energy_ablation.csv", ["config", "arm", "rate", "seed"]),
          ("energy_plan_vs_flown.csv", ["network", "strategic", "seed", "fid"])]


def subset_check():
    say("## 1. Seeds 5-7 reproduce the stored 3-seed runs")
    say("")
    bad = 0
    for name, key in SUBSET:
        a = pd.read_csv(os.path.join(OLD, name))
        b = pd.read_csv(os.path.join(NEW, name))
        b = b[b.seed.isin([5, 6, 7])]
        key = key or ["config", "strategic", "seed", "dest"]
        a = a.sort_values(key).reset_index(drop=True)
        b = b.sort_values(key).reset_index(drop=True)[a.columns]
        same = a.shape == b.shape and all(
            a[c].equals(b[c]) or np.allclose(a[c].astype(float), b[c].astype(float),
                                             rtol=0, atol=0, equal_nan=True)
            if a[c].dtype != object else a[c].equals(b[c]) for c in a.columns)
        bad += not same
        say(f"- {name}: {len(a)} rows, {'identical' if same else '**DIFFERENT**'}")
    for sub in ("data_paired", "data_paired_terminal", "data_paired_scm2"):
        n = len(glob.glob(os.path.join(NEW, "tikz", sub, "*.dat")))
        say(f"- {sub}: {n} files written (seeds pooled, so not comparable row by row)")
    say("")
    return bad


# ---------------------------------------------------------------- 3. numbers
def stats(v):
    v = np.asarray(v, dtype=float)
    n = len(v)
    sd = v.std(ddof=1) if n > 1 else 0.0
    return v.mean(), sd, T95.get(n - 1, 2.0) * sd / np.sqrt(n)


FLAGS: list[str] = []


def row(label, old_vals, new_vals, fmt="{:.1f}"):
    m3 = np.mean(old_vals)
    m10, sd10, h10 = stats(new_vals)
    out = abs(m3 - m10) > h10 + 1e-12
    if out:
        FLAGS.append(f"{label}: 3-seed {fmt.format(m3)} vs 10-seed {fmt.format(m10)} ± {fmt.format(h10)}")
    say(f"| {label} | {fmt.format(m3)} | {fmt.format(m10)} | {fmt.format(sd10)} | "
        f"± {fmt.format(h10)} | {'**outside**' if out else ''} |")


def header(title):
    say(f"### {title}")
    say("")
    say("| Quantity | 3 seeds | 10 seeds | SD (10) | 95% CI (10) | |")
    say("|---|---|---|---|---|---|")


CFG = {"direct": "P2P", "routed": "Struct"}
LAYER = {"terminal": "SDR", "rbs": "CD-RBS", "scm2": "IER"}


def numbers():
    say("## 2. Every reported number: 3-seed mean vs 10-seed mean")
    say("")
    say("Flag = the 3-seed mean lies outside the 10-seed 95% confidence interval.")
    say("")

    # --- V.A demand sweep (CD-RBS) ---
    o = pd.read_csv(os.path.join(OLD, "vhatt_sweep.csv"))
    n = pd.read_csv(os.path.join(NEW, "vhatt_sweep.csv"))
    for d in (o, n):
        d["los_per_served"] = d.n_intrusions / d.n_done.clip(lower=1)
    header("V.A Demand sweep, CD-RBS (fig:demand)")
    for cfg in ("direct", "routed"):
        for rate in sorted(o[o.strategic == "rbs"].rate.unique()):
            go = o[(o.config == cfg) & (o.strategic == "rbs") & (o.rate == rate)]
            gn = n[(n.config == cfg) & (n.strategic == "rbs") & (n.rate == rate)]
            for col, lab, fmt in (("served_pct", "served %", "{:.1f}"),
                                  ("served_per_hr", "served/h", "{:.1f}"),
                                  ("los_per_served", "LoS/served", "{:.3f}"),
                                  ("ground_delay_min", "ground delay min", "{:.2f}")):
                row(f"{CFG[cfg]} {rate:g}/h {lab}", go[col], gn[col], fmt)
    say("")

    # --- V.B T3 ---
    o = pd.read_csv(os.path.join(OLD, "scheduler_risk.csv"))
    n = pd.read_csv(os.path.join(NEW, "scheduler_risk.csv"))
    for d in (o, n):
        d["intr_beyond_600m"] = d.n_intrusions - d.intr_within_600m
    header("V.B/V.D Strategic comparison at 130/h (tab:risk, fig:schedulers)")
    t3 = [("served_pct", "served %", "{:.1f}"), ("ground_delay_min", "ground delay", "{:.2f}"),
          ("strategic_delay_min", "strategic delay", "{:.2f}"), ("hold_min", "holding", "{:.2f}"),
          ("n_intrusions", "LoS", "{:.1f}"), ("intr_beyond_600m", "LoS >600 m", "{:.1f}"),
          ("n_resolutions", "resolutions", "{:.0f}"),
          ("pct_arr_below_reserve", "below reserve %", "{:.2f}"),
          ("n_hold_exhausted", "holds to reserve", "{:.1f}"),
          ("median_margin_pp", "median margin pp", "{:.1f}")]
    for cfg in ("direct", "routed"):
        for s in ("terminal", "rbs", "scm2"):
            go = o[(o.config == cfg) & (o.strategic == s)]
            gn = n[(n.config == cfg) & (n.strategic == s)]
            for col, lab, fmt in t3:
                row(f"{CFG[cfg]} {LAYER[s]} {lab}", go[col], gn[col], fmt)
    say("")

    # --- V.D per-vertiport (THA) ---
    po = pd.read_csv(os.path.join(OLD, "scheduler_risk_ports.csv"))
    pn = pd.read_csv(os.path.join(NEW, "scheduler_risk_ports.csv"))
    header("V.D THA per-vertiport (scheduler_risk_ports.csv)")
    num = [c for c in po.columns if c not in ("config", "strategic", "seed", "dest", "network")
           and po[c].dtype != object]
    for cfg in ("direct", "routed"):
        go = po[(po.config == cfg) & (po.strategic == "rbs") & (po.dest == "THA")]
        gn = pn[(pn.config == cfg) & (pn.strategic == "rbs") & (pn.dest == "THA")]
        for col in num:
            row(f"{CFG[cfg]} CD-RBS THA {col}", go[col], gn[col], "{:.2f}")
    say("")

    # --- V.E T4 ---
    base_o, base_n = o, n
    so = pd.read_csv(os.path.join(OLD, "dep_slot_sensitivity.csv"))
    sn = pd.read_csv(os.path.join(NEW, "dep_slot_sensitivity.csv"))
    to = pd.read_csv(os.path.join(OLD, "tlof_sensitivity.csv"))
    tn = pd.read_csv(os.path.join(NEW, "tlof_sensitivity.csv"))
    for d in (so, sn, to, tn):
        d["intr_beyond_600m"] = d.n_intrusions - d.intr_within_600m
    arms = [("150 s", base_o, base_n)] + \
           [(f"{s:g} s", so[so.dep_slot_s == s], sn[sn.dep_slot_s == s]) for s in (90.0, 60.0, 30.0)] + \
           [("TLOF", to, tn)]
    header("V.E Departure procedure (tab:departure)")
    t4 = [("rbs", "served_pct", "served %", "{:.1f}"), ("rbs", "hold_min", "holding", "{:.2f}"),
          ("rbs", "pct_arr_below_reserve", "below reserve %", "{:.2f}"),
          ("rbs", "n_hold_exhausted", "holds to reserve", "{:.1f}"),
          ("rbs", "n_intrusions", "LoS", "{:.1f}"), ("rbs", "intr_beyond_600m", "LoS >600 m", "{:.1f}"),
          ("terminal", "n_intrusions", "LoS", "{:.1f}"), ("scm2", "n_intrusions", "LoS", "{:.1f}"),
          ("terminal", "served_pct", "served %", "{:.1f}"), ("scm2", "served_pct", "served %", "{:.1f}")]
    for cfg in ("direct", "routed"):
        for lab_a, ao, an in arms:
            for s, col, lab, fmt in t4:
                go = ao[(ao.config == cfg) & (ao.strategic == s)]
                gn = an[(an.config == cfg) & (an.strategic == s)]
                row(f"{CFG[cfg]} {lab_a} {LAYER[s]} {lab}", go[col], gn[col], fmt)
    say("")

    # --- V.F ablation (paired differences) ---
    ao = pd.read_csv(os.path.join(OLD, "energy_ablation.csv"))
    an = pd.read_csv(os.path.join(NEW, "energy_ablation.csv"))
    header("V.F Ablation, paired difference arm - aware (tab:ablation, fig:ablation)")
    k = ["config", "rate", "seed"]
    for col, lab, fmt in (("served_pct", "served pp", "{:.2f}"),
                          ("n_hold_exhausted", "holds to reserve", "{:.2f}"),
                          ("pct_arr_below_reserve", "below reserve pp", "{:.2f}"),
                          ("n_intrusions", "LoS", "{:.1f}")):
        for arm in ("blind_seq", "blind_tac", "blind"):
            for cfg in ("direct", "routed"):
                for rate in (90.0, 130.0, 180.0):
                    def diff(d):
                        a = d[d.arm == "aware"].set_index(k)[col]
                        b = d[d.arm == arm].set_index(k)[col]
                        dd = (b - a).reset_index()
                        return dd[(dd.config == cfg) & (dd.rate == rate)][col]
                    row(f"{arm} {CFG[cfg]} {rate:g}/h {lab}", diff(ao), diff(an), fmt)
    for cfg in ("direct", "routed"):
        go = ao[(ao.config == cfg) & (ao.arm == "aware")]
        gn = an[(an.config == cfg) & (an.arm == "aware")]
        row(f"aware {CFG[cfg]} manoeuvre share of flight energy %",
            100 * go.manoeuvre_wh / (go.mean_energy_kwh * 1000.0),
            100 * gn.manoeuvre_wh / (gn.mean_energy_kwh * 1000.0), "{:.3f}")
    say("")


# ---------------------------------------------------------------- 4. claims
def claims():
    say("## 3. Qualitative claims, checked seed by seed (10 seeds)")
    say("")
    n = pd.read_csv(os.path.join(NEW, "scheduler_risk.csv"))
    n["beyond"] = n.n_intrusions - n.intr_within_600m
    w = n.pivot_table(index=["config", "seed"], columns="strategic",
                      values=["served_pct", "n_intrusions", "beyond", "pct_arr_below_reserve",
                              "n_hold_exhausted"])

    def frac(mask, text):
        say(f"- {text}: {int(mask.sum())}/{len(mask)} (config, seed) cases")

    frac((w.served_pct.rbs > w.served_pct.terminal) & (w.served_pct.rbs > w.served_pct.scm2),
         "CD-RBS serves the most")
    frac((w.n_intrusions.rbs > w.n_intrusions.terminal) & (w.n_intrusions.rbs > w.n_intrusions.scm2),
         "CD-RBS has the most LoS")
    frac((w.beyond.rbs > w.beyond.terminal) & (w.beyond.rbs > w.beyond.scm2),
         "CD-RBS has the most LoS beyond 600 m")
    frac((w.pct_arr_below_reserve.rbs >= w.pct_arr_below_reserve.terminal) &
         (w.pct_arr_below_reserve.rbs >= w.pct_arr_below_reserve.scm2),
         "CD-RBS has the highest share of arrivals below reserve")
    for s in ("terminal", "rbs", "scm2"):
        a = w.served_pct[s].xs("direct"); b = w.served_pct[s].xs("routed")
        say(f"- {LAYER[s]} served, structured minus point-to-point: "
            f"mean {np.mean(b - a):+.1f} pp, sign + in {int((b > a).sum())}/10 seeds")
    sw = pd.read_csv(os.path.join(NEW, "vhatt_sweep.csv"))
    sw = sw[sw.strategic == "rbs"].assign(lps=lambda d: d.n_intrusions / d.n_done.clip(lower=1))
    p = sw.pivot_table(index=["rate", "seed"], columns="config", values=["lps", "served_per_hr"])
    for rate in (90.0, 130.0, 180.0):
        g = p.xs(rate)
        say(f"- {rate:g}/h: structured LoS per flight served > point-to-point in "
            f"{int((g.lps.routed > g.lps.direct).sum())}/10 seeds; "
            f"point-to-point throughput > structured in "
            f"{int((g.served_per_hr.direct > g.served_per_hr.routed).sum())}/10 seeds")
    peak = sw[sw.config == "routed"].groupby("rate").served_per_hr.mean()
    say(f"- structured throughput peaks at {peak.idxmax():g}/h "
        f"({peak.max():.0f}/h); 180/h gives {peak.loc[180.0]:.0f}/h")
    say("")
    # departure procedure: monotone?
    base = n
    sn = pd.read_csv(os.path.join(NEW, "dep_slot_sensitivity.csv"))
    tn = pd.read_csv(os.path.join(NEW, "tlof_sensitivity.csv"))
    for cfg in ("direct", "routed"):
        vals = [base[(base.config == cfg) & (base.strategic == "rbs")]]
        vals += [sn[(sn.config == cfg) & (sn.strategic == "rbs") & (sn.dep_slot_s == s)] for s in (90.0, 60.0, 30.0)]
        vals += [tn[(tn.config == cfg) & (tn.strategic == "rbs")]]
        ex = [v.n_hold_exhausted.mean() for v in vals]
        hold = [v.hold_min.mean() for v in vals]
        los = [v.n_intrusions.mean() for v in vals]
        say(f"- {CFG[cfg]} CD-RBS 150/90/60/30/TLOF: holding {' / '.join(f'{x:.2f}' for x in hold)}; "
            f"holds to reserve {' / '.join(f'{x:.1f}' for x in ex)}; LoS {' / '.join(f'{x:.0f}' for x in los)}")
    for d, lab in [(sn[sn.dep_slot_s == s], f"{s:g} s") for s in (90.0, 60.0, 30.0)] + [(tn, "TLOF")]:
        q = d.pivot_table(index=["config", "seed"], columns="strategic", values="served_pct")
        ok = (q.rbs > q.terminal) & (q.rbs > q.scm2)
        say(f"- {lab}: CD-RBS serves the most in {int(ok.sum())}/{len(ok)} cases")
    say("")


def main():
    if not os.path.isdir(NEW):
        sys.exit("no 10-seed folder; run research/sweeps/run_seeds10.sh first")
    merge_sweep()
    say("# Three seeds vs ten seeds (5-7 vs 5-14)")
    say("")
    bad = subset_check()
    numbers()
    claims()
    say("## 4. Summary")
    say("")
    say(f"- seed-subset mismatches: {bad}")
    say(f"- 3-seed means outside the 10-seed 95% CI: {len(FLAGS)}")
    for f in FLAGS:
        say(f"  - {f}")
    open(os.path.join(NEW, "compare_3_vs_10.md"), "w").write("\n".join(OUT_LINES) + "\n")
    print("\nwrote", os.path.relpath(os.path.join(NEW, "compare_3_vs_10.md"), ROOT))


if __name__ == "__main__":
    main()
