"""
tlof_sensitivity.py
===================
Sensitivity of the strategic comparison to the departure procedure (2026-12-01).

Default model: a departure reserves a FATO for one 150 s slot from take-off.
Variant (`ramsim.tlof_variant.TlofNetworkSim`): a departure lifts off from a
TLOF after confirming a FATO is clear, and reserves no FATO; arrivals occupy a
TLOF for 45 s after touchdown. Everything else is unchanged.

Runs the strategic comparison (SDR, CD-RBS, IER x both networks x seeds 5-14
at 130 flights/h) with the variant, using the same per-run metrics as
`scheduler_risk.py`, and compares with the default run's
`research/sweeps/out/scheduler_risk.csv`.

Also runs the intermediate variant (`ramsim.dep_slot_variant`): departures
keep rule R1 but reserve the FATO for a shorter slot (30, 60, 90 s), between
the default 150 s and the TLOF variant's none.

USAGE
    python research/sweeps/tlof_sensitivity.py [--jobs 6] [--rate 130]
    -> research/sweeps/out/tlof_sensitivity.csv
       research/sweeps/out/tlof_sensitivity.md   (variant vs default, mean +- SD)
    python research/sweeps/tlof_sensitivity.py --dep-slots 30 60 90 [--jobs 9]
    -> research/sweeps/out/dep_slot_sensitivity.csv
       research/sweeps/out/dep_slot_sensitivity.md  (150 s default, shorter slots, TLOF)
    python research/sweeps/tlof_sensitivity.py --table-only
    -> docs/tables/tab_t4_departure.tex   (Table T4, tab:departure)
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# RAMSIM_OUT redirects outputs (e.g. the 10-seed study); unset = the default folder.
OUT = os.environ.get("RAMSIM_OUT") or os.path.join(ROOT, "research", "sweeps", "out")

METRICS = [("served_pct", "Served [%]", "{:.1f}"),
           ("ground_delay_min", "Ground delay [min]", "{:.1f}"),
           ("strategic_delay_min", "Strategic delay [min]", "{:.1f}"),
           ("hold_min", "Holding [min/demand flight]", "{:.2f}"),
           ("n_intrusions", "LoS pairs", "{:.0f}"),
           ("pct_arr_below_reserve", "Arrivals below reserve [%]", "{:.1f}"),
           ("n_hold_exhausted", "Reached reserve in holding", "{:.0f}"),
           ("n_fato_priority_overlap", "Priority FATO overlaps", "{:.0f}"),
           ("n_tlof_overlap", "TLOF overlaps", "{:.0f}")]


def one(args, dep_slot=None):
    """scheduler_risk.one with a variant substituted for NetworkSim: the TLOF
    variant, or (dep_slot given) the shorter departure slot."""
    import ramsim.network_sim as ns
    if dep_slot is None:
        from ramsim.tlof_variant import TlofNetworkSim as Base
    else:
        from ramsim.dep_slot_variant import make_dep_slot_sim
        Base = make_dep_slot_sim(dep_slot)
    last = {}

    class Recording(Base):
        def summary(self):
            out = super().summary()
            last.update(out)
            return out

    ns.NetworkSim = Recording                 # scheduler_risk.one imports it at call time
    import scheduler_risk as sr
    row, _, _ = sr.one(args)
    row["variant"] = "tlof_departures" if dep_slot is None else f"dep_slot_{dep_slot:g}s"
    row["dep_slot_s"] = float("nan") if dep_slot is None else float(dep_slot)
    row["n_tlof_overlap"] = last.get("n_tlof_overlap", 0)
    row["n_tlof_movements"] = last.get("n_tlof_movements", 0)
    return row


def compare(var: pd.DataFrame, base: pd.DataFrame) -> str:
    names = {"terminal": "SDR", "rbs": "CD-RBS", "scm2": "IER"}
    lines = [f"# TLOF departure procedure vs default (130 flights/h, seeds {base.seed.min()}-{base.seed.max()})", "",
             "Default: a departure reserves a FATO for 150 s. Variant: it lifts off from",
             "a TLOF after a FATO clear check. Mean +- SD (divisor n) over "
             f"{base.seed.nunique()} demand",
             "realizations; identical demand in both models.", ""]
    for cfg, lab in (("direct", "Point-to-point"), ("routed", "Structured routes")):
        lines += [f"## {lab}", "",
                  "| Measure | " + " | ".join(f"{names[s]} default | {names[s]} TLOF"
                                             for s in ("terminal", "rbs", "scm2")) + " |",
                  "|---|" + "---|" * 6]
        for col, title, fmt in METRICS:
            cells = []
            for s in ("terminal", "rbs", "scm2"):
                for d in (base, var):
                    g = d[(d.config == cfg) & (d.strategic == s)]
                    if col not in g or g.empty:
                        cells.append("n/a")
                        continue
                    v = g[col].astype(float)
                    cells.append(f"{fmt.format(v.mean())} ± {fmt.format(v.std(ddof=0))}")
            lines.append(f"| {title} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def _one_slot(a):
    return one(a[0], a[1])


def compare_slots(var: pd.DataFrame, base: pd.DataFrame, tlof: pd.DataFrame | None) -> str:
    """CD-RBS and SDR across the departure FATO occupancy: 150 s (default),
    the shorter slots, and TLOF departures (no departure FATO reservation)."""
    names = {"terminal": "SDR", "rbs": "CD-RBS", "scm2": "IER"}
    slots = sorted(var.dep_slot_s.unique(), reverse=True)
    arms = [("150 s (default)", base)] + [(f"{s:g} s", var[var.dep_slot_s == s]) for s in slots]
    if tlof is not None:
        arms.append(("TLOF (none)", tlof))
    lines = [f"# Departure FATO occupancy (130 flights/h, seeds {base.seed.min()}-{base.seed.max()})", "",
             "Departure FATO reservation per take-off. 150 s is the default model; the",
             "shorter slots keep every other rule; TLOF = lift-off from a TLOF after a",
             "FATO clear check, no departure FATO reservation. Mean +- SD (divisor n)",
             f"over {base.seed.nunique()} demand realizations; identical demand in every arm.", ""]
    for cfg, lab in (("direct", "Point-to-point"), ("routed", "Structured routes")):
        for s in ("rbs", "terminal", "scm2"):
            lines += [f"## {lab}, {names[s]}", "",
                      "| Measure | " + " | ".join(a for a, _ in arms) + " |",
                      "|---|" + "---|" * len(arms)]
            for col, title, fmt in METRICS:
                if col == "n_tlof_overlap":
                    continue
                cells = []
                for _, d in arms:
                    g = d[(d.config == cfg) & (d.strategic == s)]
                    if col not in g or g.empty:
                        cells.append("n/a")
                        continue
                    v = g[col].astype(float)
                    cells.append(f"{fmt.format(v.mean())} ± {fmt.format(v.std(ddof=0))}")
                lines.append(f"| {title} | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)


def table_t4(tex=None):
    """Table T4 (tab:departure): CD-RBS outcomes and SDR/IER LoS across the
    departure FATO occupancy, both airspace designs."""
    base = pd.read_csv(os.path.join(OUT, "scheduler_risk.csv"))
    slot = pd.read_csv(os.path.join(OUT, "dep_slot_sensitivity.csv"))
    tlof = pd.read_csv(os.path.join(OUT, "tlof_sensitivity.csv"))
    arms = [base] + [slot[slot.dep_slot_s == s] for s in (90.0, 60.0, 30.0)] + [tlof]
    rows = [("rbs", "Served [\\%]", "served_pct", "{:.0f}"),
            ("rbs", "Holding [min/demand flight]", "hold_min", "{:.1f}"),
            ("rbs", "Arrivals below reserve [\\%]", "pct_arr_below_reserve", "{:.1f}"),
            ("rbs", "Holds run to reserve", "n_hold_exhausted", "{:.0f}"),
            ("rbs", "Losses of separation", "n_intrusions", "{:.0f}"),
            ("terminal", "Losses of separation, SDR", "n_intrusions", "{:.0f}"),
            ("scm2", "Losses of separation, IER", "n_intrusions", "{:.0f}")]
    L = [r"% Table T4 -- generated by research/sweeps/tlof_sensitivity.py --table-only; do not edit by hand.",
         f"% Means of {base.seed.nunique()} seeds ({base.seed.min()}-{base.seed.max()}) at 130 offered flights/h over 6 h;",
         "% small type: standard deviation across seeds (divisor n), omitted when it rounds to 0.",
         r"\begin{tabular}{l rrrrr}", r"\toprule",
         r" & \multicolumn{4}{c}{Departure FATO reservation} & TLOF \\",
         r"\cmidrule(lr){2-5}",
         r" & 150\,s & 90\,s & 60\,s & 30\,s & departures \\", r"\midrule"]
    for cfg, lab in (("direct", "Point-to-point"), ("routed", "Structured routes")):
        L.append(r"\multicolumn{6}{l}{\textit{%s}} \\" % lab)
        for s, title, col, fmt in rows:
            if s == "rbs" and title == "Served [\\%]":
                pass
            name = title if s != "rbs" else f"CD-RBS: {title[0].lower() + title[1:]}"
            cells = []
            for d in arms:
                g = d[(d.config == cfg) & (d.strategic == s)][col].astype(float)
                cells.append(__import__("scheduler_risk").pm(fmt.format(g.mean()), fmt.format(g.std(ddof=0))))
            L.append(r"\quad " + name + " & " + " & ".join(cells) + r" \\")
        if cfg == "direct":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    tex = tex or os.path.join(os.environ.get("RAMSIM_TABLES") or os.path.join(ROOT, "docs", "tables"), "tab_t4_departure.tex")
    os.makedirs(os.path.dirname(tex), exist_ok=True)
    open(tex, "w").write("\n".join(L) + "\n")
    print("  wrote", os.path.relpath(tex, ROOT))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--rate", type=float, default=130.0)
    ap.add_argument("--dep-slots", type=float, nargs="*", default=None,
                    help="run the shorter-departure-slot variant at these slots [s]")
    ap.add_argument("--table-only", action="store_true",
                    help="rebuild docs/tables/tab_t4_departure.tex from the CSVs")
    a = ap.parse_args()
    if a.table_only:
        table_t4()
        return
    import scheduler_risk as sr
    jobs = [(n, t, s, seed, a.rate) for n, t in (("tn_vhatt", "direct"), (os.environ.get("RAMSIM_NET_STR", "tn_vhatt_routed"), "routed"))
            for s in sr.STRATS for seed in sr.SEEDS]
    if a.dep_slots:
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(_one_slot, [(j, d) for d in a.dep_slots for j in jobs]))
        var = pd.DataFrame(rows)
        os.makedirs(OUT, exist_ok=True)
        var.to_csv(os.path.join(OUT, "dep_slot_sensitivity.csv"), index=False)
        base = pd.read_csv(os.path.join(OUT, "scheduler_risk.csv"))
        tp = os.path.join(OUT, "tlof_sensitivity.csv")
        tlof = pd.read_csv(tp) if os.path.exists(tp) else None
        md = compare_slots(var, base, tlof)
        open(os.path.join(OUT, "dep_slot_sensitivity.md"), "w").write(md + "\n")
        print(md)
        return
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(one, jobs))
    var = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    var.to_csv(os.path.join(OUT, "tlof_sensitivity.csv"), index=False)
    base = pd.read_csv(os.path.join(OUT, "scheduler_risk.csv"))
    md = compare(var, base)
    open(os.path.join(OUT, "tlof_sensitivity.md"), "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
