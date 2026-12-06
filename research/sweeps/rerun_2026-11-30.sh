#!/bin/zsh
# Full re-run after three corrections (2026-11-30):
#   1. FATO reservation lifecycle (R1-R5, docs/ASSUMPTIONS.md)
#   2. served = landed at the requested destination
#   3. measured unimpeded leg energy for schedulability and departure charge
# Pre-fix outputs:        research/sweeps/out/snapshot_2026-11-30_pre_fato_fix/
# After 1-2 only (stage A): research/sweeps/out/checkpoint_2026-11-30_pad_fix_old_planning/
# Vehicle calibration figures (make_tikz_power.py) are not re-run: their inputs
# did not change.
set -u
cd "$(dirname "$0")/../.."
L=research/sweeps/out/rerun_logs
stamp() { date "+%H:%M:%S"; }
echo "$(stamp) start  HEAD=$(git rev-parse --short HEAD)" | tee $L/progress.log

# ---- stage 0: leg-energy tables (one aircraft alone per ordered pair) ---------
python research/sweeps/build_leg_energy.py --jobs 10                > $L/leg_energy.log 2>&1
echo "$(stamp) stage 0 done (leg-energy tables)" | tee -a $L/progress.log

# ---- stage A: independent runs, in parallel ------------------------------------
python research/sweeps/vhatt_sweep.py                              > $L/vhatt_sweep.log 2>&1 &
python research/figures/make_tikz_paired.py --rate 130 --strategic terminal > $L/paired_sdr.log 2>&1 &
python research/figures/make_tikz_paired.py --rate 130 --strategic scm2     > $L/paired_ier.log 2>&1 &
python research/sweeps/scheduler_risk.py --jobs 4                  > $L/scheduler_risk.log 2>&1 &
wait
echo "$(stamp) stage A done (sweep, paired SDR/IER, scheduler risk)" | tee -a $L/progress.log

# ---- stage B: ablation (72 runs) and the terminal probe -----------------------
python research/sweeps/energy_ablation.py --jobs 8                 > $L/ablation.log 2>&1 &
python research/sweeps/terminal_probe.py research/sweeps/out/terminal_probe.json > $L/probe.log 2>&1 &
wait
python research/sweeps/energy_plan_vs_flown.py --jobs 10           > $L/plan_vs_flown.log 2>&1
echo "$(stamp) stage B done (ablation, probe, planned vs flown)" | tee -a $L/progress.log

# ---- stage C: CD-RBS paired runs (write both .tex), figures, tables ------------
python research/figures/make_tikz_paired.py --rate 130             > $L/paired_rbs.log 2>&1
python research/figures/make_tikz_vhatt_figs.py                    > $L/fig_vhatt.log 2>&1
python research/figures/make_tikz_ablation.py                      > $L/fig_ablation.log 2>&1
python research/sweeps/scheduler_risk.py --table-only              > $L/table_t3.log 2>&1
python research/figures/make_tikz_networks.py                      > $L/fig_networks.log 2>&1
(cd docs/tikz && for f in fig_vhatt_*.tex fig_where_vhatt.tex fig_reserve_port_vhatt.tex fig_energy_ablation.tex fig_net_tn_vhatt_routed*.tex; do
   pdflatex -interaction=nonstopmode $f > /dev/null 2>&1 || echo "LaTeX failed: $f"; done) >> $L/progress.log
echo "$(stamp) all done" | tee -a $L/progress.log
