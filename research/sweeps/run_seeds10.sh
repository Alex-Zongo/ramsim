#!/bin/zsh
# Ten-seed re-run of every experiment reported in Section V (2026-12-01).
# Seeds 5-14: the paper's seeds 5-7 are a subset, so those runs must reproduce
# research/sweeps/out/ exactly (a check that the two studies are comparable).
# Writes to $SEEDS10_OUT (default research/sweeps/out/seeds10_2026-12-01/).
# Exception: scheduler_risk.py also rewrites docs/tables/tab_t3_scheduler_risk.tex
# at the end of its run. Nothing else in docs/ is touched.
# 2026-12-03: re-run with SEEDS10_OUT=research/sweeps/out/seeds10_checkfix_2026-12-03
# after the maneuver-reserve-check fix (NetworkSim._finish_soc).
set -u
cd "$(dirname "$0")/../.."
O=${SEEDS10_OUT:-research/sweeps/out/seeds10_2026-12-01}
L=$O/logs
mkdir -p $L $O/tikz
export RAMSIM_SEEDS="5 6 7 8 9 10 11 12 13 14"
export RAMSIM_OUT=$PWD/$O
export RAMSIM_TIKZ=$PWD/$O/tikz
stamp() { date "+%H:%M:%S"; }
echo "$(stamp) start  HEAD=$(git rev-parse --short HEAD)  seeds=$RAMSIM_SEEDS" | tee $L/progress.log

# ---- 1: demand sweep, one process per seed (the script itself is serial) -------
for s in ${=RAMSIM_SEEDS}; do
  mkdir -p $O/sweep_seed$s
  RAMSIM_SEEDS=$s RAMSIM_OUT=$PWD/$O/sweep_seed$s \
    python research/sweeps/vhatt_sweep.py > $L/sweep_seed$s.log 2>&1 &
done
wait
echo "$(stamp) 1 done (demand sweep, 200 runs)" | tee -a $L/progress.log

# ---- 2: strategic comparison (T3) ------------------------------------------------
python research/sweeps/scheduler_risk.py --jobs 10 > $L/scheduler_risk.log 2>&1
echo "$(stamp) 2 done (strategic comparison, 60 runs)" | tee -a $L/progress.log

# ---- 3: departure procedure (T4): TLOF, then 90/60/30 s --------------------------
python research/sweeps/tlof_sensitivity.py --jobs 10 > $L/tlof.log 2>&1
python research/sweeps/tlof_sensitivity.py --jobs 10 --dep-slots 90 60 30 > $L/dep_slot.log 2>&1
echo "$(stamp) 3 done (departure procedure, 240 runs)" | tee -a $L/progress.log

# ---- 4: energy ablation (T2, fig:ablation) ---------------------------------------
python research/sweeps/energy_ablation.py --jobs 10 > $L/ablation.log 2>&1
echo "$(stamp) 4 done (ablation, 240 runs)" | tee -a $L/progress.log

# ---- 5: where / reserve figures (3 layers) and planned vs flown ------------------
python research/figures/make_tikz_paired.py --rate 130 --strategic terminal --seeds ${=RAMSIM_SEEDS} > $L/paired_sdr.log 2>&1 &
python research/figures/make_tikz_paired.py --rate 130 --strategic scm2 --seeds ${=RAMSIM_SEEDS}     > $L/paired_ier.log 2>&1 &
python research/figures/make_tikz_paired.py --rate 130 --seeds ${=RAMSIM_SEEDS}                      > $L/paired_rbs.log 2>&1 &
python research/sweeps/energy_plan_vs_flown.py --jobs 8 > $L/plan_vs_flown.log 2>&1 &
wait
echo "$(stamp) 5 done (where/reserve 120 runs, planned vs flown 40 runs)" | tee -a $L/progress.log
echo "$(stamp) ALL DONE" | tee -a $L/progress.log
