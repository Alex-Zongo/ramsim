#!/bin/zsh
# PAPER CONFIGURATION. 2026-12-07 (branch fix/thrust-reserve): consistent
# earth-axis trim, reserve = 20 min of cruise at battery power ABOVE the 0.10
# floor, pack power held at the calibrated value, and the battery scenario at
# 450 Wh/kg cell level (RAMSIM_BATTERY_SCALE=1.5625, same pack and vehicle mass).
# Override with RAMSIM_BATTERY_SCALE / PROC_OUT.
# Previous configuration (2026-12-05): ten-seed re-run of every Section V experiment
# with the terminal procedure v2 (+ behind-the-pad departure fix), the
# next-generation battery scenario (RAMSIM_BATTERY_SCALE=1.30: +30% pack energy at
# unchanged mass) and the RZR-VXV structured variant (RAMSIM_NET_STR).
# Derived from run_proc_seeds10.sh (branch terminal-procedures, 2026-12-04). Same steps as run_seeds10.sh, with
# RAMSIM_TERMINAL_PROC=1 (SimParams.terminal_procedure on, procedure leg-energy
# tables). Everything goes to $PROC_OUT; nothing in docs/ is written (Table T3
# is redirected with RAMSIM_T3_TEX). Step 0 re-runs the baseline strategic
# comparison so it carries the 4 km (IAF) LoS radius too.
set -u
cd "$(dirname "$0")/../.."
O=${PROC_OUT:-research/sweeps/out/scenario_seeds10_2026-12-07}
L=$O/logs
mkdir -p $L $O/tikz $O/baseline
export RAMSIM_SEEDS="5 6 7 8 9 10 11 12 13 14"
export RAMSIM_BATTERY_SCALE=${RAMSIM_BATTERY_SCALE:-1.5625} RAMSIM_NET_STR=tn_vhatt_routed_vxv
B=_b$(python3 -c "print(int(round(100*$RAMSIM_BATTERY_SCALE)))")
PY="uv run python"
stamp() { date "+%H:%M:%S"; }
echo "$(stamp) start  HEAD=$(git rev-parse --short HEAD) (+ uncommitted)  seeds=$RAMSIM_SEEDS" | tee $L/progress.log

# ---- -1: leg-energy tables for this battery and network, if missing ------------
for k in tn_vhatt $RAMSIM_NET_STR; do
  [[ -f src/ramsim/data/leg_energy/${k}${B}.json ]] || RAMSIM_TERMINAL_PROC=0 uv run python research/sweeps/build_leg_energy.py $k --jobs 10 > $L/le_${k}.log 2>&1
  [[ -f src/ramsim/data/leg_energy/${k}_proc${B}.json ]] || RAMSIM_TERMINAL_PROC=1 uv run python research/sweeps/build_leg_energy.py $k --jobs 10 > $L/le_${k}_proc.log 2>&1
done
echo "$(stamp) -1 done (leg-energy tables)" | tee -a $L/progress.log

# ---- 0: baseline strategic comparison, for the 4 km column --------------------
RAMSIM_TERMINAL_PROC=0 RAMSIM_OUT=$PWD/$O/baseline RAMSIM_T3_TEX=$PWD/$O/baseline/tab_t3_scheduler_risk.tex \
  ${=PY} research/sweeps/scheduler_risk.py --jobs 10 > $L/baseline_scheduler_risk.log 2>&1
echo "$(stamp) 0 done (baseline strategic comparison, 60 runs)" | tee -a $L/progress.log

export RAMSIM_TERMINAL_PROC=1
export RAMSIM_OUT=$PWD/$O
export RAMSIM_TIKZ=$PWD/$O/tikz
export RAMSIM_T3_TEX=$PWD/$O/tab_t3_scheduler_risk_proc.tex

# ---- 1: demand sweep, one process per seed ------------------------------------
for s in ${=RAMSIM_SEEDS}; do
  mkdir -p $O/sweep_seed$s
  RAMSIM_SEEDS=$s RAMSIM_OUT=$PWD/$O/sweep_seed$s \
    ${=PY} research/sweeps/vhatt_sweep.py > $L/sweep_seed$s.log 2>&1 &
done
wait
echo "$(stamp) 1 done (demand sweep)" | tee -a $L/progress.log

# ---- 1b: reference demand sweep (no terminal procedure; Fig. 9 text quotes its peaks)
for s in ${=RAMSIM_SEEDS}; do
  mkdir -p $O/baseline/sweep_seed$s
  RAMSIM_TERMINAL_PROC=0 RAMSIM_SEEDS=$s RAMSIM_OUT=$PWD/$O/baseline/sweep_seed$s RAMSIM_TIKZ=$PWD/$O/baseline/sweep_seed$s \
    ${=PY} research/sweeps/vhatt_sweep.py > $O/baseline/sweep_seed$s.log 2>&1 &
done
wait
echo "$(stamp) 1b done (reference demand sweep)" | tee -a $L/progress.log

# ---- 2: strategic comparison (T3) ---------------------------------------------
${=PY} research/sweeps/scheduler_risk.py --jobs 10 > $L/scheduler_risk.log 2>&1
echo "$(stamp) 2 done (strategic comparison, 60 runs)" | tee -a $L/progress.log

# ---- 3: departure procedure (T4) ----------------------------------------------
${=PY} research/sweeps/tlof_sensitivity.py --jobs 10 > $L/tlof.log 2>&1
${=PY} research/sweeps/tlof_sensitivity.py --jobs 10 --dep-slots 90 60 30 > $L/dep_slot.log 2>&1
echo "$(stamp) 3 done (departure procedure, 240 runs)" | tee -a $L/progress.log

# ---- 4: energy ablation -------------------------------------------------------
${=PY} research/sweeps/energy_ablation.py --jobs 10 > $L/ablation.log 2>&1
echo "$(stamp) 4 done (ablation, 240 runs)" | tee -a $L/progress.log

# ---- 5: where / reserve figures and planned vs flown --------------------------
${=PY} research/figures/make_tikz_paired.py --rate 130 --strategic terminal --seeds ${=RAMSIM_SEEDS} > $L/paired_sdr.log 2>&1 &
${=PY} research/figures/make_tikz_paired.py --rate 130 --strategic scm2 --seeds ${=RAMSIM_SEEDS}     > $L/paired_ier.log 2>&1 &
${=PY} research/sweeps/energy_plan_vs_flown.py --jobs 6 > $L/plan_vs_flown.log 2>&1 &
wait
${=PY} research/figures/make_tikz_paired.py --rate 130 --seeds ${=RAMSIM_SEEDS} > $L/paired_rbs.log 2>&1
echo "$(stamp) 5 done (where/reserve, planned vs flown)" | tee -a $L/progress.log
echo "$(stamp) ALL DONE" | tee -a $L/progress.log
