#!/bin/zsh
# Rebuild every figure and table of the revised SciTech paper (terminal procedure,
# next-generation battery +30%, RZR-VXV structured variant) into docs/proc/{tikz,tables}/ from the ten-seed study in
# research/sweeps/out/scenario_seeds10_2026-12-05/ (run_scenario_seeds10.sh). The
# reference-model figures in docs/tikz and docs/tables are not touched.
# Steps 1-4 read stored results (seconds); step 5 re-simulates the where/reserve
# figures (120 runs, ~20 min) and is skipped unless WITH_PAIRED=1.
set -eu
cd "$(dirname "$0")/../.."
O=$PWD/${SRC_OUT:-research/sweeps/out/scenario_seeds10_2026-12-07}
P=$PWD/${FIG_OUT:-docs/proc_fix}   # this branch; docs/proc keeps the submitted figures
mkdir -p $P/tikz $P/tables
export RAMSIM_BATTERY_SCALE=${RAMSIM_BATTERY_SCALE:-1.5625} RAMSIM_NET_STR=${RAMSIM_NET_STR:-tn_vhatt_routed_vxv} RAMSIM_RUN=$O
export RAMSIM_TERMINAL_PROC=1 RAMSIM_OUT=$O RAMSIM_TIKZ=$P/tikz RAMSIM_TABLES=$P/tables \
       RAMSIM_T3_TEX=$P/tables/tab_t3_scheduler_risk.tex RAMSIM_SEEDS="5 6 7 8 9 10 11 12 13 14"
PY="uv run python"
# the demand sweep runs one folder per seed; merge them once (as compare_seeds10.py does)
[[ -f $O/vhatt_sweep.csv ]] || ${=PY} -c "import sys; sys.path.insert(0, 'research/sweeps'); import compare_seeds10 as C; C.NEW = '$O'; C.merge_sweep()"
${=PY} research/figures/make_tikz_vhatt_figs.py            # demand, strategic
${=PY} research/sweeps/scheduler_risk.py --table-only       # Table 3 (LoS beyond 4 km)
${=PY} research/sweeps/tlof_sensitivity.py --table-only     # Table 4
${=PY} research/figures/make_tikz_proc_tradeoff.py          # new Fig. 8
${=PY} research/figures/make_tikz_procedure_schematic.py    # new Fig. 6
${=PY} research/figures/make_tikz_network_scenario.py       # Fig. 5 (pairs that receive demand)
${=PY} research/figures/make_tikz_ablation.py               # Fig./Table 2 (ablation; table to $P/tables)
# where / reserve: step 5 of run_scenario_seeds10.sh already wrote them into $O/tikz
[[ "${WITH_PAIRED:-0}" == 1 || ! -d $O/tikz ]] || cp -R $O/tikz/. $P/tikz/
if [[ "${WITH_PAIRED:-0}" == 1 ]]; then                      # where / reserve (0-4 km band)
  S=($=RAMSIM_SEEDS)
  ${=PY} research/figures/make_tikz_paired.py --rate 130 --strategic terminal --seeds $S &
  ${=PY} research/figures/make_tikz_paired.py --rate 130 --strategic scm2 --seeds $S &
  wait
  ${=PY} research/figures/make_tikz_paired.py --rate 130 --seeds $S
fi
cd $P/tikz
for f in fig_procedure fig_proc_tradeoff fig_net_scenario_vxv fig_vhatt_demand \
         fig_vhatt_strategic fig_where_vhatt fig_reserve_port_vhatt fig_energy_ablation; do
  pdflatex -interaction=nonstopmode $f.tex > /dev/null && echo "built $f.pdf"
done
