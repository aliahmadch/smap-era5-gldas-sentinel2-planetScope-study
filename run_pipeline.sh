#!/usr/bin/env bash
# Rerun the AquaFuse analysis from the raw files, in the order of the paper.
#   bash run_pipeline.sh            analysis steps and their checks (about 10 to 15 minutes)
#   bash run_pipeline.sh figures    Figs. 2-14 and Supplementary Figs. S1-S4 from the stored inputs
# Set PYTHON to choose the interpreter (default: python). Logs are written to logs/.
set -u
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
mkdir -p logs
export MPLBACKEND=Agg
fail=0
run() {
  local s="$1"; shift
  local log="logs/$(basename "$s" .py).log"
  local t0=$(date +%s)
  if ( cd "$(dirname "$s")" && "$PY" "$(basename "$s")" "$@" ) > "$log" 2>&1; then
    echo "ok    $(( $(date +%s) - t0 ))s  $s"
  else
    echo "FAIL  $(( $(date +%s) - t0 ))s  $s   (see $log)"; fail=1
  fi
}

if [ "${1:-analysis}" = "figures" ]; then
  for f in figures/Fig{2,3,4,5,6,7,8,9,10,11,12,13,14}_*/make_fig*.py; do run "$f"; done
  if [ -d figures/Fig1_study_area/downloads/s2 ] && ls figures/Fig1_study_area/inputs/*_SR_8b_clip_file_format.tif >/dev/null 2>&1; then
    run figures/Fig1_study_area/make_fig1_v2.py
  else
    echo "skip  Fig. 1 needs fetch_fig1_data_v1.py downloads and one licensed PlanetScope scene (see README)"
  fi
  for f in supplement/scripts/make_figS*.py; do run "$f"; done
  exit $fail
fi

# 2  water inputs and master table
run 2_water_inputs/scripts/build_master_v2.py
run 2_water_inputs/scripts/verify_master_v2.py
run 2_water_inputs/master_v3_utc/build_master_v3.py
run 2_water_inputs/master_v3_utc/verify_master_v3.py
# 3, 4  product agreement and dry alarms
run 3_product_agreement/scripts/box4_00_prepare.py
run 3_product_agreement/scripts/rq1_01_error_table.py
run 3_product_agreement/scripts/rq1_02_regime_gap.py
run 3_product_agreement/scripts/verify_box4_steps0_2.py
run 3_product_agreement/scripts/rq1_03_events.py
run 4_dry_alarms/rq2_01_irrigation_timing.py
run 3_product_agreement/scripts/verify_box4_steps3_4.py
run 3_product_agreement/scripts/rq1_04_seasonal_event.py
run 3_product_agreement/scripts/verify_rq1_seasonal_event_v1.py
run 3_product_agreement/scripts/rq1_06_block_robustness.py
run 3_product_agreement/scripts/diag_2023_dryland_trend.py
# 5  field-scale imagery (plot tables from the stored Sentinel-2 and PlanetScope extractions)
run 5_field_imagery/planetscope_extract/ps_02_crosscheck_s2.py
run 5_field_imagery/rq3_table/rq3_01_build_table.py
run 5_field_imagery/rq3_models_v1/rq3_02_models.py
run 5_field_imagery/rq3_optram_v1/rq3_03_optram_edges.py
run 5_field_imagery/rq3_optram_v1/rq3_04_optram_eval.py
run 5_field_imagery/rq3_models_v1/rq3_05_robustness.py
run 5_field_imagery/rq3_models_v1/verify_rq3_models_v1.py
run 5_field_imagery/rq3_models_v1/verify_rq3_robustness_v1.py
run 5_field_imagery/image_sampling_v1/rq3_06_image_sampling.py
run 5_field_imagery/image_sampling_v1/verify_rq3_image_sampling_v1.py
run 5_field_imagery/field_plot_split_v1/rq3_07_field_plot_split.py
run 5_field_imagery/field_plot_split_v1/verify_rq3_field_plot_split_v1.py
run 5_field_imagery/model_drivers_v1/rq3_08_model_drivers.py
run 5_field_imagery/model_drivers_v1/verify_rq3_model_drivers_v1.py
run 5_field_imagery/canopy_sign_v1/rq3_09_canopy_sign.py
run 5_field_imagery/canopy_sign_v1/verify_rq3_canopy_sign_v1.py

echo
grep -l "FAIL" $(find . -name "verify*.csv" -not -path "./logs/*") 2>/dev/null | sed 's/^/check with FAIL rows: /'
exit $fail
