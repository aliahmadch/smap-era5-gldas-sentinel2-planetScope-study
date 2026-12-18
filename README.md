# What neighbours share, and what irrigation adds: soil moisture products and PlanetScope imagery over irrigated potato

Code and data for the article of the same title by Ali Ahmad, Shamas Ur Rehman, Ehtesham Yaseen, Muhammad Saadullah Khan and Aitazaz A. Farooque (submitted to *Remote Sensing of Environment*). The citation will be added here once the article is published.

## The study in brief

One soil moisture product pixel gives every field in it the same value, but irrigation makes one field depart from the weather that its neighbours share. At a potato trial near Cavendish, Prince Edward Island, Canada, two irrigated plots and one rainfed plot lie 35 to 70 m apart inside one cell of SMAP Level-4, ERA5-Land and GLDAS-Noah. AquaSpy probes logged soil moisture from 10 to 60 cm every 15 minutes over three seasons (2023 to 2025), and 47 irrigations were logged in 2024 and 2025. The repository reproduces the three analyses of the paper:

1. **Product agreement.** In which part of the record, the seasonal course or the wetting-drying events, do the products lose agreement over irrigated plots?
2. **Dry alarms.** Do the products signal dryness before logged irrigations more often than chance?
3. **Field-scale imagery.** What do daily PlanetScope (3 m) and Sentinel-2 imagery recover at plot scale, compared with the products and with OPTRAM?

## Repository layout

The folders are numbered in the order the pipeline runs. Each step reads only the folders before it, and every script finds its files from its own location, so the repository runs from wherever it is cloned.

| Folder | Paper section | What it holds |
| --- | --- | --- |
| `0_data_raw/` | 2.1 to 2.3 | Probe records (15 min), trial weather, ETo and irrigation log, plot polygons, probe coordinates |
| `1_products_matched/` | 2.4 | Daily SMAP L4, ERA5-Land and GLDAS-Noah values for the cell containing the probes, matched to the probe days and depths; Google Earth Engine scripts |
| `2_water_inputs/` | 2.3, 3.1 | Master table: products, probes, rain, ETo and irrigation per plot and day. `master_v3_utc/` holds the version used in the paper (logger clock read as UTC) |
| `3_product_agreement/` | 3.1 to 3.3, 4.2 | Agreement metrics with block-bootstrap intervals, seasonal and event decomposition, storms, drying spells and irrigation days |
| `4_dry_alarms/` | 3.4, 4.3 | Dry-alarm timing before the 47 logged irrigations |
| `5_field_imagery/` | 2.5, 3.5, 3.6, 4.4 | Sentinel-2 and PlanetScope plot tables, field-scale models, OPTRAM, image sampling, model drivers and the canopy-sign analysis |
| `figures/` | Figs. 1 to 14 | One folder per figure: the script, the copies of its inputs, the PNG, the caption and a CSV of every plotted value |
| `supplement/` | Supplement | Scripts and inputs of Supplementary Figs. S1 to S4 |

Script names keep the prefixes used during the analysis: `rq1_` scripts belong to product agreement, `rq2_` to dry alarms and `rq3_` to field-scale imagery. Folders named `box4_step*_v3` hold the outputs of the product-agreement and dry-alarm steps under the UTC clock. Each analysis step has a `verify_*.py` script that recomputes its key numbers by a separate route and writes a PASS/FAIL report next to the outputs.

## Quick start

Tested with Python 3.13 on Linux.

```bash
git clone https://github.com/aliahmadch/smap-era5-gldas-sentinel2-planetscope-study.git
cd smap-era5-gldas-sentinel2-planetscope-study
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_pipeline.sh          # analysis steps and their checks
bash run_pipeline.sh figures  # Figs. 2 to 14 and Supplementary Figs. S1 to S4
```

All outputs are already stored in the repository, so any single script can also be run on its own, for example `python 3_product_agreement/scripts/rq1_01_error_table.py`.

## Pipeline

| Order | Script | Main outputs |
| --- | --- | --- |
| 1 | `2_water_inputs/scripts/build_master_v2.py` | Master table with irrigation, ETo and probe flags |
| 2 | `2_water_inputs/master_v3_utc/build_master_v3.py` | `AquaFuse_Master_Matched_v3_2023-2025.csv`, the table used in the paper |
| 3 | `3_product_agreement/scripts/box4_00_prepare.py` | Analysis table, clock checks, rain response by depth, bootstrap block length (`box4_step0_v3/`) |
| 4 | `3_product_agreement/scripts/rq1_01_error_table.py` | Agreement metrics with 95 % intervals (`box4_step1_v3/rq1_error_table_long.csv`) |
| 5 | `3_product_agreement/scripts/rq1_02_regime_gap.py` | Irrigated minus rainfed contrasts, irrigation-day response (`box4_step2_v3/`) |
| 6 | `3_product_agreement/scripts/rq1_03_events.py` | Storms and drying spells (`box4_step3_v3/`) |
| 7 | `4_dry_alarms/rq2_01_irrigation_timing.py` | Dry-alarm timing and chance baseline (`box4_step4_v3/`) |
| 8 | `3_product_agreement/scripts/rq1_04_seasonal_event.py` | Seasonal and event agreement (`rq1_seasonal_event_v1/`) |
| 9 | `3_product_agreement/scripts/rq1_06_block_robustness.py` | Bootstrap block-length sensitivity |
| 10 | `5_field_imagery/rq3_table/rq3_01_build_table.py` | Plot-day tables joining imagery, probes, products and weather |
| 11 | `5_field_imagery/rq3_models_v1/rq3_02_models.py` | Model ladder M0 to M3, leave-one-year-out and leave-one-plot-out |
| 12 | `5_field_imagery/rq3_optram_v1/rq3_03_optram_edges.py`, `rq3_04_optram_eval.py` | OPTRAM trapezoid and scores |
| 13 | `5_field_imagery/rq3_models_v1/rq3_05_robustness.py` | Change check and driest-plot test |
| 14 | `5_field_imagery/image_sampling_v1/rq3_06_image_sampling.py` | Image record and what it samples |
| 15 | `5_field_imagery/field_plot_split_v1/rq3_07_field_plot_split.py` | Field signal and plot departure of the held-out predictions |
| 16 | `5_field_imagery/model_drivers_v1/rq3_08_model_drivers.py` | Reliance, necessity and timing of the model inputs |
| 17 | `5_field_imagery/canopy_sign_v1/rq3_09_canopy_sign.py` | Sign of the greenness-moisture association by season |

Three acquisition steps are included for transparency but are not run by `run_pipeline.sh`, because they need network access, an account or a licence. Their outputs are stored:

* `1_products_matched/*.js` extract the product values in Google Earth Engine (an Earth Engine account and an upload of `0_data_raw/cav2025_wgs84.geojson` as an asset are needed).
* `5_field_imagery/sentinel2_extract/s2_01_extract_plots.py` reads Sentinel-2 L2A from the AWS open-data bucket (slow; it scans all scenes of tile 20TMS from April to October 2023 to 2025). `s2_02_save_chips.py` saved the clear-day chips in `sentinel2_raw/`.
* `5_field_imagery/planet_search/` and `planetscope_extract/ps_01_extract_plots.py` search, order and extract PlanetScope scenes. They need a Planet API key in the environment variable `PL_API_KEY` and a Planet licence. The scene list is in `planet_search/planet_selected_all_seasons_v1.csv`.

## Figures and supplement

| Figure | Script | Inputs from |
| --- | --- | --- |
| Fig. 1 Study site | `figures/Fig1_study_area/make_fig1_v2.py` | Needs downloads and one PlanetScope scene (see below) |
| Fig. 2 Framework | `figures/Fig2_framework/make_fig2_v3.py` | `0_data_raw`, `2_water_inputs`, `5_field_imagery` |
| Fig. 3 Three seasons | `figures/Fig3_three_seasons/make_fig3_v2.py` | `0_data_raw`, `2_water_inputs` |
| Fig. 4 Agreement matrix | `figures/Fig4_agreement_matrix/make_fig4_v1.py` | `3_product_agreement` |
| Fig. 5 Seasonal and event agreement | `figures/Fig5_seasonal_event/make_fig5_v1.py` | `3_product_agreement` |
| Fig. 6 Wetting and drying | `figures/Fig6_wetting_drying/make_fig6_v1.py` | `3_product_agreement` |
| Fig. 7 Irrigation-day response | `figures/Fig7_irrigation_day/make_fig7_v1.py` | `3_product_agreement` |
| Fig. 8 Dry alarms | `figures/Fig8_dry_alarm/make_fig8_v1.py` | `4_dry_alarms` |
| Fig. 9 Image record | `figures/Fig9_image_record/make_fig9_v2.py` | `5_field_imagery` |
| Fig. 10 Model ladder | `figures/Fig10_model_ladder/make_fig10_v1.py` | `5_field_imagery/rq3_models_v1` |
| Fig. 11 Predicted and observed | `figures/Fig11_predicted_observed/make_fig11_v1.py` | `5_field_imagery/field_plot_split_v1` |
| Fig. 12 OPTRAM benchmark | `figures/Fig12_optram_benchmark/make_fig12_v1.py` | `5_field_imagery/rq3_optram_v1`, `rq3_models_v1` |
| Fig. 13 Model drivers | `figures/Fig13_model_drivers/make_fig13_v1.py` | `5_field_imagery/model_drivers_v1` |
| Fig. 14 Canopy sign | `figures/Fig14_canopy_sign/make_fig14_v1.py` | `5_field_imagery/canopy_sign_v1` |

Each figure folder carries copies of its inputs in `inputs/`, so a figure can be redrawn without running the pipeline. The figures were drawn in Times New Roman, which is not distributed here; matplotlib falls back to its default serif font if it is not installed, so text widths can differ slightly from the published figures.

Fig. 1 also uses Sentinel-2, Natural Earth and Esri World Imagery downloads, made by `figures/Fig1_study_area/fetch_fig1_data_v1.py` (Esri imagery may not be redistributed, so it is not stored), and the pixel grid of one PlanetScope scene, which needs a Planet licence.

| Supplement | Script | Stored outputs |
| --- | --- | --- |
| S1, S3 | `3_product_agreement/scripts/box4_00_prepare.py` | `clock_check_harmonics.csv`, `clock_check_irrigation_onset.csv`, `rain_response_by_depth.csv` |
| S2 | `2_water_inputs/master_v3_utc/build_master_v3.py`, `3_product_agreement/scripts/rq1_01_error_table.py` | `clock_variant_difference.csv`, `rq1_error_table_long.csv` |
| S4 | `3_product_agreement/scripts/rq1_06_block_robustness.py` | `box4_block_robustness_v3/` |
| S5 | `3_product_agreement/scripts/rq1_03_events.py` | `rq1_event_comparison.csv` |
| S6, S7 | `5_field_imagery/rq3_models_v1/rq3_02_models.py` | `rq3_model_scores_v1.csv`, `rq3_model_predictions_v1.csv` |
| S8 | `5_field_imagery/rq3_optram_v1/rq3_03_optram_edges.py`, `rq3_04_optram_eval.py` | `optram_edges_v1.json`, `optram_bins_v1.csv`, `optram_scores_v1.csv` |
| S9 | `3_product_agreement/scripts/rq1_02_regime_gap.py` | `rq1_regime_R_difference.csv` |
| S10 | `4_dry_alarms/rq2_01_irrigation_timing.py` | `rq2_irrigation_timing_summary.csv` |
| S11, S12 | `5_field_imagery/rq3_models_v1/rq3_05_robustness.py` | `rq3_robustness_v1.csv` |
| Figs. S1 to S4 | `supplement/scripts/make_figS1_clock_v1.py` to `make_figS4_plot_contrasts_v1.py` | PNG and plotted-values CSV in `supplement/figs/` |

## Reproducibility check

The stored outputs were produced during the analysis. Before release, the whole pipeline was rerun from the raw files in a fresh Python 3.13 environment with the versions in `requirements.txt`. The water-input, product-agreement and dry-alarm steps (pipeline steps 1 to 9) ran without errors, all of their checks passed, and their outputs matched the stored outputs to within about 1e-12, apart from the fitted drying e-folding times (absolute differences up to 0.0009, from the curve-fitting routine). The field-imagery steps and the figure scripts were not rerun for this release; their stored outputs are those reported in the paper.

## Data

Columns and units of the main files are described in [DATA_DICTIONARY.md](DATA_DICTIONARY.md).

| Data | Where | Source and terms |
| --- | --- | --- |
| AquaSpy probe records, 15 min, 2023 to 2025 | `0_data_raw/aquaspy_probe_15min_2023-2025.xlsx` | Field trial records; released here under CC BY 4.0 |
| Daily weather, ETo and irrigation log | `0_data_raw/weather_irrigation_daily_2023-2025.xlsx` | Field trial records; released here under CC BY 4.0 |
| Plot polygons and probe coordinates | `0_data_raw/cav2025_wgs84.geojson`, `0_data_raw/probe_sites.md` | Field trial records; CC BY 4.0 |
| Kensington rain, daily sums | Columns of the master tables | PEI Department of Agriculture, Agricultural Weather Network; Open Government Licence (Canada) |
| SMAP L4 version 8, GLDAS-Noah 2.1 | Columns of the master tables | NASA, via Google Earth Engine; NASA data are free of restrictions |
| ERA5-Land | Columns of the master tables | Contains modified Copernicus Climate Change Service information (2026), via Google Earth Engine |
| Sentinel-2 L2A chips and plot values | `5_field_imagery/sentinel2_raw/`, `sentinel2_extract/` | Contains modified Copernicus Sentinel data (2023 to 2025), from the AWS open-data registry |
| PlanetScope plot-level values | `5_field_imagery/planetscope_extract/ps_plot_daily_v1.csv` and derived tables | Derived from PlanetScope imagery © Planet Labs PBC, Education and Research Program. Only plot means and indices are shared; the scenes are not redistributed |
| Natural Earth admin boundaries | `figures/Fig1_study_area/downloads/ne/` | Natural Earth, public domain |

## Licences

* Code: MIT licence ([LICENSE](LICENSE)).
* Data and figures produced in this study: Creative Commons Attribution 4.0 International ([LICENSE-DATA.md](LICENSE-DATA.md)). Third-party data keep their own terms, listed above.

## Citation

If you use this code or data, please cite the article (reference to follow) and this repository ([CITATION.cff](CITATION.cff)).

## Contact

Ali Ahmad, Faculty of Sustainable Design Engineering, University of Prince Edward Island. Corresponding author: Aitazaz A. Farooque (afarooque@upei.ca). Questions and problems can be raised as GitHub issues.
