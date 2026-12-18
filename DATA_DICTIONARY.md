# Data dictionary

Dates are UTC calendar days unless stated. Plots (also called treatments): **AquaSpy** and **Water Schedule** are irrigated, **Dryland** is rainfed. Targets: **shallow** is the 10 cm sensor; **profile** is the 10 to 60 cm root zone, the depth-weighted mean of the six sensors (M01/2 + M02 + M03 + M04 + M05 + M06/2) / 5. Water content (VWC, θ) is in m³ m⁻³.

## 0_data_raw

### aquaspy_probe_15min_2023-2025.xlsx

One sheet per season and plot, named `<year> 5A Aqua Spy` (AquaSpy), `<year> 5D Dryland` (Dryland) and `<year> 5W Scheduled` or `Schedualed` (Water Schedule). Sheet names are kept exactly as logged, including trailing spaces, because the scripts read them by name.

| Column | Meaning |
| --- | --- |
| Read Timestamp | Logger time, every 15 min. The analysis reads it as UTC (Supplement S1) |
| MS | Sum of the six moisture readings, as exported by the logger (not used) |
| M01 to M06 | Moisture reading on the AquaSpy scale at 10, 20, 30, 40, 50 and 60 cm. Converted to VWC as θ = 0.157 + 0.00063 M |
| C01 to C06 | Conductivity readings at the same depths, as exported (not used) |
| T01 to T06 | Soil temperature (°C) at the same depths; T01 and T02 are used for the clock check |

### weather_irrigation_daily_2023-2025.xlsx

The trial's weather workbook. `Sheet2` holds daily weather with dates (maximum, minimum and mean temperature in °C, rain in mm and reference evapotranspiration **ETo** in mm); ETo is taken from it. The sheets `2024 Weather data Summerside PE` and `2025 Weather data Summeside PE` hold the irrigation log: `Irrigation Aqua Spy (mm)` and `Irrigation Scheduling (mm)` per day for the AquaSpy and Water Schedule plots. In these two sheets the DATE cells carry the year 2023 by mistake; the scripts use month and day with the sheet's year. There is no irrigation log for 2023. The rain used in the analysis is from the Kensington station (master tables), not from this workbook.

### cav2025_wgs84.geojson, probe_sites.md

Plot polygons (WGS 84) with `id` 1 = AquaSpy, 2 = Water Schedule, 3 = Dryland, and the probe coordinates with the conversion from the AquaSpy scale to VWC.

## 1_products_matched

| File | Content |
| --- | --- |
| `AquaFuse_Master_Matched_2023-2025.csv` | Master table v1: one row per plot, target and probe day, with the probe VWC and the three products from the cell containing the probes, and Kensington rain. Columns are explained under the v3 table below |
| `AquaFuse_ERA5_SMAP_shared_cell_daily_2023-2025.csv` | Daily ERA5-Land layers and SMAP L4 surface and root-zone values of the shared cell, with cell centres and image counts |
| `soil_moisture_depth_matching.csv` | How each probe depth is paired with each product layer, with the layer weights |
| `AquaFuse_grid_support/` | Product cells containing the probes (GeoJSON) and the Earth Engine script that selects them |
| `*.js` | Google Earth Engine scripts used for the extraction |

## 2_water_inputs/master_v3_utc/AquaFuse_Master_Matched_v3_2023-2025.csv

The table used in the paper: 1,784 rows (plot × target × probe day).

| Column | Meaning |
| --- | --- |
| date_utc, year | UTC day and season |
| treatment, treatment_polygon_id | Plot name and polygon id |
| target, aquaspy_depth_cm | shallow (10) or profile (10-60) |
| aquaspy_vwc_m3_m3, aquaspy_reading_count | Daily mean probe VWC and the number of 15 min readings (days with fewer than 76 of 96 are dropped) |
| smap_l4_vwc_m3_m3, smap_l4_image_count | SMAP L4 (v8) surface 0-5 cm or root zone 0-100 cm, daily mean of 3-hourly values |
| era5_land_vwc_m3_m3, era5_land_image_count | ERA5-Land layer 1 (0-7 cm) or the 10-60 cm weighted layers, daily mean of hourly values |
| gldas_noah_v21_vwc_m3_m3, gldas_noah_v21_valid_steps | GLDAS-Noah 2.1, 0-10 cm or the 10-60 cm weighted layers, converted from kg m⁻² to m³ m⁻³ |
| gldas_grid_latitude, gldas_grid_longitude | Centre of the GLDAS cell |
| pei_ag_rain_station_id, kensington_rain_utc_day_mm, kensington_rain_valid_hours | Kensington station id, rain summed to the UTC day, hours with data |
| irrigation_status | Field kept from v1 (unknown throughout); use irrigation_mm and irrigation_log_status |
| all_three_moisture_products_present | yes if all three products have a value |
| irrigation_mm | Logged irrigation (mm). 0 for Dryland; empty for the irrigated plots in 2023 (no log) |
| water_regime | irrigated or rainfed |
| irrigation_log_status | logged, not_irrigated (Dryland) or no_log_2023 |
| eto_mm, eto_source | Daily ETo from the trial weather file; missing_in_source where the file has no value |
| probe_day_completeness, days_since_previous_probe_day | Share of readings present and gap to the previous probe day |
| shallow_rise_flag | Flag for 10 cm rises not explained by rain or irrigation |
| probe_clock | file_clock_is_UTC_no_shift |

`AquaFuse_Master_v3_dropped_rows.csv` lists the plot-days dropped for completeness. `2_water_inputs/AquaFuse_Master_Matched_v2_2023-2025.csv` is the same table with the logger clock shifted by 3 h (sensitivity run, Supplement S2).

## 3_product_agreement

| File | Content |
| --- | --- |
| `box4_step0_v3/box4_analysis_long.csv` | Long analysis table: one row per day, plot, target and product, with the probe (`obs`) and product (`prod`) values, day-to-day changes (`d_`), seasonal anomalies (`a_`) and standardised anomalies (`z_`); `include_main` is False for the 2025 Dryland 10 cm sensor (Supplement S3); `*_alt` columns hold the 20-60 cm alternative for 2025 Dryland |
| `box4_step1_v3/rq1_error_table_long.csv` | Agreement metrics: `view` (value, change, anomaly), `product`, `target`, `scope`, `plot`, `year`, sample size, `metric` (R, bias, RMSE, ubRMSE, SD ratio and others), `estimate` and the 95 % block-bootstrap interval `ci_lo`, `ci_hi` |
| `box4_step2_v3/` | Irrigated minus rainfed differences in R, and the response on irrigation days |
| `box4_step3_v3/` | Storm events, drying spells and their product-probe comparison |
| `rq1_seasonal_event_v1/` | Seasonal and event components of agreement and the event share of variance at 7, 15 and 31 day windows |
| `box4_block_robustness_v3/` | Intervals recomputed with half and double the block length |
| `box4_verify_v3/` | Independent checks (PASS/FAIL) |

## 4_dry_alarms/box4_step4_v3

| File | Content |
| --- | --- |
| `rq2_daily_relative_dryness.csv` | Daily percentile of each source within its plot-season |
| `rq2_irrigation_events_alarm.csv` | For each logged irrigation, source, threshold (20th, 30th, 40th percentile) and target: percentile on the day before, `hit`, lead or late days and `outcome` (hit, late or miss) |
| `rq2_irrigation_timing_summary.csv` | Shares of hits, late alarms and misses, with the chance expectation |
| `rq2_dry_period_agreement.csv` | Agreement of product and probe dry periods |

## 5_field_imagery

| File | Content |
| --- | --- |
| `sentinel2_extract/s2_plot_daily_v1.csv` | One row per clear Sentinel-2 date and plot: area-weighted surface reflectance of bands B02 to B12 and indices (NDVI, NDRE, NDMI, NDWI, MSI, NMDI, EVI2, SAVI, STR); `*_px50` use only pixels at least half inside the plot |
| `sentinel2_raw/` | Clear-day Sentinel-2 L2A chips (10 m and 20 m bands) around the site |
| `planetscope_extract/ps_plot_daily_v1.csv` | One row per PlanetScope image and plot: scene id and metadata, number of 3 m pixels at least half inside the plot and how many were usable (UDM2), mean surface reflectance of the eight bands, and means and SDs of NDVI, NDRE, GNDVI, NDWI, EVI2 and SAVI |
| `planet_search/` | Scene search, coverage and order lists; `planet_selected_all_seasons_v1.csv` is the list of the 89 images used |
| `rq3_table/rq3_ps_plot_day_v1.csv` | Modelling table: PlanetScope (`ps_`) plot values joined with probes (`probe_`, `probe_anom_` = value minus the plot-season mean), products, rain (day, 3 and 7 day sums), ETo, irrigation and the nearest Sentinel-2 date within ±1 day (`s2_`) |
| `rq3_table/rq3_s2_plot_day_v1.csv` | The same for in-season Sentinel-2 plot-days |
| `rq3_models_v1/rq3_model_scores_v1.csv` | Held-out scores of each model (`model`: M0 seasonality, M1 products and weather, M2 with PlanetScope, M3 with Sentinel-2 SWIR), cross-validation (`cv`: LOYO or LOPO), subset, R and RMSE with 95 % date-cluster bootstrap intervals, and R per season |
| `rq3_models_v1/rq3_model_predictions_v1.csv` | Held-out predictions per plot-day |
| `rq3_optram_v1/` | OPTRAM edge parameters (`optram_edges_v1.json`), STR-NDVI bins and scores |
| `image_sampling_v1/`, `field_plot_split_v1/`, `model_drivers_v1/`, `canopy_sign_v1/` | Outputs of the diagnostics in Sections 4.4.1 and 4.4.4, each with its check |

## figures and supplement

Each figure folder holds `*_plotted_values.csv`, a long table of every value drawn (panel, series, x, y and source file), and `*_caption.txt`.
