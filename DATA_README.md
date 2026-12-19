# Data inputs and access

The tables below refer to the original working layout under `STUDY_ROOT`. The release does not include raw imagery, residential boundaries, private GIS projects or credentials. The Zenodo candidate contains derived figure and supplementary tables, not all inputs needed for reruns. Obtain upstream data only under the applicable terms.

## Public sources cited in the manuscript

- ChinaUV++ residential data: https://doi.org/10.57760/sciencedb.28387
- EULUC-China 2.0: https://zenodo.org/records/15180905
- GloPPRUA urban boundaries: https://doi.org/10.17632/ysxsknw2rb.2
- Google Earth Engine catalogue: Sentinel-2 `COPERNICUS/S2_SR`, Landsat 8 `LANDSAT/LC08/C02/T1_L2`, Aqua MODIS `MODIS/061/MYD11A1`, ERA5-Land `ECMWF/ERA5_LAND/DAILY_AGGR`, GHS-POP `JRC/GHSL/P2023A/GHS_POP`, Dynamic World `GOOGLE/DYNAMICWORLD/V1`, VIIRS `NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG`. Access through https://earthengine.google.com/ under the provider's terms.
- City center records were derived from OpenStreetMap place records and manually corrected. https://www.openstreetmap.org/ does not supply the study's exact corrected center table.
- Baidu Maps street-view images in Extended Data Fig. 1a are not included. https://map.baidu.com/ is the source cited in the manuscript. Publication rights require confirmation.

## Script-level inputs

Paths below are relative to the working project unless marked external. Each archived calculation module is invoked by `recompute.py`; its source snapshots may also contain older helper functions. The formal update determines the functions used.

| Script | Inputs and source |
|---|---|
| city_distance_workflow.py | Files/figure2/UV.shp and RQ.shp with sidecars; manually prepared residential geometries. OSM center lookup requires network access. Exact processed boundaries are not supplied. |
| calculate_relative_distance.py | Outputs/city_distance_workflow/01_units_merged.gpkg and 03_city_centers_osm_final.csv; the preceding workflow and manual center corrections. |
| build_figure1b_source_data.py | 01_units_merged.gpkg and Files/UV_surrondings.csv; archived UV and surrounding-area indicators. |
| plot_figure1b_hammer_lollipop.py | Figure1b_plot_data.csv from the preceding script. |
| optimize_2020_daytime_lst.py | Archived scene/date tables, candidate audits, cached summaries and geometry from the original project; bundled national_batch modules and private configuration, Earth Engine and Drive access. This is not the complete full-summer workflow. |
| recompute.py | Deduplicated 08_analysis_distance_gradient_v2_exact_geometry_deduplicated.csv and corrected UV/RQ GHS-POP CSVs under Files/新版人口数据/修正后数据; author-prepared inputs. Invokes the code snapshots below. |
| rerun_figures_2_4_deduplicated.py | Deduplicated master and city metadata passed by recompute.py. |
| make_figure2b.py, make_figure2c.py | City population-weighted greenness table and updated master, passed by recompute.py. |
| make_figure4b.py, make_figure4b_lst_avg.py, make_figure4c.py | Updated master and city metadata passed by recompute.py; the LST-average module supplies shared distance functions. |
| supplement_paired_interval_tests.py | Updated city-by-distance tables passed by recompute.py. |
| calculate_relative_low_greenness_exposure.py | Updated master and city baselines from the formal update. |
| make_population_weighted_joint_exposure.py | Updated master and city references from the formal update. |
| make_figure_b_compound_exposure_dumbbell.py, summarize_city_tier_compound_exposure.py | Joint-exposure outputs from the formal update. |
| city_bin_greenness_gradient_stats.py, analyze_and_plot_city_level_environmental_inequality.py | Updated master and formal city summaries passed by recompute.py. |
| plot_fig2_v9.py | Outputs/Fig2_PlanB/data/plotting and the Taiwan city/county unified panel_a and panel_b CSVs under Outputs/图3昼夜温差与图4白天绿热_2020/台湾市县统一版. |
| prepare_plot_data.py | Full-summer Fig. 3 workbook, formal master CSV, QGIS project and map inputs. The author must supply the project and permitted layers. |
| export_qgis_map.py | Prepared Fig. 3 data/panel_a_map.csv and external QGIS project. Requires QGIS. |
| plot_fig3.py | Fig. 3 data CSVs, map_style.json and assets/新版QGIS地图.pdf from the formal figure workspace. |
| prepare.py | Full-summer joint and severity workbooks, external QGIS project and b.pdf map asset. |
| plot_asymmetric_release.py | Fig. 4 data CSVs and assets/b.pdf; uses the bundled joint-exposure module. |

The separate data candidate contains final figure and supplementary tables. The upstream full-summer workbooks are not included. These are not replacements for the original unit-level inputs. Original access restrictions, including spatial-boundary rights, still apply.

## GEE support modules

- national_lst.py, modis_peak.py and heat_event.py use Earth Engine collections and operator-provided configuration and caches under `STUDY_EXTERNAL_ROOT/national_batch`.
- heat_event_results.py uses the same configuration and archived Drive exports. Configure Google access outside the repository.

## Sensitivity and supplementary scripts

- geometry_audit.py reads the formal master and permitted UV/RQ geometries to create area estimates.
- panel_audit.py uses the area cache, formal master and figure tables to produce area-sensitivity summaries.
- 分析.py reads archived Fig. 4 ranks, city denominators and paired-city summaries for the threshold and severity supplement. Some archived input workbooks are restricted and not bundled.
- 生成工作簿.mjs formats the supplementary analysis workbook using 分析.py. It requires Node.js and an available @oai/artifact-tool runtime. Set ARTIFACT_RUNTIME_ROOT to its runtime directory, FIG4_PYTHON to the Python executable and STUDY_WORKBOOK_OUTPUT to a separate output path. The manuscript SI was formatted manually.

Corrected population CSVs are inputs to recompute.py. Their exact raster extraction and correction jobs are not included.


## Recovered workflows

- ghs_pop_2020.js requires operator-provided UV and RQ GEE assets, GHS-POP 2020 and the administrative calibration regions. It exports FID, pop_raw and pop_sum. Replace only the asset placeholders. The published factor was 1.0311412822; this value has not been revalidated by running the script.
- dual2020_final.py uses STUDY_ROOT, STUDY_EXTERNAL_ROOT, STUDY_EE_CONFIG and STUDY_WORK_DIR. It also needs archived P75 outputs, scene/date metadata, earlier full-summer/P50 candidate exports, population weights and the task database. It uses ERA5 and Landsat through the bundled EE modules. Full-summer and P50 have distinct mode flags. Its recorded extraction uses EE download requests; it does not establish a new Drive export job for every candidate.
- dual_final_bounds.py takes the output JSON path as its first argument. The final extraction expects dual_final_bounds.json under STUDY_WORK_DIR. Geometry inputs remain restricted.
- calculate.py and sensitivity.py use the formal master, selected-day CSVs, ERA5 summaries and archived statistics functions. Their intermediate tables go under STUDY_WORK_DIR/formal.
- prepare_books.py assembles the workbook tables from those intermediates. workbook.mjs formats base workbooks using Node.js and @oai/artifact-tool. large_tables.py inserts the large tables into the final files. Set STUDY_WORK_DIR and STUDY_ROOT to separate writable working copies.
- severity_workbook.py reads the formal Fig. 4 workbook, streams the day/metric_valid ranks and writes 联合环境劣势严重程度.xlsx. Its original output was in the severity experiment directory; that workbook was subsequently used by the formal Fig. 4 release scripts.

Recorded temporary script order was calculate.py for fig3 and fig4, sensitivity.py, prepare_books.py, workbook.mjs for Fig3/Fig4/统计 and large_tables.py for each workbook. The extraction and workbook steps were not run during this update.
