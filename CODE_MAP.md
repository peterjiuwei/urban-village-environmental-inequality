# Workflow and paper mapping

| Code | Stage | Scope |
|---|---|---|
| workflow/Outputs/Fig3_五面板_全夏季正式版/scripts/prepare_plot_data.py | Data preparation | Fig. 3 plot inputs |
| workflow/Outputs/Fig4_联合劣势严重程度_正式版/scripts/prepare.py | Data preparation | Fig. 4 plot inputs |
| workflow/calculate_relative_distance.py | Data preparation | Normalized distance fields |
| workflow/city_distance_workflow.py | Data preparation | Fig. 1 unit merge |
| workflow/配图/1/c/build_figure1b_source_data.py | Data preparation | Fig. 1b source table |
| workflow/Outputs/Fig2_PlanB/plot_fig2_v9.py | Figures | Fig. 2 |
| workflow/Outputs/Fig3_五面板_全夏季正式版/scripts/export_qgis_map.py | Figures | Fig. 3 QGIS map |
| workflow/Outputs/Fig3_五面板_全夏季正式版/scripts/plot_fig3.py | Figures | Fig. 3 |
| workflow/Outputs/Fig4_联合劣势严重程度_正式版/scripts/plot_asymmetric_release.py | Figures | Fig. 4 release |
| workflow/optimize_2020_daytime_lst.py | GEE and sensitivity | 2020 daytime P75 selection and extraction support |
| workflow/Outputs/GHSPOP_正式分析更新/code/analyze_and_plot_city_level_environmental_inequality.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/code/calculate_relative_low_greenness_exposure.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/code/city_bin_greenness_gradient_stats.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/code/fig2b/make_figure2b.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/code/fig2c/make_figure2c.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/code/fig4b/make_figure4b.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/code/fig4b/make_figure4b_lst_avg.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/code/fig4c/make_figure4c.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/code/make_figure_b_compound_exposure_dumbbell.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/code/make_population_weighted_joint_exposure.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/code/rerun_figures_2_4_deduplicated.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/code/summarize_city_tier_compound_exposure.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/code/supplement_paired_interval_tests.py | Population and statistics | Dependency of GHS-POP formal update |
| workflow/Outputs/GHSPOP_正式分析更新/recompute.py | Population and statistics | GHS-POP integration and formal analysis update |
| workflow/配图/1/c/plot_figure1b_hammer_lollipop.py | Figures | Fig. 1b anchored difference |
| workflow/external/national_batch/national_lst.py | GEE support | Imported dependency of P75 extraction support |
| workflow/external/national_batch/modis_peak.py | GEE support | Imported dependency of P75 extraction support |
| workflow/external/national_batch/heat_event.py | GEE support | Imported dependency of P75 extraction support |
| workflow/external/national_batch/heat_event_results.py | GEE support | Imported dependency of P75 extraction support |
| workflow/Outputs/正式住区边界面积质量审计/geometry_audit.py | Sensitivity | Area estimates for Supplementary Table 5 |
| workflow/Outputs/正式住区边界面积质量审计/panel_audit.py | Sensitivity | Area sensitivity summaries for Supplementary Table 5 |
| workflow/Outputs/投稿前最终核查_20261215/分析.py | Supplementary materials | Threshold and paired-city summaries for Supplementary Table 7 and Fig. 1 |
| workflow/Outputs/投稿前最终核查_20261215/生成工作簿.mjs | Supplementary materials | Paired-city and threshold workbook formatting |

## Recovered full-summer and severity workflow

| Release file | Original location | Scope |
|---|---|---|
| workflow/gee/ghs_pop_2020.js | User-provided GEE script in the current request | GHS-POP extraction and calibration |
| workflow/recovered/full_summer/dual2020_final.py | Temporary `$TEMP/lst2020-local-analysis/dual2020_final.py` | Final full-summer and P50 selection and LST extraction |
| workflow/recovered/full_summer/dual_final_bounds.py | Temporary `$TEMP/lst2020-local-analysis/dual_final_bounds.py` | Bounds cache used by final extraction |
| workflow/recovered/full_summer/calculate.py | Temporary `$TEMP/lst2020-local-analysis/formal/calculate.py` | Full-summer Fig. 3 and Fig. 4 statistics |
| workflow/recovered/full_summer/sensitivity.py | Temporary `$TEMP/lst2020-local-analysis/formal/sensitivity.py` | Full-summer, P50, P75 and original-QC sensitivity summaries |
| workflow/recovered/full_summer/prepare_books.py | Temporary `$TEMP/lst2020-local-analysis/formal/prepare_books.py` | Prepare workbook tables |
| workflow/recovered/full_summer/workbook.mjs | Temporary `$TEMP/lst2020-local-analysis/formal/workbook.mjs` | Format workbook tables |
| workflow/recovered/full_summer/large_tables.py | Temporary `$TEMP/lst2020-local-analysis/formal/large_tables.py` | Populate large workbook sheets |
| workflow/recovered/full_summer/run_statistics.py | Outputs/图3昼夜温差与图4白天绿热_2020/run_statistics.py | Statistics functions imported by the workbook workflow |
| workflow/recovered/full_summer/severity_workbook.py | Outputs/Fig4_联合环境劣势严重程度试验/严重程度分析.py | Severity workbook used by Fig. 4d and Supplementary Table 6 |

Temporary scripts were recovered from historical Codex command records and their recorded edits. The original temporary files are unavailable for byte comparison. The persistent source files and the user-supplied GHS-POP script have separate provenance as shown above.
