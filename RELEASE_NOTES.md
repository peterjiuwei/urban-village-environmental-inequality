# Release limitations and author actions

## Missing or external components

- The final full-summer/P50 Landsat and ERA5 script and bounds generator were recovered from historical command records. Original temporary files are unavailable for byte comparison. The separate P75 support script remains included. The imported `national_lst`, `modis_peak`, `heat_event` and `heat_event_results` source modules are included under workflow/external/national_batch. Their caches, private configuration and original export jobs are not included. The modules use Windows-specific msvcrt locking. Confirm the final job scripts and export configuration before release.
- Exact processed UV/RQ boundaries, map projects, map PDFs, corrected center tables, GEE configuration, task caches and unit-level population/remote-sensing exports are not included. Confirm permission and access routes for each. Spatial boundary redistribution remains unconfirmed.
- Full-summer workbook generation scripts were recovered from historical commands. The persistent severity_workbook.py source is included. Final SI Word formatting remains manual.
- QGIS map export requires a matching installation, project layers and layout. Some map panels use manually prepared vector PDF assets.
- Manual city classification, corrections and manuscript/SI assembly require author-provided records. No automatic reconstruction is claimed.

## Before public release

- Confirm rights for all third-party data, map assets and code. Baidu street-view imagery is excluded. No licence has been selected.
- Confirm the recovered scripts against any retained originals and confirm access to the required caches. The published GHS-POP factor 1.0311412822 is recorded without rerunning its calculation.
- Confirm which derived tables may be distributed and whether fine-scale coordinates require further review.
- Supply missing dependencies or document their restricted-access status. Test only in an isolated working copy after approval.
- Review the package and the hosting metadata before uploading. No upload has occurred.

## Validation performed

Files were inspected statically for personal paths, asset identifiers and credential patterns. Paths in copied scripts were adapted to environment variables. No GEE jobs, statistical analyses or figure scripts were run. The original research files were left untouched. The adapted scripts have not been execution-tested.
- The user-supplied GHS-POP extraction and calibration script is included. Its execution was not repeated and its outputs were not matched to the archived exports in this update.
