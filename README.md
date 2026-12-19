# Urban village environmental inequalities in China

This local release candidate contains the study's archived processing, analysis and figure scripts, adapted for configurable paths. The study compares greenness and land surface temperature in urban villages (UVs) and residential quarters (RQs), using residential population estimates and within-city reference distributions.

## Contents

- `workflow/` retains the original relative layout to preserve script relationships. It is organized by original project location.
- `CODE_MAP.md` maps scripts to workflow stages and manuscript figures.
- `DATA_README.md` lists inputs, provenance and access routes.
- `requirements.txt` lists Python dependencies. QGIS and its Python environment are separate.
- `RELEASE_NOTES.md` records missing components, manual steps and access restrictions.

The associated data are prepared separately in the Zenodo release candidate. No data or code licence is granted by this package. Third-party terms and author approval must be checked before publication.

## Environment

Use a Python environment with the packages in `requirements.txt`. The archived GHS-POP update records Python 3.14.6, NumPy 2.5.1, pandas 3.0.3 and SciPy 1.18.0. Other package versions were not captured. QGIS scripts require the matching QGIS Python environment and its native libraries. The dependency list is not a tested lockfile. The GEE support modules also use Windows-specific msvcrt. The supplementary workbook builder needs Node.js and @oai/artifact-tool in an operator-provided runtime.

Set these environment variables in a separate working environment:

- `STUDY_ROOT` points to a writable working copy of the original project layout, containing the inputs described in DATA_README.md.
- `STUDY_EXTERNAL_ROOT` points to external GIS projects and upstream caches. The recovered full-summer script requires it explicitly.
- `STUDY_EE_CONFIG` is the path to a private configuration file for the P75 extraction script. It must be supplied by the operator and must never be committed. The bundled extraction modules define its required fields.
- `QGIS_PREFIX_PATH` is required by the QGIS map export script.
- `STUDY_WORK_DIR` points to a separate writable workspace for recovered intermediate tables and the bounds cache.

Earth Engine access, project permissions and authentication must be configured separately by the operator. No credentials or project IDs are included. Scripts may write outputs to the working project and some archived routines overwrite their own outputs. Use an isolated copy.

## Intended order

1. Prepare permitted residential inputs and center records. The city-distance workflow creates the merged units; the relative-distance script reads the merged units and center table.
2. Supply the archived remote-sensing and population exports. The P75 extraction support script requires external modules and private configuration. The full-summer extraction code and job configuration are not packaged.
3. The GHS-POP update joins corrected population exports to the deduplicated master and invokes archived calculation functions. Its code snapshots are under `workflow/Outputs/GHSPOP_正式分析更新/code`.
4. Supply the full-summer temperature and severity workbooks. The Fig. 3 and Fig. 4 preparation scripts generate plot inputs from archived tables. Workbook generation scripts are recovered under workflow/recovered/full_summer.
5. Figure scripts use the prepared tables and, for map panels, external GIS assets. Fig. 1b has separate source preparation and plotting scripts. Fig. 2 uses the v9 script. Fig. 3 uses the QGIS export followed by the plot script. Fig. 4 uses the release plotting script.
6. The area sensitivity scripts and supplementary threshold analysis produce supporting tables. The Node workbook builder requires ARTIFACT_RUNTIME_ROOT, FIG4_PYTHON and STUDY_WORKBOOK_OUTPUT. Final SI formatting and submission assembly were manual.

This is a documented archive of identified code, not a verified one-command reproduction. No study scripts were executed while assembling this release.

## Publication status

Review RELEASE_NOTES.md and third-party permissions before making any files public. No uploads have been performed.

## Newly recovered code

See CODE_MAP.md for original locations and provenance. Full-summer extraction and P50 share a script with distinct mode flags. The P75 cache is an input and remains a separate sensitivity scheme. GHS-POP calibration in the supplied JavaScript is computed from census totals and the raster sum. The factor used in the published analysis was 1.0311412822, which has not been recalculated or independently verified here.
