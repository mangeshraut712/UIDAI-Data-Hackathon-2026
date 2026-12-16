# Synthetic CLI end-to-end regression

The official `e2e` SDK/runner is pinned to 0.26.1. This Python project uses a tools-only CLI target: no artificial GUI, browser engine, model account, or provider key. Telemetry is disabled by both npm scripts and CI.

Use Node 22.12+ and Python 3.9+ with `pip install -r requirements.txt`, then `npm ci` and `npm run test:tester-army`. `PYTHON` can select the Python executable. The runner writes `.e2e/report.json`.

## Implemented flows

| Flow | Concrete checks |
| --- | --- |
| Analysis → infographic → HTML dashboard | Actual `run_analysis.py` invokes three actual modules; two CSV chunks per group combine into 1,440 rows for each of enrolment, demographic and biometric, 12 state groups survive, every age count sum matches synthetic inputs; one nonempty PNG and a Plotly HTML dashboard are generated; successful exit and 3/3 summary |
| Invalid workspace | Exit 2 with actionable argument validation |
| Empty raw datasets | Exit 1, failed module status, no processed parquet outputs |
| Missing module installation | Isolated copy of actual CLI returns exit 1 and 0/7 summary |

Every fixture and generated output lives in a temporary directory removed on completion. Data is synthetic aggregate counts only, with synthetic district/pincode groups. Original data and generated project assets are never overwritten or logged. No external model calls or feedback submissions occur.

| Full seven-stage pipeline | Advanced statistical/ML, IIT t-SNE/PCA/forecast/Monte Carlo/neural network, premium eight-chart suite and wow-factor suite execute in pipeline order; 13 chart PNGs, exact aggregate totals, successful 7/7 summary |
| Timeout expiry | Controlled slow module fails after 0.3 seconds; PID no longer exists and late output is absent |
| Dashboard interaction | Chromium renders eight generated charts; actual monthly slider and legend toggle update plot state, with no page JavaScript errors |

The browser regression runs Playwright in a subprocess within the official SDK CLI journey. It loads the generated HTML unchanged and serves its Plotly CDN request from the locally installed Python Plotly bundle; all other network requests are blocked. It checks desktop Chromium behavior, not comprehensive visual design across browsers or widths. Install Chromium with `npx playwright install chromium --with-deps` on Linux.

## Fixes and limits

Four module entrypoints used a hardcoded Downloads workspace. They now use the selected working directory. The orchestrator supports `--base-dir PATH` and `--modules NAME ...`, and always launches module code from its own repository. Missing modules now count as failures. Subprocess execution now applies its 600-second timeout while collecting output, rather than waiting indefinitely for a stdout iterator before applying the timeout.

Verified: all seven implemented pipeline stages on synthetic aggregates, 13 chart outputs, infographic/dashboard generation, dashboard slider/legend behavior, CLI failure handling and actual short timeout child cleanup. Original corpus results, scientific validity/model quality, full responsive visual review, animation play/stop controls beyond the tested monthly slider, and remote CI remain unverified. Current scikit-learn 1.7.2 was exercised; the older n_iter fallback was not exercised against an older installation. The synthetic fixture is deliberately large enough for the implemented four-cluster and t-SNE routines.

Full-pipeline execution found and fixed two additional IIT-stage failures: current scikit-learn uses `max_iter` in TSNE (the code selects the supported name for compatibility with its declared older dependency range), and IIT visualizations did not create their output directory before saving the first chart. Official API reference: https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html

Browser verification also reproduced an initial auto-play race: selecting a month while the generated chart auto-played rejected an animation promise. Dashboard timeline generation now sets `auto_play=False`; users control playback through its existing controls, and slider/legend checks pass without JavaScript errors.
