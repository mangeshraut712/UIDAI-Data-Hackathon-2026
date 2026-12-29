# UIDAI Data Hackathon 2026

**Unlocking societal trends in Aadhaar enrolment and updates**

This project analyses **4.9 million** official Aadhaar enrolment and update transactions (Mar–Dec 2025) to find coverage gaps, centre-capacity strain, and biometric-quality issues UIDAI can act on.

**Live site:** [https://mangeshraut712.github.io/UIDAI-Data-Hackathon-2026/](https://mangeshraut712.github.io/UIDAI-Data-Hackathon-2026/) — charts, interactive dashboard, and the written report.

[![Live site](https://img.shields.io/badge/GitHub%20Pages-live-0f766e.svg)](https://mangeshraut712.github.io/UIDAI-Data-Hackathon-2026/)
[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://python.org)
[![Hackathon](https://img.shields.io/badge/UIDAI-Hackathon%202026-orange.svg)](https://event.data.gov.in)

---

Choose a chart and check the reporting period before comparing regions. Follow the analysis code to see how the records were aggregated.

[Analysis code](src) · [Charts](visualizations) · [Reports](reports)

## Screenshots

Framed captures of the live site (current UI).

<div align="center">

<img src="docs/screenshots/01-home.webp" alt="Hackathon site home: Aadhaar enrolment analysis and coverage-gap findings" width="720" />

<img src="docs/screenshots/02-charts.webp" alt="Chart gallery of fourteen publication figures from the analysis" width="720" />

<img src="docs/screenshots/03-dashboard.webp" alt="Interactive dashboard header with dataset size, pipeline time, and ROI" width="720" />

<img src="docs/screenshots/04-plotly.webp" alt="Plotly temporal chart of daily Aadhaar enrolments over 2025" width="720" />

</div>

---

## 👤 Participant Information

| Field | Value |
|-------|-------|
| **Name** | Mangesh Bharat Raut |
| **Team ID** | UIDAI_4879 |
| **Category** | Students |
| **Email** | mangeshraut71298@gmail.com |
| **Phone** | +91 7276819090 |
| **Location** | Pune, Maharashtra, India |
| **Website** | [Mangesh Raut](https://mangeshraut712.github.io/) |

---

## 📊 Project Overview

This comprehensive analysis of **4.9 million Aadhaar transactions** identifies meaningful patterns, trends, and anomalies to support informed decision-making and system improvements for UIDAI.

### Key Achievements
- ✅ Analyzed **4,938,813 records** across 3 combined datasets
- ✅ Engineered a **high-performance pipeline** executing the full suite in **1.3 minutes**
- ✅ Discovered **7 key insights** with deep statistical validation
- ✅ Applied **ML ensembles** (MLP, Gradient Boosting, Isolation Forest)
- ✅ Conducted **8 rigorous statistical tests** (all p<0.0001)
- ✅ Created **14 publication-quality visualizations** (300 DPI)
- ✅ Developed **8 actionable recommendations** with **149% projected ROI**
- ✅ Built **reproducible delivery framework** with modern Python 3.12+ features

---

## 🔍 Top 7 Insights

1. **Child Enrolment Disparity**: Only 19-29% child enrolment in North-East states vs 65% national average (χ²=913,965, p<0.0001)
2. **Weekend Service Gap**: Saturday sees 62% fewer enrolments = ~270,000/month opportunity
3. **Infrastructure Hotspots**: 15 districts handle 17% of all enrolments (93/day vs 60/day target)
4. **Biometric Quality Issues**: 1.4:1 bio-to-demo update ratio indicates significant rework
5. **Update Activity Anomalies**: Some states show 30x+ update-to-enrolment ratios
6. **Child Transition Burden**: 49% of biometric updates for 5-17 age group
7. **Demand Forecasting**: Identified declining trend with high variance

---

## 🛠️ Technology Stack (2026 Latest)

| Category | Technology | Version |
|----------|------------|---------|
| **Language** | Python | 3.12+ (pattern matching, type hints) |
| **Data Processing** | Pandas / Polars | 2.1.0 / 0.20.0 |
| **ML Framework** | scikit-learn | 1.4.0 |
| **Visualization** | Matplotlib / Plotly | 3.8.0 / 2.27.0 |
| **Statistical** | SciPy / Statsmodels | 1.12.0 / 0.14.0 |
| **Data Storage** | Apache Parquet | Gzip compressed |

---

## 📁 Project Structure

```
UIDAI Data Hackathon 2026/
├── 📄 README.md                          # This file
├── 🐍 run_analysis.py                    # Main execution script
├── 📄 requirements.txt                   # Python dependencies
│
├── 📂 data/
│   ├── raw/                              # Original CSV datasets
│   │   ├── api_data_aadhar_enrolment/    # 3 enrolment chunks
│   │   ├── api_data_aadhar_demographic/  # 5 demographic chunks
│   │   └── api_data_aadhar_biometric/    # 4 biometric chunks
│   └── processed/                        # Cleaned Parquet files
│       ├── enrolment_combined.parquet
│       ├── demographic_combined.parquet
│       └── biometric_combined.parquet
│
├── 📂 src/
│   ├── preprocessing/
│   │   └── data_loader.py                # Data loading & normalization
│   ├── analysis/
│   │   ├── comprehensive_analysis.py     # Main analysis class
│   │   ├── advanced_analytics.py         # ML & forecasting
│   │   └── statistical_validation.py     # Statistical tests
│   └── visualization/
│       ├── premium_visualizations.py     # Chart generation
│       ├── interactive_dashboard.py      # Plotly dashboard
│       └── generate_infographic.py       # Executive summary
│
├── 📂 visualizations/
│   ├── charts/                           # 13 PNG charts (300 DPI)
│   │   ├── 01_temporal_trends.png
│   │   ├── ...
│   │   ├── 09_india_state_analysis.png
│   │   ├── 10_policy_impact_dashboard.png
│   │   ├── 11_tsne_pca_states.png
│   │   ├── 12_prophet_forecast.png
│   │   └── 13_monte_carlo_simulation.png
│   ├── infographics/
│   │   ├── 01_executive_summary.png      # VIP Executive Summary
│   │   └── 02_key_insights.png           # Key Insights
│   └── interactive/
│       └── dashboard.html                # Deployment-ready Plotly dashboard
│
├── 📂 reports/
│   └── report/                           # OFFICIAL SUBMISSION FILES
│       ├── UIDAI Data Hackathon 2026 Report.pdf # Final Report PDF
│       └── Report_Source.tex                    # LaTeX Source
│
├── 📄 SUBMISSION_CHECKLIST.md            # Final verification checklist
└── 📄 README.md                          # Project documentation
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.12 or higher
- pip package manager

Each raw CSV chunk must contain exactly one `date`, `state`, `district`,
`pincode` and each age count required for its dataset. The comprehensive
loader reports the file and repeated fields if a required header occurs
more than once. Extra metadata columns are ignored. Each dataset needs at
least one data row with a usable state across its CSV files. The loader checks the headers of
empty chunks and skips them when combining rows. Recorded zeros count as data. The loader trims leading and trailing whitespace from district names. Districts with the same name in different states remain separate.

The loader checks pincodes as exact nonnegative integers before storing
them as `int32`. Fractional or out-of-range identifiers stop the load
with the source filename instead of being rounded into another group.

For joined DataFrames, `handle_missing_values` fills each column independently
even when labels repeat. Median filling skips nonnumeric columns. Mode filling
leaves columns with no observed values unchanged. If you combine separately
imputed chunks, Parquet export preserves missing counts from all-null chunks
alongside exact half-integer medians from other chunks.

### Installation

```bash
git clone https://github.com/mangeshraut712/UIDAI-Data-Hackathon-2026.git
cd UIDAI-Data-Hackathon-2026

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

The `aggregate_by_time` helper accepts UIDAI day-first dates such as `07-01-2026` alongside ISO timestamps such as `2026-01-07T12:30:00`. Leading zeros are optional for the day and month, so `7-1-2026` also counts toward 7 January.

The requirements include openpyxl for Excel workbooks. Use `save_processed_data(df, "report.xlsx", format="excel")` and `load_data("report.xlsx")` from `src.preprocessing.data_loader` to write and read an XLSX file. Legacy `.xls` files require a separate reader.

By default, `load_data("report.xlsx")` returns the first sheet as a DataFrame.
Use `sheet_name=None` for a dictionary of all sheets or pass a list such as
`sheet_name=["Updates", "Enrolment"]` to read only those sheets in that order.

### Run Analysis

```bash
# Run complete analysis pipeline
python run_analysis.py
```

The analysis summary reports observed daily and state ranges and compares update counts by age. These are descriptive counts. When a total is zero, the corresponding chart panel explains the gap and the report marks shares with a zero denominator as unavailable. The biometric-to-demographic ratio is also unavailable when demographic updates total zero.

### Generate Visualizations

```bash
# Generate charts and visualizations/infographics/02_key_insights.png
python src/visualization/premium_visualizations.py

# Generate visualizations/infographics/01_executive_summary.png for the gallery
python src/visualization/generate_infographic.py

# Generate interactive dashboard
python src/visualization/interactive_dashboard.py
```

Static charts 01, 04, 06, 09 and 12 leave gaps between nonconsecutive observations.
The daily trend breaks at missing calendar dates and keeps recorded zeros visible.
Dashboard state charts use only states observed in their source tables.
The treemap and age sunburst distinguish a recorded total of zero from missing state labels.
The update ranking requires both an enrolment and a demographic record
with positive total enrolments. A recorded zero for updates remains visible.
Correlations use states shared by all three tables.

The dashboard embeds one copy of the Plotly renderer bundled with the installed Python package. The HTML file is larger, but charts work offline and use the same data format as the exporter.

---

## 📊 Datasets

| Dataset | Records | States | Districts | Pincodes | Period |
|---------|---------|--------|-----------|----------|--------|
| **Enrolment** | 1,006,007 | 46 | 984 | 19,462 | Mar-Dec 2025 |
| **Demographic Updates** | 2,071,698 | 55 | 982 | 19,741 | Mar-Dec 2025 |
| **Biometric Updates** | 1,861,108 | 48 | 974 | 19,707 | Mar-Dec 2025 |
| **TOTAL** | **4,938,813** | - | - | - | **10 months** |

The table above is a historical snapshot. The current basic statistics count each observed state and district pair once, excluding missing or whitespace-only labels. These exclusions do not remove enrolments from the overall totals. Districts with the same name in different states count separately.

When no dated enrolment has both a nonblank state and district, anomaly
detection reports that it is unavailable. The remaining analyses continue.
This differs from scoring districts and finding zero anomalies.

The district ranking includes only observed state and district pairs, even
when their recorded total is zero. The pincode summary counts observed
pincodes above the 75th percentile for enrolments and below the 25th
percentile for distinct active dates. Those counts alone cannot establish
whether a permanent centre is needed.

Child enrolment shares and demographic updates per 100 enrolments require positive state enrolment totals. The update ranking also requires a matching state in the update data. If no states qualify, the report marks the ranking unavailable.

---

## 📈 Visualizations

### 1. Temporal Trends
![Temporal Trends](visualizations/charts/01_temporal_trends.png)

### 2. Geographic Analysis
![Geographic Analysis](visualizations/charts/02_geographic_analysis.png)

### 3. Age Demographics
![Age Demographics](visualizations/charts/03_age_demographics.png)

### 4. Unique Insights

Regenerated weekday charts show exact enrolment totals. N/A means no observations for that weekday, while 0 means an observed total of zero.

![Unique Insights](visualizations/charts/04_unique_insights.png)

### 5. State Clustering (ML)

State comparisons exclude states with no enrolments. Chart 05 needs four distinct age profiles. Cluster numbers identify groups within the current fit and have no fixed demographic meaning. Comparing four clusters with silhouette and Calinski–Harabasz scores also requires at least five eligible states.

Chart 11 uses age shares and log enrolment totals. If fewer than two distinct profiles remain, the report explains why it skipped the embedding. Use a fresh output directory to avoid confusing an earlier chart with the current run.

![State Clustering](visualizations/charts/05_state_clustering.png)

### 6. Time Series Forecast
When regenerated, charts 01 and 06 show centered moving averages only for
complete calendar windows. Observations on the same date are summed first.
The 30-day window covers 15 days before the
plotted date through 14 days after it. The advanced forecast returns a
trailing seven-day mean. Missing days leave gaps in these averages, while
recorded zeros count as observations.

When regenerated, chart 06 projects 30 days from the last observed count using the daily slope between the first and last of up to 30 recent observations. It floors projections at zero. The weekly gap compares two weekend days with two days at the weekday average and requires observations for all seven days of the week.

![Time Series Forecast](visualizations/charts/06_time_series_forecast.png)

### 7. Correlation Matrix

Regenerated chart 07 compares states observed in all three source tables.
A missing update record does not imply zero updates. State volume charts
retain observed zeros, while age shares require positive enrolments.

![Correlation Matrix](visualizations/charts/07_advanced_correlation.png)

### 9. India State Analysis

Chart 09 requires a positive enrolment total for regional and age shares.
Regenerated state bars and the age chart show exact enrolment counts,
including for extracts smaller than one million records.

![India State Analysis](visualizations/charts/09_india_state_analysis.png)

### 10. Policy Impact Dashboard
![Policy Impact](visualizations/charts/10_policy_impact_dashboard.png)

### 11. t-SNE Pattern Discovery
![t-SNE](visualizations/charts/11_tsne_pca_states.png)

### 12. Model-Based Forecast
For processed data with multiple timestamps on one date, the daily summary, district activity,
weekday comparisons and chart 12 use calendar-day totals. Missing dates
are excluded. The summary ranks weekdays by mean enrolments per observed
date, including recorded zeros. The report lists tied weekdays together.
The returned `busiest_weekdays` lists all leaders in calendar order, while
`busiest_weekday` keeps the first alphabetically for existing callers.
The peak day is the individual date with
the highest total. With fewer than six observed days the seasonal model can
still draw a forecast, but its validation score and spread are unavailable.

![Forecast](visualizations/charts/12_prophet_forecast.png)

### 13. Monte Carlo Simulation
The simulation uses a private NumPy generator seeded with 42 so repeated runs preserve the caller’s random stream.
The simulation assumes 10% of released infrastructure capacity converts to extra enrolments. It assigns no enrolment gain to biometric rework without a conversion estimate. The central 90% interval spans the 5th to 95th percentiles. The chart below is a historical run.

![Monte Carlo](visualizations/charts/13_monte_carlo_simulation.png)

### Executive Summary Infographic

The executive summary shows exact totals from the current files. Both
infographics mark historical findings and recommendations as original
study material. The ROI estimates also come from that study. When total
enrolments are zero, the age panel displays “No enrolments”.

The summary and Key Insights cards count records, states, distinct state and district pairs, and calendar months across all three datasets. Months without observations are excluded. If no dates are available the month card shows N/A.

![Executive Summary](visualizations/infographics/01_executive_summary.png)

---

## 📊 Statistical Validation

Time-based validation keeps all observations from one calendar date in the
same partition. The feature importance forest retains individual rows.
The neural predictor sums enrolments per state and date before fitting,
so recording the same total in multiple batches does not add training days.

| Test | Statistic | p-value | Result |
|------|-----------|---------|--------|
| Chi-square (Child Disparity) | χ²=913,965 | p<0.0001 | **Significant** |
| Pearson Correlation | r=0.96 | p<0.0001 | **Strong Positive** |
| Spearman Correlation | ρ=0.97 | p<0.0001 | **Significant** |
| K-means Silhouette | 0.48 | N/A | **Good Quality** |
| Cramér's V (Effect Size) | 0.29 | N/A | **Medium Effect** |

---

## 💡 Recommendations

### Immediate Actions (0-3 months)
1. **Weekend Service Pilot** - Launch in 10 metros (+270K enrolments/month)
2. **North-East Mobile Drive** - Deploy 50 mobile units (+50% child coverage)
3. **Infrastructure Expansion** - Establish centers in 15 hotspot districts

### Medium-Term (3-12 months)
4. **Biometric Quality Improvement** - Audit devices (-20% rework)
5. **Proactive Communication** - Auto-SMS for update deadlines
6. **Appointment System** - Pilot in 5 high-volume districts

### Expected Impact
| Initiative | Current | Target | Impact |
|------------|---------|--------|--------|
| Weekend Services | 0 cities | 10 metros | +3.2M/year |
| NE Mobile Drives | 28% | 42% | +50% |
| Infrastructure | 93/day | 60/day | -35% strain |
| Biometric Quality | 1.4:1 | 1.1:1 | -20% rework |

---

## 📝 Hackathon Submission

### Files to Submit
1. **Project Report PDF** - Found in `reports/report/`
2. **Student ID PDF** - Keep this personal document outside the public repository and submit it directly through the official portal.

### Submission Portal
- URL: [https://event.data.gov.in](https://event.data.gov.in/challenge/uidai-data-hackathon-2026/)
- Deadline: **January 20, 2026 11:59 PM**

---

## 🏆 Prize Pool

| Position | Prize |
|----------|-------|
| 🥇 1st Prize | ₹2,00,000 |
| 🥈 2nd Prize | ₹1,50,000 |
| 🥉 3rd Prize | ₹75,000 |
| 4th Prize | ₹50,000 |
| 5th Prize | ₹25,000 |

---

## 📜 License

This project is created for the UIDAI Data Hackathon 2026. All analysis is original and based solely on the official UIDAI datasets provided.

---

## 📞 Contact

**Mangesh Bharat Raut**

- 📧 Email: mangeshraut71298@gmail.com
- 📱 Phone: +91 7276819090
- 🌐 Website: [Mangesh Raut](https://mangeshraut712.github.io/)
- 🆔 Team ID: UIDAI_4879

---

*Last Updated: January 14, 2026*

---

<!-- codex:project-diagram:start -->

## Project Diagram

```mermaid
flowchart LR
    A["Datasets"] --> B["Analysis"]
    B --> C["Dashboards"]
    C --> D["Reports"]
```

_Analysis pipeline from raw data to dashboards and report outputs._

<!-- codex:project-diagram:end -->

## Isolated pipeline regression

Run `npm ci` and `npm run test:tester-army` with Node 22.12+ and Python dependencies from `requirements.txt`. Seven official e2e SDK CLI journeys run the real Python pipeline using disposable synthetic aggregate inputs. See [flow inventory and verification limits](docs/TESTER_ARMY.md).

Select a data workspace explicitly: `python3 run_analysis.py --base-dir /path/to/workspace`. To run only selected stages, append `--modules comprehensive_analysis generate_infographic interactive_dashboard`. Use `--timeout SECONDS` to set a positive per-module deadline (default 600). The default workspace is the current directory. The dashboard links to the workspace’s `index.html` if present. Otherwise, its navigation link jumps to the first chart section.

The `--timeout` option accepts fractional seconds. The deadline must be finite and within the platform’s `threading.TIMEOUT_MAX` limit.

If a requested `comprehensive_analysis` refresh fails, the summary marks downstream stages as `SKIPPED` and the command exits with status 1. To render an existing set of processed tables intentionally, run with `--modules interactive_dashboard` alone.

[Repository guide](REPOSITORY_GUIDE.md) · [Contributing](CONTRIBUTING.md) · [Agent instructions](AGENTS.md)
