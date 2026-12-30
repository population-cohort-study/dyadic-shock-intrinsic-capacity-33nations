# Partner functional decline around spousal health shocks across 33 nations

Analytic harmonization, time-varying propensity-score matching, longitudinal trajectory, survival, random-effects meta-analysis and figure-generation code for:

> **Partner functional decline around spousal health shocks across 33 nations**  
> Lunwei Yang, Shangyi Huang, Yuanliang Li & Xiaoying Zhong*  
> \*Correspondence: `zhongxy119@163.com`

---

## Study overview

This repository implements the multi-cohort dyadic longitudinal pipeline across six harmonized ageing surveys covering **33 countries** (`11,126` primary matched exposed–control partner pairs; `22,252` partnered adults aged `≥50` years at baseline; `93,077` person-visits):

1. **HRS** — Health and Retirement Study (United States, Waves 10–15)
2. **ELSA** — English Longitudinal Study of Ageing (England, Waves 5–10; UK Data Service SN 5050)
3. **SHARE** — Survey of Health, Ageing and Retirement in Europe (28 countries, Waves 4–9; Release 9.0.0)
4. **CHARLS** — China Health and Retirement Longitudinal Study (China, Waves 1–4)
5. **KLoSA** — Korean Longitudinal Study of Aging (South Korea, Waves 3–8)
6. **MHAS** — Mexican Health and Aging Study (Mexico, Waves 3–6)

Key analytic components include:
- **Cross-cohort harmonization & directed spouse linkage** (`src/harmonize.py`, `src/outcomes.py`): five-domain intrinsic capacity (`IC5`, 32 nations, 0–51 points), four-domain functional reserve (`IC4`, 33 nations, 0–27 points), domain-specific scores, cardiometabolic–psychological multimorbidity (`CMPM`, broad and strict definitions) and somatic cardiometabolic multimorbidity (`CMM`).
- **Within-country-wave propensity-score matching & five sensitivity designs** (`src/matching.py`, `src/build_33country_dyadic_panel.py`, `src/dual_analysis.py`): 1:1 nearest-neighbour matching without replacement across distinct couples within `0.20 SD` of the propensity logit (`A_never`, `A_risk_set`, `ADL_stroke_never`, `B_never`, and the post-hoc dual-partner prior-health risk-set design `Dual_risk_strict` with `9,228` pairs).
- **Piecewise longitudinal & relative-wave event-study models** (`src/trajectory.py`): matched-pair clustered ordinary least squares, connected-household clustered variance checks, and Gaussian maximum-likelihood random-intercept models.
- **Incident clinical endpoints, standardized first-interval excess & additive interaction** (`src/survival.py`, `src/complete_record_and_meta.py`, `src/sensitivity.py`): country-stratified Cox proportional-hazards models (lagged `t > 0` and inclusive `t ≥ 0`), discrete-time logistic standardization with matched-pair delta-method 95% confidence intervals, index-wave component-state stratification, modified-Poisson relative excess risk due to interaction (`RERI`, including observed-only missingness checks), observed-vs-missing subgroup decompositions, DerSimonian–Laird / modified Hartung–Knapp random-effects meta-analyses and E-value sensitivity contours.
- **Standalone R replication** (`r/fit_complete_record_and_meta_models.R`): native R verification of complete-record `stats::lm`, `lme4::lmer` (`REML = FALSE`), `survival::coxph` (Breslow and Efron ties) and DerSimonian–Laird / modified Hartung–Knapp pooling.
- **Publication figures & aggregate source data** (`src/generate_figures.py`, `src/figures_geography.py`, `src/figures_effects.py`, `src/source_data.py`): vector `.pdf` and 400-DPI sRGB `.jpg` renders for `Figures 1–5` and `Extended Data Figs. 1–4`, plus the nine-sheet aggregate `Source_Data.xlsx` workbook.

---

## Data access and privacy

No individual-level cohort data are stored in or distributed with this repository (`.gitignore` blocks all raw and cleaned data files). Researchers must obtain authorized access directly from the participating cohort data portals under their respective data-use agreements:

- **HRS**: University of Michigan HRS Data Portal (`https://hrsdata.isr.umich.edu`)
- **ELSA**: UK Data Service, Study Number `5050` (`https://ukdataservice.ac.uk`)
- **SHARE**: SHARE Research Data Center (`https://share-eric.eu`)
- **CHARLS**: Peking University CHARLS Data Portal (`https://charls.pku.edu.cn`)
- **KLoSA**: Korea Employment Information Service Survey Portal (`https://survey.keis.or.kr`)
- **MHAS**: Mexican Health and Aging Study Data Portal (`https://www.mhasweb.org`)
- **Harmonized codebooks**: Gateway to Global Aging Data (`https://g2aging.org`)

After obtaining authorized extracts, place each cohort's wide CSV file and variable dictionary at:

```text
data_raw/
  HRS/extract.csv, column_dictionary.json
  ELSA/extract.csv, column_dictionary.json
  SHARE/extract.csv, column_dictionary.json
  CHARLS/extract.csv, column_dictionary.json
  KLOSA/extract.csv, column_dictionary.json
  MHAS/extract.csv, column_dictionary.json
```

---

## Software requirements

- **Python** `3.12+` (tested on Python `3.12.10`) with packages pinned in `requirements.txt`:
  ```bash
  pip install -r requirements.txt
  ```
- **R** `4.2+` (optional, for running `r/fit_complete_record_and_meta_models.R`) with packages `survival` and `lme4` (`lmerTest` optional).
- **Fonts**: `Arial` (for figure rendering).
- Typical total runtime on a standard desktop workstation (single-threaded linear algebra for deterministic reproducibility): **~3–5 minutes**.

---

## Step-by-step reproduction

Run the following commands from the repository root after placing authorized extracts under `data_raw/`:

```bash
# 1. Harmonize six cohorts, resolve spouse links, and construct matched panels
python src/build_33country_dyadic_panel.py

# 2. Fit primary piecewise trajectories, event studies, survival models, and ESS tables
python src/run_primary_analyses.py

# 3. Fit complete-record models, random-effects meta-analyses, dual-partner matching, and sensitivity checks
python src/complete_record_and_meta.py

# Optional: run native R complete-record and meta-analysis verification
Rscript r/fit_complete_record_and_meta_models.R

# 4. Render Figures 1-5, Extended Data Figs. 1-4, and aggregate Source_Data.xlsx
python src/generate_figures.py
```

---

## Repository structure

```text
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── r/
│   └── fit_complete_record_and_meta_models.R
└── src/
    ├── harmonize.py
    ├── outcomes.py
    ├── matching.py
    ├── build_33country_dyadic_panel.py
    ├── trajectory.py
    ├── survival.py
    ├── run_primary_analyses.py
    ├── dual_analysis.py
    ├── sensitivity.py
    ├── complete_record_and_meta.py
    ├── plot_style.py
    ├── source_data.py
    ├── figures_geography.py
    ├── figures_effects.py
    └── generate_figures.py
```

---

## License

Released under the [MIT License](LICENSE).
