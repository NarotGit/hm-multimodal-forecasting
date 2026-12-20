# Decision Log

Status values: **provisional** (may change with evidence) or **final**.

## D-001: Repository location and Git workflow (final)
- Repository: `C:\Users\Narot\Documents\GitHub\hm-multimodal-forecasting`, remote on GitHub, default branch `main`.
- Raw H&M CSVs are stored **outside** the repository for now. Whether to copy them into `data/raw/` or reference the external folder via config is decided in Stage 2.
- `.gitignore` blocks `articles.csv`, `customers.csv`, `transactions_train.csv` anywhere in the repo. Any committed test sample must use a different name or format.
- Consequence: raw data and generated artifacts can never be committed by accident.

## D-002: Python version and dependency policy (provisional)
- **Python 3.12** (supported range in `pyproject.toml`: `>=3.12,<3.14`).
- Evidence: PyPI metadata checked on 2026-11-01. NumPy 2.5 requires `>=3.12`; Polars, PyArrow, PyTorch, Streamlit, scikit-learn and the other planned packages all declare support for 3.12. PyPI metadata does not prove that Windows wheels install cleanly; that is verified by the install in Step 2.
- Alternatives: 3.13 (works with everything listed, but newer and less proven for deep-learning wheels); 3.11 (excluded by NumPy 2.5).
- **Core dependencies only at this stage:** numpy, polars, pyarrow, pyyaml (+ pytest for development). Each has a lower bound at the version checked and an upper bound at the next major version.
- PyTorch, sentence-transformers, MLflow, Streamlit and Plotly are deliberately **not** installed yet. They are added in the stage that first needs them, with a compatibility check at that time (PyTorch especially: CPU vs CUDA wheels depend on the user's hardware).
- `requirements-lock.txt` records the exact versions that were actually installed and tested on the user's Windows machine.
- Consequence: a small, fast, low-risk environment now; the dependency set grows only with justification.
- Update (2026-12-20): torch, matplotlib and sentence-transformers were added in Stage 6, see D-025.

## D-003: Compute budget (provisional)
- The development machine has no NVIDIA GPU or other GPU, so neural training starts on **CPU only**.
- Plan: benchmark a small model and the embedding job on CPU before deciding whether external compute is needed. No external compute is committed to.
- Evidence so far (2026-11-10): profiling all 31.8 M transaction rows took 17.3 s, 3.6 s and 1.8 s for the three lazy scans on this machine; the heaviest scan peaked at about 7.3 GB, the simple per-date and per-article aggregations at about 1.3 GB and 0.9 GB. Data preparation is therefore feasible on this CPU machine. Neural training and embedding speed are still unmeasured.
- Revisit at Stage 6 (text embeddings) and Stage 9 (neural training) using measured runtime and memory.

## D-004: Raw-data location via git-ignored local config (final)
- The path to the raw CSVs is stored in `configs/local.yaml` (git-ignored; template in `configs/local.example.yaml`), not in code or committed config.
- Expected file and column specification is version-controlled in `configs/data.yaml`. It records what we expect from the Kaggle description; it is not evidence about the real files until the inventory is run.
- Validation policy (Stage 2): ERROR blocks later stages (required file missing/empty/unreadable, required column missing, duplicate headers); WARNING is reported but does not block (optional file missing, extra columns, implausible file size).
- Consequence: the repo is portable across machines and never contains absolute paths or raw data.

## D-005: Profile tables as text first (final)
- `articles.csv` is profiled with every column read as text (no schema inference), so nothing is coerced before we have measured how many values would fail integer conversion or lose information (for example leading zeros).
- Severity policy for the articles profile: key missing/non-integer/duplicate = ERROR (blocks later stages); leading-zero key, non-integer values in other integer columns, non-one-to-one code/name pairs and fully duplicated rows = WARNING; missing-value rates, whitespace and text-length statistics = INFO (they describe the data and are handled by later explicit rules).
- Consequence: dtype choices for the canonical dataset (Stage 4) will be based on measured evidence, not assumed.

## D-006: article_id is a 10-character text key; join by exact string equality (final)
- Evidence (2026-11-10): in both `articles.csv` and `transactions_train.csv` every `article_id` is a 10-character zero-padded digit string (articles: 105,542 of 105,542; transactions: 31,788,324 of 31,788,324 rows, all with a leading zero). 0 transaction rows lack a match in articles by exact comparison.
- Rule: keep `article_id` as text (Utf8) in every table and join by exact equality. Never cast to an integer, which would drop the leading zero.
- The zero-padding check in the transactions profile and `article_id_width` in `configs/data.yaml` remain as a safeguard but are not needed for the current files.
- Alternatives considered: converting to integer on both sides (rejected: needless information loss and a risk of mismatches); zero-padding transactions (not needed: already padded).

## D-007: Validation gate policy (final)
- One command, `python -m hm_forecast.data.validate`, runs the inventory, articles profile and transactions profile and writes `artifacts/validation/validation_summary.json`.
- If the inventory has blocking errors the remaining stages are skipped; otherwise every stage runs so all problems are visible at once.
- Exit codes: 0 passed, 1 blocking data errors, 2 a stage could not run. Only reports written by the current run are read.
- Trial runs (`--n-rows`) are not available in the gate: a gate validates the whole file. `--skip-transactions` exists for quick checks and is recorded in the summary as `full_validation: false`.
- The summary records file sizes and modification times, optional SHA-256 hashes (`--sha256`, slow for the 3.5 GB file) and the Git commit, so a validation result can be tied to exact data and code.
- Consequence: later stages (starting with Stage 4) call this gate before any expensive processing.

## D-008: Eligibility rule: at least one sale in the previous 28 days (provisional)
- **Rule.** At forecast origin `t`, an article is eligible if it has at least one purchase-event row dated `t-27 .. t` (the last 28 days, including `t`). There is **no minimum-history requirement**, so a newly launched article becomes eligible after its first sale. Eligibility uses only rows dated `t` or earlier. Approved 2026-11-27.
- **Evidence** (Stage 3, Steps 2 and 3; 24 origins every 28 days, 7-day target window, details in `docs/EDA_FINDINGS.md`):
  - Gaps between sales: median 2 days, p90 14 days; gaps of 28 days or more are 4.7% of gaps but hold 47.3% of all gap days. A 28-day silence is therefore well beyond ordinary quiet spells.
  - Compared with no rule at all (70,763 known articles, 97.9% of window events): 30,492 eligible articles (47.3%), 97.3% of events covered (min 94.4%, max 98.5%), 62.3% of eligible articles sell in the window (31.3% without a rule), 31.6% of eligible article-days have a record (15.3%).
  - Any minimum-history rule is expensive in events: at least 7 days of history covers 93.1% of events, at least 28 days only 79.7%; the cost varies between about 10 and 28 points across origins, so it is a property of the data and not an artifact of the data start. It would also remove the short-history articles that RQ3 studies.
  - 28 days equals the longest planned lag window (Stage 5).
- **Alternatives considered:** every known article (rejected: 85% of article-days empty, 69% of the known articles do not sell in the window); sold in the last 14 or 7 days (higher share of eligible articles that sell, but 0.6 and 1.8 further points of coverage lost); sold in the last 56 days (keeps 56% of known articles, 0.3 points more coverage, emptier target); minimum-history rules (rejected, see above).
- **Known limits (to state in the dissertation):**
  1. The forecast population is *recently active* articles. Results do not describe the whole catalogue.
  2. Articles with no sale before the origin (2.1% of window events, max 4.4%) and articles returning after a silence longer than 28 days are not covered until they sell again.
  3. Conditioning on a recent sale makes the target less empty than for an arbitrary article; the rule is therefore applied identically to every model, and results are also reported by activity group.
  4. The eligible set changes from origin to origin.
- **Robustness plan:** repeat the final evaluation with the 14-day and 56-day rules (Stage 10) and report whether conclusions change. Status stays provisional until then.

## D-009: Representation of missing article-days (final)
- **Target.** For an eligible article, a day in the target window with no purchase row has a target of **0 recorded purchase events**. This is a count of recorded rows, not zero demand: the data contains no inventory information.
- **Before the first sale.** Days before an article's first sale in the data are **blank/masked, not zero** (an "observed" mask is provided to the model).
- **After the first sale.** Days with no purchase record are **0 recorded events**.
- **No filling beyond the data.** Nothing is filled before the first date or after the last date (2020-09-22), and no rows are invented for articles outside the eligible set.
- **Additional feature.** The number of days since the article's last sale is an input feature, so the model can distinguish a short quiet spell from a long silence.
- **Articles first seen in the first 28 days of the data** (32,321 articles) have an unknown true launch date; their "days since first sale" is flagged as unknown/censored rather than treated as a real age.
- **Rejected:** zero-filling the whole article x day grid (90.3% of cells would be zeros and would claim zero demand everywhere); zero-filling between an article's first and last sale (uses the last sale date, which is not known at the forecast origin, so it leaks the future).
- Evidence: Step 1 (9.7% of the full grid and 29.4% of within-span cells have a record) and Step 2 (long silences hold most missing days).
- Approved 2026-11-27 with the clarifications above.

## D-010: Prediction target and probabilistic output (target final; output formulation decided 2026-12-01; head choice in Stage 9)
- **Target (approved 2026-11-27):** the primary target is the **daily purchase-event count per `article_id`**, forecast for horizon steps 1 to 7 from each origin, for eligible articles (D-008) with missing days as in D-009. A 14-day horizon is considered only after the core workflow is validated. Alternatives not adopted for now: weekly totals and product-code level (daily quantiles cannot be added into weekly quantiles, so a weekly target needs its own model head).
- **Output formulation (decided 2026-12-01, option C):** full prediction intervals, obtained from two heads compared on identical inputs.
  1. **Primary: dense quantile grid of 19 levels**, 0.05, 0.10, ..., 0.95, trained with pinball loss. Forecasts are non-negative and non-crossing (monotone construction, details in Stage 9). Central intervals come directly from pairs of grid levels: 50% (p25 to p75), 80% (p10 to p90), 90% (p5 to p95).
  2. **Comparison: a count-distribution head** (negative binomial; zero-inflated negative binomial if the share of zeros requires it) on the same inputs, splits and encoder. Only the last layer and the loss differ.
- **Selection protocol:** the head is chosen once, on the numerical/structured model without text, using the **validation period only** (pinball loss, CRPS, interval coverage and width, calibration diagnostics). It is then fixed for the text versus no-text experiment (RQ2), so the head comparison and the text comparison are not mixed. Results of both heads on the final test are reported afterwards, never used for selection.
- **Documented approximation:** with equally spaced levels, CRPS is approximated as 2 times the mean pinball loss over the 19 levels. This is an approximation (the tails beyond p5 and p95 are not covered) and is labelled as such wherever it is reported.
- **Alternatives considered:** only p10/p50/p90 (too coarse for the uncertainty analysis requested); a parametric head alone (assumes a shape; spikes and heavy tails, the largest article-day has 2,733 events, may fit poorly); conformal prediction as a post-hoc wrapper (kept as a Stage 10 calibration candidate, not an output formulation).
- **Known consequence for any formulation:** with D-008 about 68% of eligible article-days have no record, so low quantiles will often be 0 and intervals will often start at 0. Coverage for whole-number counts is "at least" the nominal level, not exact. Evaluation therefore reports results by activity group and uses scoring rules that are valid for discrete counts.

## D-011: Chronological splits (final for the date ranges; calibration split provisional)
- Splits are defined by the dates being predicted (target dates). Approved 2026-11-27 without changes.

| Period | Target dates | Forecast origins |
|---|---|---|
| Final test | 2020-07-29 to 2020-09-22 (56 days, 8 whole weeks) | 2020-07-28 to 2020-09-15 (50 origins) |
| Validation | 2020-06-03 to 2020-07-28 (56 days) | 2020-06-02 to 2020-07-21 (50 origins) |
| Training | targets up to 2020-06-02 | 2018-10-17 to 2020-05-26 (about 588 origins) |

- **Rules:** a training target never falls in the validation or test periods; inputs may look back across a boundary (the past only); the **final test period stays untouched** by model selection, tuning, thresholds and feature choices until the final evaluation (non-negotiable rule 2).
- If post-hoc calibration is used (Stage 10), the validation period is split 4 + 4 weeks into a calibration part and a model-selection part. Decided in Stage 7; provisional.
- **Evidence and known limits** (`docs/EDA_FINDINGS.md`, `docs/DATA_QUALITY.md`):
  1. Neither window contains a Black Friday or Christmas period. Of the 17 days at least 2x the rolling median, only 2020-06-17 (ratio 2.09) falls in the validation window and none in the test window. Handling of large spikes cannot be judged on the final test; rolling-origin backtests in Stage 7 over earlier periods cover that.
  2. Validation (June and July 2020) is busier than test (August and September): about 58.8k and 43.6k events/day in June and July against 39.9k and 36.3k in August and September (monthly averages). A drop from July to August also occurred in 2019. Intervals tuned on the busier period may be too wide on the quieter one.
  3. Channel 1 has no rows in April 2020 (training period only); the channel mix in June to September 2020 is normal (31% to 40%).
  4. The test window has a high share of events from new articles, which helps RQ3 but differs from much of the history.

## D-012 - Canonical counts table and enforced test lock (Stage 4)
- Status: accepted (implemented and tested, 2026-12-13)
- Decision: the canonical table holds record cells only (article_id, date, n_events with n_events >= 1), 7,443,545 article-days. Missing article-days are NOT stored as zeros; zeros are created later, per origin, under D-009. The split definition (config + SHA-256) lives in `hm_forecast.data.splits`. The final test period (D-011) cannot be loaded without `allow_test=True`; every command-line tool only offers `train` and `validation`.
- Why: storing zeros would turn "no record" into "no demand" and would multiply the table size; a lock in the loader means no later step can leak the test period by accident.
- Consequence: only the final evaluation may call the loader with `allow_test=True`.

## D-013 - Forecast origins and the history grid (Stage 5, step 1)
- Status: accepted (implemented and tested, 2026-12-13)
- Decision: one forecast every day (origin step 1). Train origins 2018-10-17 .. 2020-05-26 (588), validation origins 2020-06-02 .. 2020-07-21 (50), test origins locked (50). Lookback 28 days, horizon 7 days. At each origin t the history grid contains only dates <= t, for eligible articles (D-008). Days before an article's first sale are masked (null), days after it with no record are 0 (D-009). `unknown_age` marks articles whose first sale falls in the first 28 days of the data.
- Why: the grid is the single place that decides what a forecast may see; everything else is computed from it.
- Consequence: features cannot use information from after the origin; tested by changing future rows and checking that nothing moves.

## D-014 - Targets and features per origin (Stage 5, steps 2-3)
- Status: accepted (implemented and tested, 2026-12-14)
- Decision: target = daily event counts for origin+1 .. origin+7 of the eligible articles (D-010); builder refuses counts that end before the window. 16 history features: for windows 7, 14, 28 the sum, the mean over observed days, the zero share and the number of observed days; plus sum_change_7, days_since_last_sale, days_since_first_sale, unknown_age. Calendar features: weekday (ISO), day of month, month, ISO week, days since data start, horizon step.
- Why: simple, interpretable inputs that the baselines and the first quantile models can share; the same features give a fair no-text vs text comparison later.
- Consequence: 2.6% to 4.2% of target events come from articles that were not eligible at the origin; they are not scored and their share is reported with every evaluation.

## D-015 - Per-origin dataset storage (Stage 5, step 4)
- Status: accepted (ran as proposed, 2026-12-17)
- Decision: one Parquet file per origin plus calendar.parquet and manifest.json (SHA-256 per file, row counts, target totals, split hash, source-counts hash) under data/processed/origin_dataset/<split>/. All 588 train origins are written (every 1): 17,992,258 rows, 317.3 MB, 3 min build; validation: 1,554,297 rows, 50 origins. Writing is verified by reading the bytes back; the manifest is written last; existing datasets are not overwritten without `--overwrite`.
- Why: thinning origins to every 7th or 14th day would keep the origin weekday constant and starve the model of weekday variation; the full set is small enough to store.
- Consequence: models can read origin files in batches (about 2.4 GB if loaded whole), and `--verify` re-checks everything against the current config.

## D-016 - Evaluation metrics (Stage 6, step 1)
- Status: PROPOSED - to be confirmed
- Decision: forecasts are 19 quantiles, levels 0.05, 0.10, ... 0.95 (D-010). Headline metric: mean pinball loss over all article-days and levels. Companions: weighted quantile loss wQL = 2 x sum(pinball) / sum(y) averaged over levels; coverage of the central 80% (q10..q90) and 90% (q05..q95) intervals; calibration as the share of targets <= each quantile; MAE of the median; quantile crossing rate; all broken down by horizon step. Only eligible articles are scored; the share of events from non-eligible articles is reported.
- Why: pinball is the proper scoring rule for quantiles and is what the models are trained on; wQL is scale-free; coverage and calibration expose over- and under-confidence.
- Consequence: counts are discrete, so quantiles are integers and 80% and 90% coverage can coincide; this is expected, not a bug.

## D-017 - Baselines and first validation results (Stage 6, step 1)
- Status: accepted (ran on real validation data, 2026-12-17)
- Decision: four baselines from the article's own history only: `zero`; `empirical_7` and `empirical_28` (inverted-CDF quantiles of the last 7 / 28 observed daily counts); `weekday_28` (same weekday in the last 4 weeks, falling back to empirical_28). Masked days are excluded, never counted as zero.
- Validation results (50 origins, 1,554,297 article-origins, 10,880,079 article-days, 65.6% with no recorded event): mean pinball zero 0.8195, empirical_7 0.4603 (best), empirical_28 0.4747, weekday_28 0.5333; wQL 1.0000, 0.5617, 0.5793, 0.6508. empirical_7 is best on days 1 to 5, empirical_28 on days 6 and 7. All 10 internal checks pass.
- Consequence: any learned model must beat mean pinball 0.4603 and wQL 0.5617 on validation to count as an improvement; the test split stays untouched until the final evaluation.

## D-018: Feature transforms and model design (provisional)
- Transforms applied by the loader: `sum_*`, `mean_*`, `days_since_last_sale`, `days_since_first_sale` -> log1p(x); `sum_change_*` -> sign(x)*log1p(|x|); `observed_days_w` -> x/w; `zero_share_*` and `unknown_age` unchanged.
- Model `QuantileNet`: 16 history features + 11 attribute-code embeddings (dim 8) + weekday and month embeddings (dim 4 each, per forecast day) + optionally the 384-d MiniLM text vector projected to 32. Two hidden layers of 128, dropout 0.1.
- `days_since_data_start` is deliberately NOT an input (it would let the model memorise the calendar instead of learning from history).
- Output head: 7 days x 19 quantile levels as softplus steps, cumulative sum, clamped at 12, then expm1. Quantiles are therefore >= 0 and cannot cross. Head bias starts at -4.
- Loss: pinball on raw counts, averaged over days and levels.
- Parameters on the real data: 59,657 without text, 76,073 with text.

## D-019: Training setup (provisional)
- AdamW, lr 0.002, weight decay 1e-4, gradient clipping 1.0, cosine decay to a 5% floor, batch 1024.
- The best epoch is chosen by validation raw mean pinball; `best.pt` and `last.pt` store optimizer, scheduler and RNG state, so `--resume` reproduces the weights.
- Batches never span chunks of 4 origins; shuffling is a pure function of (seed, epoch).
- Partial-data comparison runs: 147 train origins (about 4.5M rows, every 4th origin), 8 epochs, seeds 0, 1, 2 for both variants, scored on all 50 validation origins. Full-data runs are in D-024.

## D-020: Whole-event scoring (provisional)
- The network can never output exactly 0 and 65.6% of validation article-days are 0, so raw 80% coverage is a scoring artefact (0.26-0.38 on the partial-data runs).
- Forecasts are therefore also rounded with `np.rint` and scored a second time ("whole events"). Whole-event numbers are the headline; raw numbers are reported alongside. Whole-event 80% coverage is 0.92-0.94 (best baseline 0.907).

## D-021: Text embeddings and attributes (provisional)
- Text: `sentence-transformers/all-MiniLM-L6-v2`, 43,403 unique article texts x 384 float32, one vector per unique text.
- Attributes: 105,542 articles, 11 categorical code columns, mapped to embedding tables sized from the attributes manifest; codes outside the tables raise an error.

## D-022: Comparison protocol for "does text help?" (provisional)
- Same seeds (0, 1, 2) in both groups, same data, same epochs; differences are paired by seed with a 95% Student-t interval over seeds.
- Results are read from saved runs only (`report_figures`, `slice_analysis`); nothing is re-tuned after seeing validation results.
- The slice analysis (events in the last 28 days; days since first sale) was fixed before looking at results. Eight buckets were examined, so a single "excludes 0" would have been treated as a lead, not a finding.

## D-023: Findings on partial data, 3 seeds (validation only, provisional)
- Both variants beat the best baseline (`empirical_7`, mean pinball 0.4603) by about 10.4% raw and 10.8% whole-event (0.4105 no text, 0.4104 text).
- Text vs no text, paired by seed: mean difference -0.0001 (95% interval about [-0.0056, +0.0054]); the interval includes 0.
- Slices: no bucket's interval excludes 0. Thin-history articles (first sale under 28 days ago; 6.2% of article-days) score 0.816 without text vs 0.820 with text (text slightly worse, +0.0045, interval [-0.0152, +0.0241]). With three seeds the small buckets cannot rule out effects of about +-0.02.
- Conclusion for now: in this architecture, MiniLM text vectors add no detectable value over history features and metadata codes.

## D-024: Full-data run, all 588 train origins (validation only, provisional)
- Setup: `nt_full` (no text) and `tx_full` (text), seed 0, 8 epochs, all 588 train origins (17,992,258 rows), scored on all 50 validation origins (10,880,079 article-days). Settings unchanged from D-019. Both runs passed every check.
- Whole-event mean pinball: no text 0.4081, text 0.4082 (best baseline `empirical_7`: 0.4603, i.e. -11.3% for both). Raw: 0.4102 and 0.4104. Whole-event 80% coverage: 0.9368 and 0.9348.
- Text minus no text: +0.0001 whole-event, +0.0002 raw. One seed per variant, so no confidence interval; the difference is far smaller than the seed spread seen earlier (about 0.001-0.002).
- Four times the training data improved the whole-event score by only about 0.002 (0.4105 -> 0.4081 without text).
- Not converged: both runs had their best epoch at epoch 8, and validation pinball moved by 0.005-0.01 between epochs (no text, epochs 4-8: 0.4107, 0.4167, 0.4164, 0.4241, 0.4102) while training loss was flat near 0.33 from epoch 2. A learning rate that is too high is a hypothesis, not tested.
- Run time: about 50 min (no text) and 55 min (text) for 8 epochs on the CPU machine.

## D-025: Dependencies added in Stage 6 (provisional)
- Supersedes the "not installed yet" part of D-002 for these packages: `torch` (installed 2.15.0, CPU; pinned `>=2.15,<3`) and `matplotlib` (`>=3.8`) are core dependencies; `sentence-transformers` (`>=6,<7`) is the optional extra `embeddings`.
- MLflow, Streamlit and Plotly remain uninstalled until their stages. Exact installed versions are in `requirements-lock.txt`.
