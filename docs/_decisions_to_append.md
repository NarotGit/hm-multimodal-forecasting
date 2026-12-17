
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
