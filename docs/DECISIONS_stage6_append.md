

---

## Stage 6 decisions (model, training, evaluation) - appended 2026-12-19

Status of every entry below: PROPOSED until the author confirms it; none of them uses the locked test split.

### D-018 Feature transforms and model design
- Transforms applied by the loader: `sum_*`, `mean_*`, `days_since_last_sale`, `days_since_first_sale` -> log1p(x); `sum_change_*` -> sign(x)*log1p(|x|); `observed_days_w` -> x/w; `zero_share_*` and `unknown_age` unchanged.
- Model `QuantileNet`: 16 history features + 11 attribute-code embeddings (dim 8) + weekday and month embeddings (dim 4 each, per forecast day) + optionally the 384-d MiniLM text vector projected to 32. Two hidden layers of 128, dropout 0.1.
- `days_since_data_start` is deliberately NOT an input (it would let the model memorise the calendar instead of learning from history).
- Output head: 7 days x 19 quantile levels as softplus steps, cumulative sum, clamped at 12, then expm1. Quantiles are therefore >= 0 and cannot cross. Head bias starts at -4.
- Loss: pinball on raw counts, averaged over days and levels.
- Parameters on the real data: 59,657 without text, 76,073 with text.

### D-019 Training setup
- AdamW, lr 0.002, weight decay 1e-4, gradient clipping 1.0, cosine decay to a 5% floor, batch 1024.
- The best epoch is chosen by validation raw mean pinball; `best.pt` and `last.pt` store optimizer, scheduler and RNG state so `--resume` reproduces the weights.
- Batches never span chunks of 4 origins; shuffling is a pure function of (seed, epoch).
- Real comparison runs: 147 train origins (about 4.5M rows, every 4th origin), 8 epochs, seeds 0, 1, 2 for both variants, scored on all 50 validation origins. They have NOT converged (about a quarter of the training origins used).

### D-020 Whole-event scoring
- The network can never output exactly 0 and 65.6% of validation article-days are 0, so raw 80% coverage is a scoring artefact (0.26-0.38).
- Forecasts are therefore also rounded with `np.rint` and scored a second time ("whole events"). Whole-event numbers are the headline; raw numbers are reported alongside. Rounded 80% coverage is 0.92-0.94 (best baseline 0.907).

### D-021 Text embeddings and attributes
- Text: `sentence-transformers/all-MiniLM-L6-v2`, 43,403 unique article texts x 384 float32, one vector per unique text.
- Attributes: 105,542 articles, 11 categorical code columns, mapped to embedding tables sized from the attributes manifest; codes outside the tables raise an error.

### D-022 Comparison protocol for "does text help?"
- Same seeds (0, 1, 2) in both groups, same data, same epochs; differences are paired by seed with a 95% Student-t interval over seeds.
- Results are read from saved runs only (`report_figures`, `slice_analysis`); nothing is re-tuned after seeing validation results.
- The slice analysis (events in the last 28 days; days since first sale) was fixed before looking at results. Eight buckets were examined, so a single "excludes 0" would have been treated as a lead, not a finding.

### D-023 Findings so far (validation only)
- Both variants beat the best baseline (`empirical_7`, mean pinball 0.4603) by about 10.4% raw and 10.8% whole-event (0.4105 no text, 0.4104 text).
- Text vs no text, paired by seed: mean difference -0.0001 (95% interval about [-0.0056, +0.0054]); the interval includes 0.
- Slices: no bucket's interval excludes 0. Thin-history articles (first sale under 28 days ago; 6.2% of article-days) score 0.816 vs 0.820 (text slightly worse, +0.0045, interval [-0.0152, +0.0241]). With three seeds the small buckets cannot rule out effects of about +-0.02.
- Conclusion for now: in this architecture, MiniLM text vectors add no detectable value over history features and metadata codes.

### D-016 (metric definitions) - still PROPOSED, needs the author's explicit confirmation.
