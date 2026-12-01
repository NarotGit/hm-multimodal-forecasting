# EDA findings log (Stage 3)

This file records **measured results** from the Stage 3 exploratory steps, so they live in Git
(the `artifacts/` folder is git-ignored). Every number comes from a full-file run on the real
`transactions_train.csv`; nothing here is a decision. Decisions go in `docs/DECISIONS.md`.

Wording rules used throughout: a **record** is an (article, date) pair with at least one
transaction row; a day without a record is **not** shown to be zero demand (the data has no
inventory information); "events" are purchase-event rows, not units or distinct orders.

## Step 1: per-article daily counts (`hm_forecast.eda.article_daily`)

Run: full file, all checks passed, matches the Stage 2 profile.

| Fact | Value |
|---|---|
| Rows / articles with sales / calendar days | 31,788,324 / 104,547 / 734 (2018-09-20 to 2020-09-22, no day without rows) |
| Article-days with a record | 7,443,545 |
| Cells between each article's first and last sale ("within span") | 25,302,588, of which 29.4% have a record |
| Full article x day grid | 76,737,498, of which 9.7% have a record |
| Events per article | median 65, p10 4, p90 793, max 50,287 |
| Active days per article | median 39 |
| Record density within span | median 0.25, p10 0.06 |
| Events per article-day with a record | mean 4.27; exactly 1 event in 41.9%; max 2,733 |
| Articles whose first sale is on the first data date | 11,542 (true launch unknown) |
| Articles whose last sale is on the last data date | 7,971 |
| Articles with a single active day | 4,845 |
| Active articles per day | 11,542 on the first date, 7,971 on the last, median 10,121 |
| Daily volume | median 39,516, max 198,622; 17 days at least 2x the centred 29-day rolling median |
| Largest days (events, ratio to rolling median) | 2019-09-28 (198,622, x5.3); 2020-04-11 (162,799, x4.4); 2019-11-29 (160,875, x5.6); 2018-11-23 (142,018, x4.0); 2018-09-29 (141,700, x3.2) |
| Sales channel | 1 = 29.6%, 2 = 70.4% |

Notes:
* 2018-11-23 and 2019-11-29 are Black Friday dates. The causes of the other large days are not known from this data.
* 2018-09-29 is 9 days after the start of the data, where the rolling-median window is truncated, so its ratio is less reliable.
* The first 2,000,000 rows (43 days) already contain 35,103 articles.

All 17 days at least 2x the centred rolling median (date, weekday, events, ratio):

| Date | Weekday | Events | Ratio |
|---|---|---|---|
| 2018-09-29 | Sat | 141,700 | 3.2 |
| 2018-11-23 | Fri | 142,018 | 4.0 |
| 2018-11-24 | Sat | 80,235 | 2.2 |
| 2019-04-06 | Sat | 119,601 | 2.7 |
| 2019-05-16 | Thu | 97,320 | 2.2 |
| 2019-07-24 | Wed | 124,683 | 2.4 |
| 2019-09-28 | Sat | 198,622 | 5.3 |
| 2019-11-03 | Sun | 84,406 | 2.7 |
| 2019-11-28 | Thu | 106,257 | 3.7 |
| 2019-11-29 | Fri | 160,875 | 5.6 |
| 2019-11-30 | Sat | 65,381 | 2.3 |
| 2019-12-01 | Sun | 68,468 | 2.4 |
| 2019-12-02 | Mon | 60,843 | 2.1 |
| 2019-12-18 | Wed | 66,070 | 2.1 |
| 2020-04-04 | Sat | 80,500 | 2.3 |
| 2020-04-11 | Sat | 162,799 | 4.4 |
| 2020-06-17 | Wed | 110,981 | 2.1 |

Seven of these are Black Friday weekends (2018-11-23 and 24; 2019-11-28 to 2019-12-02). Five of the other ten are Saturdays. Only 2020-06-17 lies in the validation window of D-011 and none lies in the test window.

## Step 2: gaps and article age (`hm_forecast.eda.gaps_and_age`)

Run: full file, all checks passed, matches the Step 1 totals. Cross-check: within-span cells minus
record cells (25,302,588 - 7,443,545 = 17,859,043) equals the gap days counted independently.

**Gaps** (a gap = consecutive days without a record strictly between two record days of one article):

| Fact | Value |
|---|---|
| Gaps / gap days | 2,473,696 / 17,859,043 |
| Articles with 2+ active days that have at least one gap | 98,228 of 99,702 (98.5%) |
| Gap length (days) | median 2, p75 5, p90 14, p99 92, max 696 |

| Gaps of at least | Share of all gaps | Share of all gap days | Articles with one (of 99,702) |
|---|---|---|---|
| 7 days | 21.3% | 76.2% | 89,064 |
| 14 days | 10.4% | 62.3% | 78,452 |
| 28 days | 4.7% | 47.3% | 60,086 |
| 56 days | 2.0% | 32.9% | 37,533 |
| 90 days | 1.1% | 23.6% | 22,903 |

**Age curve** (72,226 articles whose launch is observed, i.e. first sale at least 28 days after the data start; 32,321 articles have unknown age and are excluded). Age 0 is the first sale, so it is a record by definition.

| Age (days since first sale) | Record share, observable cells | Record share, within-span cells | Mean events per record cell |
|---|---|---|---|
| 0 | 100% (by definition) | 100% (by definition) | 2.55 |
| 1 | 43.6% | 45.6% | 5.11 |
| 2 | 44.7% | 46.9% | 5.92 |
| 7 | 47.6% | 50.4% | 6.42 |
| 14 | 47.3% | 50.5% | 6.34 |
| 27 | 45.0% | 49.0% | 5.77 |
| 28-34 | 44.6% | 48.8% | 5.66 |

Observable cells include days after an article's last sale (pulls the share down when articles are
withdrawn); within-span cells end at the last sale (and the last sale day is a record by definition,
which pushes the share up). Ages beyond 34 days are in `artifacts/eda/gaps_and_age/age_curve.csv` and
have not been reviewed yet.

**Share of events by article age group** (new = first sold less than 28 days earlier, observed launch; unknown age = first sale in the first 28 days of the data):

| | New | Established | Unknown age |
|---|---|---|---|
| Whole period | 17.5% | 55.3% | 27.3% |
| September 2020 (last month, data ends 22 Sep) | 33.4% | 60.5% | 6.1% |

## Interpretation (not a decision)

* Most missing days sit in a minority of long gaps: gaps of 28+ days are 4.7% of gaps but hold 47.3% of the gap days. Treating every day inside an article's span as a zero would mostly count those long silences.
* In the first five weeks after launch the record share is roughly flat (about 44-48%), and the two shares are close, so few articles stop selling that early. The overall within-span record share (29.4%) is lower than this first-month level, which suggests the share falls later in life; this still needs the later rows of the age curve to confirm.
* A third of the latest month's events come from articles launched in the previous 28 days, so a long minimum-history rule would remove a large share of recent events.

## Step 3: eligibility coverage (`hm_forecast.eda.eligibility_coverage`)

Run: full file, all checks passed, matches the Step 1 totals (rows, articles, record cells). Time about 17 s, peak 1.8 GB.

Set-up: 24 forecast origins from 2018-11-15 to 2020-08-20, one every 28 days (all on the same weekday); target window = the next 7 days. A rule may use only rows dated on or before the origin. "History" is observed history inside the data (a lower bound for articles that sold before the data starts). "Coverage" is the share of **all** events in the target window made by eligible articles. A day without a record is not claimed to be zero demand.

* Known articles at an origin (at least one sale up to the origin): min 37,010, mean 70,763, max 100,437.
* Events per 7-day window: mean 297,868.
* Events in the window from articles with no sale up to the origin (no history-based rule can cover these): mean 2.1%, min 1.1%, max 4.4%.

Rule results, averaged over the 24 origins (coverage range = min to max over origins):

| Min history | Sold in last | Eligible articles | % of known | Coverage (range) | Eligible with a sale in window | Eligible article-days with a record |
|---|---|---|---|---|---|---|
| 0 d | any | 70,763 | 100.0% | 97.9% (95.6-98.9) | 31.3% | 15.3% |
| 0 d | 7 d | 21,061 | 32.9% | 95.5% (92.5-97.6) | 77.9% | 43.2% |
| 0 d | 14 d | 25,556 | 39.9% | 96.7% (93.5-98.2) | 70.5% | 37.0% |
| 0 d | 28 d | 30,492 | 47.3% | 97.3% (94.4-98.5) | 62.3% | 31.6% |
| 0 d | 56 d | 36,521 | 56.4% | 97.6% (95.4-98.7) | 53.7% | 26.7% |
| 7 d | any | 70,152 | 99.0% | 93.1% (87.4-97.0) | 30.9% | 15.0% |
| 7 d | 7 d | 20,449 | 32.0% | 90.8% (84.4-95.6) | 77.9% | 43.0% |
| 7 d | 14 d | 24,945 | 38.9% | 91.9% (85.4-96.3) | 70.3% | 36.7% |
| 7 d | 28 d | 29,880 | 46.4% | 92.5% (86.2-96.7) | 62.0% | 31.2% |
| 7 d | 56 d | 35,909 | 55.4% | 92.9% (87.2-96.9) | 53.3% | 26.3% |
| 28 d | any | 68,051 | 95.6% | 79.7% (67.3-88.8) | 29.6% | 14.1% |
| 28 d | 7 d | 18,852 | 29.4% | 77.5% (64.5-87.5) | 77.1% | 41.8% |
| 28 d | 14 d | 23,074 | 35.9% | 78.6% (65.7-88.1) | 69.5% | 35.6% |
| 28 d | 28 d | 27,779 | 43.0% | 79.1% (66.7-88.5) | 61.2% | 30.1% |
| 28 d | 56 d | 33,808 | 52.0% | 79.5% (67.1-88.7) | 52.1% | 25.1% |

Interpretation (not a decision):
* A recency condition removes many articles but few events. Going from no condition to "sold in the last 28 days" keeps 47.3% of the known articles and loses 0.6 points of coverage (97.9% to 97.3%); "last 14 days" keeps 39.9% and loses 1.2 points; "last 7 days" keeps 32.9% and loses 2.4 points.
* A minimum-history condition removes few articles but many events. Requiring 7 days of history drops 1.0% of the known articles and 4.8 points of coverage (97.9% to 93.1%); requiring 28 days drops 4.4% of the articles and 18.2 points (to 79.7%), with the worst origin at 67.3%. The 18-point loss is of similar size to the 17.5% share of events from new articles in Step 2.
* Without any rule the target is very sparse: only 31.3% of the known articles sell in the next 7 days and only 15.3% of their article-days have a record. With a 7-day recency rule these become 77.9% and 43.2%.
* Caveat checked (2026-11-27): history is measured inside the data, so at the earliest origins an article that sold before 2018-09-20 could look short of history and inflate the cost of the history rules. The per-origin values show this is not the case: the first origin (2018-11-15) is among the best for the 28-day history rule (84.9% coverage, a cost of 13.6 points), and the worst origins come later (2020-08-20: 67.3%, a cost of 28.3 points; 2020-04-02: 69.8%; 2019-04-04: 71.7%). The cost of the 28-day history rule ranges from about 10 to 28 points, with spring dips in both years and higher values in June and July.

Coverage of all events in the next 7 days at every origin, with no rule and with the 28-day history rule (no recency condition):

| Origin | No rule | History >= 28 d | | Origin | No rule | History >= 28 d |
|---|---|---|---|---|---|---|
| 2018-11-15 | 98.5% | 84.9% | | 2019-11-14 | 98.9% | 82.0% |
| 2018-12-13 | 98.4% | 83.4% | | 2019-12-12 | 98.8% | 82.4% |
| 2019-01-10 | 98.7% | 80.9% | | 2020-01-09 | 97.8% | 81.5% |
| 2019-02-07 | 97.4% | 78.5% | | 2020-02-06 | 97.9% | 78.7% |
| 2019-03-07 | 97.5% | 78.3% | | 2020-03-05 | 98.2% | 84.7% |
| 2019-04-04 | 96.9% | 71.7% | | 2020-04-02 | 96.5% | 69.8% |
| 2019-05-02 | 98.2% | 74.0% | | 2020-04-30 | 96.6% | 74.5% |
| 2019-05-30 | 97.7% | 77.0% | | 2020-05-28 | 98.1% | 82.0% |
| 2019-06-27 | 98.7% | 85.2% | | 2020-06-25 | 98.2% | 87.0% |
| 2019-07-25 | 98.9% | 88.8% | | 2020-07-23 | 97.2% | 82.4% |
| 2019-08-22 | 98.3% | 81.2% | | 2020-08-20 | 95.6% | 67.3% |
| 2019-09-19 | 98.2% | 75.8% | | | | |
| 2019-10-17 | 97.4% | 81.7% | | | | |

## Monthly volume, channel mix and active articles (from `monthly_summary.csv`, Step 1, verified 2026-11-27)

2018-09 contains 11 days (data starts 2018-09-20) and 2020-09 contains 22 days (data ends 2020-09-22).

| Month | Events | Channel 1 share | Mean daily active articles |
|---|---|---|---|
| 2018-09 | 594,776 | 34.9% | 11,666 |
| 2018-10 | 1,397,040 | 30.3% | 11,523 |
| 2018-11 | 1,270,619 | 28.3% | 10,723 |
| 2018-12 | 1,148,827 | 38.5% | 10,727 |
| 2019-01 | 1,263,471 | 26.2% | 10,770 |
| 2019-02 | 1,152,412 | 32.6% | 10,923 |
| 2019-03 | 1,286,750 | 28.1% | 10,227 |
| 2019-04 | 1,476,454 | 30.0% | 10,892 |
| 2019-05 | 1,560,319 | 31.5% | 11,351 |
| 2019-06 | 1,906,202 | 29.7% | 11,875 |
| 2019-07 | 1,807,494 | 32.0% | 12,075 |
| 2019-08 | 1,253,530 | 32.2% | 10,658 |
| 2019-09 | 1,227,178 | 27.3% | 9,135 |
| 2019-10 | 1,146,772 | 30.8% | 9,198 |
| 2019-11 | 1,198,033 | 27.3% | 8,924 |
| 2019-12 | 1,118,315 | 38.9% | 8,903 |
| 2020-01 | 1,076,354 | 29.5% | 9,069 |
| 2020-02 | 1,001,859 | 32.4% | 9,528 |
| 2020-03 | 1,047,752 | 14.7% | 8,478 |
| 2020-04 | 1,340,882 | **0.0%** | 7,727 |
| 2020-05 | 1,361,815 | 28.8% | 9,580 |
| 2020-06 | 1,764,507 | 33.5% | 11,459 |
| 2020-07 | 1,351,502 | 39.6% | 10,594 |
| 2020-08 | 1,237,192 | 33.3% | 9,497 |
| 2020-09 | 798,269 | 31.4% | 8,583 |

Observations: channel 1 has no rows in April 2020 and only 14.7% of March 2020's events, although total volume did not fall (cause not in the data). Events per day are highest in June and July of both years and lower from August on. The autumn 2019 active-article level (about 8,900 to 9,200) is lower than autumn 2018 (about 10,700 to 11,500).

## Decisions taken from these findings

D-008 (eligibility: sold in the last 28 days), D-009 (missing days), D-010 (target; probabilistic output format open) and D-011 (splits) are recorded in `docs/DECISIONS.md` (2026-11-27).
