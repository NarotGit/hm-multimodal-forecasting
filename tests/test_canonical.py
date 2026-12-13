"""Tests for the canonical article-day counts step. Synthetic data only.

The main fixture is small enough to check by hand:

    date        article      rows
    2020-01-01  0000000101   3   (two of them are identical rows: repeat purchases count)
    2020-01-01  0000000102   1
    2020-01-02  0000000101   1
    2020-01-03  0000000103   1
    2020-01-04  0000000102   2
    -> 5 record cells, 8 CSV rows; article 0000000103 has one record cell only.
"""

import csv
import json
import random
from collections import Counter
from datetime import date

import polars as pl
import pyarrow.parquet as pq
import pytest

from hm_forecast.config import DEFAULT_DATA_CONFIG, load_yaml
from hm_forecast.data import canonical as cn

TX_HEADER = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]
A, B, C = "0000000101", "0000000102", "0000000103"
ROWS = [
    ("2020-01-01", "c1", A, "0.05", "1"),
    ("2020-01-01", "c1", A, "0.05", "1"),  # identical repeat
    ("2020-01-01", "c2", A, "0.06", "2"),
    ("2020-01-01", "c3", B, "0.05", "1"),
    ("2020-01-02", "c1", A, "0.05", "1"),
    ("2020-01-03", "c4", C, "0.05", "2"),
    ("2020-01-04", "c5", B, "0.05", "1"),
    ("2020-01-04", "c6", B, "0.05", "2"),
]
EXPECTED = [  # sorted by article_id, then date
    (A, date(2020, 1, 1), 3),
    (A, date(2020, 1, 2), 1),
    (B, date(2020, 1, 1), 1),
    (B, date(2020, 1, 4), 2),
    (C, date(2020, 1, 3), 1),
]


def write_articles(path, ids=(A, B, C)):
    spec = load_yaml(DEFAULT_DATA_CONFIG)["files"]["articles.csv"]["columns"]
    cols = list(spec)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, article_id in enumerate(ids):
            row = {c: ("1" if str(spec[c]).startswith("integer") else "x") for c in cols}
            row["article_id"] = article_id
            row["product_code"] = str(i)
            w.writerow([row[c] for c in cols])


def write_transactions(path, rows=ROWS):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(TX_HEADER)
        w.writerows(rows)


@pytest.fixture
def raw(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    write_articles(d / "articles.csv")
    write_transactions(d / "transactions_train.csv")
    return d


def run(raw, tmp_path, *extra):
    out = tmp_path / "processed"
    args = ["--raw-dir", str(raw), "--output-dir", str(out), "--gate-output-dir", str(tmp_path / "gate"), *extra]
    return cn.main(args), out


def table_rows(path):
    return [tuple(r) for r in pl.read_parquet(path).iter_rows()]


# ------------------------------------------------------------- happy path
def test_output_matches_hand_computed_counts(raw, tmp_path):
    code, out = run(raw, tmp_path)
    assert code == 0
    assert table_rows(out / "article_day_counts.parquet") == EXPECTED


def test_schema_types_and_leading_zeros(raw, tmp_path):
    _, out = run(raw, tmp_path)
    schema = pq.read_schema(out / "article_day_counts.parquet")
    assert schema.names == ["article_id", "date", "n_events"]
    assert str(schema.types[0]) in ("string", "large_string")  # polars writes Arrow large_string; same Parquet text type
    assert [str(t) for t in schema.types[1:]] == ["date32[day]", "int32"]
    assert all(r[0].startswith("0") and len(r[0]) == 10 for r in table_rows(out / "article_day_counts.parquet"))


def test_no_zero_rows_are_invented(raw, tmp_path):
    _, out = run(raw, tmp_path)
    df = pl.read_parquet(out / "article_day_counts.parquet")
    assert df.height == 5  # 3 articles x 4 dates = 12 cells would exist if zero-filled
    assert df["n_events"].min() >= 1


def test_manifest_content(raw, tmp_path):
    _, out = run(raw, tmp_path)
    m = json.loads((out / "article_day_counts.manifest.json").read_text(encoding="utf-8"))
    o = m["output"]
    assert (o["rows"], o["articles"], o["dates"], o["total_events"], o["max_count"]) == (5, 3, 4, 8, 3)
    assert (o["date_min"], o["date_max"]) == ("2020-01-01", "2020-01-04")
    assert m["source"]["rows_scanned"] == 8
    assert m["gate"]["overall"] == "passed" and m["gate"]["full_validation"] is True
    assert set(m["gate"]["stages"]) == {"inventory", "articles_profile", "transactions_profile"}
    assert m["trial"] is False and m["trial_n_rows"] is None
    assert m["source"]["transactions_train.csv"]["size_bytes"] > 0
    assert len(o["sha256"]) == 64 and o["file"] == "article_day_counts.parquet"
    assert all(c["ok"] for c in m["checks"])
    assert "code_revision" in m  # None outside a git checkout, a dict inside one


def test_output_is_deterministic(raw, tmp_path):
    _, out1 = run(raw, tmp_path / "a")
    _, out2 = run(raw, tmp_path / "b")
    sha = lambda o: json.loads((o / "article_day_counts.manifest.json").read_text(encoding="utf-8"))["output"]["sha256"]
    assert sha(out1) == sha(out2)


def test_no_temporary_files_left_behind(raw, tmp_path):
    _, out = run(raw, tmp_path)
    assert sorted(p.name for p in out.iterdir()) == ["article_day_counts.manifest.json", "article_day_counts.parquet"]


def test_rebuild_replaces_existing_output(raw, tmp_path):
    _, out = run(raw, tmp_path)
    write_transactions(raw / "transactions_train.csv", ROWS + [("2020-01-04", "c9", A, "0.05", "1")])
    code, _ = run(raw, tmp_path)
    assert code == 0
    assert (A, date(2020, 1, 4), 1) in table_rows(out / "article_day_counts.parquet")
    assert cn.verify_output(out / "article_day_counts.parquet", out / "article_day_counts.manifest.json")[0]["ok"]


def test_failed_rebuild_removes_the_old_manifest(raw, tmp_path, monkeypatch):
    """After a failed rebuild nothing may claim that the old data file is current."""
    _, out = run(raw, tmp_path)
    manifest = out / "article_day_counts.manifest.json"
    assert manifest.exists()

    def boom(*args, **kwargs):
        raise cn.CanonicalError("disk full")

    monkeypatch.setattr(cn, "write_parquet_verified", boom)
    code, _ = run(raw, tmp_path)
    assert code == 1 and not manifest.exists()
    assert cn.main(["--output-dir", str(out), "--verify-only"]) == 1


# ----------------------------------------------------------------- trial runs
def test_trial_run_uses_first_rows_and_never_touches_real_files(raw, tmp_path):
    code, out = run(raw, tmp_path, "--n-rows", "4")
    assert code == 0
    assert not (out / "article_day_counts.parquet").exists()
    assert table_rows(out / "article_day_counts_trial.parquet") == [(A, date(2020, 1, 1), 3), (B, date(2020, 1, 1), 1)]
    m = json.loads((out / "article_day_counts_trial.manifest.json").read_text(encoding="utf-8"))
    assert m["trial"] is True and m["trial_n_rows"] == 4 and m["output"]["file"] == "article_day_counts_trial.parquet"


def test_trial_does_not_overwrite_a_real_output(raw, tmp_path):
    _, out = run(raw, tmp_path)
    before = (out / "article_day_counts.parquet").read_bytes()
    run(raw, tmp_path, "--n-rows", "2")
    assert (out / "article_day_counts.parquet").read_bytes() == before


# -------------------------------------------------------------- gate behaviour
def test_failed_gate_writes_nothing(raw, tmp_path):
    write_transactions(raw / "transactions_train.csv", ROWS + [("2020-01-04", "c1", "0000000999", "0.05", "1")])  # unknown article
    code, out = run(raw, tmp_path)
    assert code == 1
    assert not out.exists() or list(out.iterdir()) == []


def test_missing_raw_file_writes_nothing(raw, tmp_path):
    (raw / "transactions_train.csv").unlink()
    code, out = run(raw, tmp_path)
    assert code == 1
    assert not out.exists() or list(out.iterdir()) == []


def test_bad_raw_dir_is_configuration_error(tmp_path):
    code, _ = run(tmp_path / "nope", tmp_path)
    assert code == 2


def test_n_rows_must_be_positive(raw, tmp_path):
    code, _ = run(raw, tmp_path, "--n-rows", "0")
    assert code == 2


# --------------------------------------------------------- verification / reuse
def test_verify_only_passes_then_detects_tampering(raw, tmp_path):
    _, out = run(raw, tmp_path)
    args = ["--output-dir", str(out), "--verify-only"]
    assert cn.main(args) == 0
    p = out / "article_day_counts.parquet"
    df = pl.read_parquet(p).with_columns(pl.when(pl.col("n_events") == 3).then(4).otherwise(pl.col("n_events")).cast(pl.Int32).alias("n_events"))
    df.write_parquet(p, compression="zstd")
    assert cn.main(args) == 1


def test_verify_only_fails_when_files_missing(tmp_path):
    assert cn.main(["--output-dir", str(tmp_path), "--verify-only"]) == 1


def test_read_verified_returns_data_and_rejects_tampered_file(raw, tmp_path):
    _, out = run(raw, tmp_path)
    manifest = out / "article_day_counts.manifest.json"
    assert [tuple(r) for r in cn.read_verified(manifest).iter_rows()] == EXPECTED
    (out / "article_day_counts.parquet").write_bytes(b"not a parquet file")
    with pytest.raises(cn.CanonicalError, match="sha256_matches_manifest"):
        cn.read_verified(manifest)


def test_verify_rejects_manifest_whose_gate_did_not_pass(raw, tmp_path):
    _, out = run(raw, tmp_path)
    mp = out / "article_day_counts.manifest.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    m["gate"]["full_validation"] = False
    mp.write_text(json.dumps(m), encoding="utf-8")
    failed = [c["name"] for c in cn.verify_output(out / "article_day_counts.parquet", mp) if not c["ok"]]
    assert failed == ["manifest_gate_passed"]


# --------------------------------------------------------------- atomic writing
def test_failed_readback_leaves_no_final_file_and_no_temp_file(tmp_path, monkeypatch):
    df = pl.DataFrame({"article_id": [A], "date": [date(2020, 1, 1)], "n_events": pl.Series([1], dtype=pl.Int32)})
    real = cn.pq.read_table
    monkeypatch.setattr(cn.pq, "read_table", lambda p: real(p).slice(0, 0))  # pretend the file came back empty
    target = tmp_path / "x.parquet"
    with pytest.raises(cn.CanonicalError, match="read-back rows"):
        cn.write_parquet_verified(df, target, "zstd", 3)
    assert list(tmp_path.iterdir()) == []


def test_failed_write_keeps_previous_file_intact(tmp_path, monkeypatch):
    df = pl.DataFrame({"article_id": [A], "date": [date(2020, 1, 1)], "n_events": pl.Series([1], dtype=pl.Int32)})
    target = tmp_path / "x.parquet"
    cn.write_parquet_verified(df, target, "zstd", 3)
    before = target.read_bytes()
    other = df.with_columns(pl.Series("n_events", [2], dtype=pl.Int32))
    real = cn.pq.read_table
    monkeypatch.setattr(cn.pq, "read_table", lambda p: real(p).slice(0, 0))
    with pytest.raises(cn.CanonicalError):
        cn.write_parquet_verified(other, target, "zstd", 3)
    assert target.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["x.parquet"]


def test_content_mismatch_in_readback_is_caught(tmp_path, monkeypatch):
    df = pl.DataFrame({"article_id": [A, B], "date": [date(2020, 1, 1)] * 2, "n_events": pl.Series([1, 2], dtype=pl.Int32)})
    real = cn.pq.read_table

    def corrupt(p):
        t = real(p)
        return t.set_column(2, "n_events", t["n_events"].combine_chunks().cast("int32").take([1, 0]))  # same size, values swapped

    monkeypatch.setattr(cn.pq, "read_table", corrupt)
    with pytest.raises(cn.CanonicalError, match="content differs"):
        cn.write_parquet_verified(df, tmp_path / "x.parquet", "zstd", 3)


# ------------------------------------------------------------ aggregate / checks
def lazy(rows):
    return pl.LazyFrame({"article_id": [r[0] for r in rows], "t_dat": [r[1] for r in rows]})


def test_aggregate_counts_bad_rows_separately():
    good, facts = cn.aggregate(lazy([(A, "2020-01-01"), (A, "2020-01-01"), (A, "not-a-date"), (B, "2020-13-45")]))
    assert good.height == 1 and good["n_events"].to_list() == [2]
    assert facts == {"rows_scanned": 4, "rows_with_null_key_or_date": 2}


def test_aggregate_matches_plain_python_count_on_random_data():
    rng = random.Random(7)
    ids = [f"{i:010d}" for i in range(1, 40)]
    rows = [(rng.choice(ids), f"2020-02-{rng.randint(1, 28):02d}") for _ in range(6000)]
    good, facts = cn.aggregate(lazy(rows))
    table = cn.finalize(good)
    expected = Counter(rows)
    got = {(a, d.isoformat()): n for a, d, n in table.iter_rows()}
    assert got == dict(expected)
    assert facts["rows_scanned"] == 6000 and table["n_events"].sum() == 6000
    assert table.rows() == sorted(table.rows(), key=lambda r: (r[0], r[1]))  # sorted by article, then date


def test_finalize_rejects_counts_beyond_int32():
    big = pl.DataFrame({"article_id": [A], "date": [date(2020, 1, 1)], "n_events": [2**31]})
    with pytest.raises(cn.CanonicalError, match="int32"):
        cn.finalize(big)


def good_table():
    return pl.DataFrame(EXPECTED, schema={"article_id": pl.String, "date": pl.Date, "n_events": pl.Int32}, orient="row")


GOOD_FACTS = {"rows_scanned": 8, "rows_with_null_key_or_date": 0}


def failed_names(table, facts):
    return [c["name"] for c in cn.run_checks(table, facts) if not c["ok"]]


def test_checks_pass_on_good_table():
    assert failed_names(good_table(), GOOD_FACTS) == []


def test_check_detects_conservation_mismatch():
    assert failed_names(good_table(), {"rows_scanned": 9, "rows_with_null_key_or_date": 0}) == ["event_conservation"]


def test_check_detects_null_or_bad_date_rows():
    names = failed_names(good_table(), {"rows_scanned": 9, "rows_with_null_key_or_date": 1})
    assert names == ["no_null_keys_or_dates"]


def test_check_detects_duplicate_article_days():
    dup = pl.concat([good_table(), good_table().head(1)]).sort("article_id", "date")
    assert "no_duplicate_article_days" in failed_names(dup, {"rows_scanned": 11, "rows_with_null_key_or_date": 0})


def test_check_detects_short_key_and_zero_count():
    t = good_table().with_columns(pl.when(pl.col("article_id") == C).then(pl.lit("103")).otherwise(pl.col("article_id")).alias("article_id"))
    assert "keys_are_10_characters" in failed_names(t, GOOD_FACTS)
    z = good_table().with_columns(pl.when(pl.col("n_events") == 2).then(0).otherwise(pl.col("n_events")).cast(pl.Int32).alias("n_events"))
    assert "counts_at_least_one" in failed_names(z, {"rows_scanned": 6, "rows_with_null_key_or_date": 0})


def test_empty_table_fails():
    empty = good_table().clear()
    assert failed_names(empty, {"rows_scanned": 0, "rows_with_null_key_or_date": 0}) == ["table_not_empty"]


# ---------------------------------------------------------------- settings/paths
def test_settings_defaults_and_validation():
    assert cn.settings(None)["compression"] == "zstd"
    assert cn.settings({"canonical": {"compression_level": 3}})["compression_level"] == 3
    with pytest.raises(ValueError):
        cn.settings({"canonical": {"compression": "rar"}})
    with pytest.raises(ValueError):
        cn.settings({"canonical": {"compression_level": 0}})


def test_repo_config_has_canonical_section_matching_defaults():
    section = load_yaml(DEFAULT_DATA_CONFIG)["canonical"]
    assert set(section) == set(cn.DEFAULTS)


def test_output_paths_trial_suffix(tmp_path):
    cfg = cn.settings(None)
    real = cn.output_paths(cfg, tmp_path)
    trial = cn.output_paths(cfg, tmp_path, trial=True)
    assert real[0].name == "article_day_counts.parquet" and real[1].name == "article_day_counts.manifest.json"
    assert trial[0].name == "article_day_counts_trial.parquet" and trial[1].name == "article_day_counts_trial.manifest.json"
