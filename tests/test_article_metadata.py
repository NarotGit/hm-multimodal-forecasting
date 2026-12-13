"""Tests for the article metadata step. Synthetic data only.

Fixture (checked by hand). Sales come from the canonical-counts fixture:
article A = 4 events, B = 3, C = 1, D = 0 (never sold); 8 events in total.

    article  product_code  type  dept  index  group  prod_name     detail_desc
    A        1             10    5     A      Upper  "  Tee "      "Soft tee é"
    B        1             10    5     A      Upper  "Tee"         "Soft tee é"   (shares A's description)
    C        2             20    6     B      Lower  "Jeans"       "   " (blank -> missing)
    D        3             20    6     B      Lower  "Skirt"       "Plain skirt"
"""

import csv
import json

import polars as pl
import pyarrow.parquet as pq
import pytest

from hm_forecast.config import DEFAULT_DATA_CONFIG, load_yaml
from hm_forecast.data import article_metadata as am
from hm_forecast.data import canonical as cn

import test_canonical as tc  # reuse the transaction fixture helpers

D = "0000000104"
ARTICLES = [
    dict(article_id=tc.A, product_code="1", product_type_no="10", department_no="5", index_code="A", product_group_name="Upper", prod_name="  Tee ", detail_desc="Soft tee é"),
    dict(article_id=tc.B, product_code="1", product_type_no="10", department_no="5", index_code="A", product_group_name="Upper", prod_name="Tee", detail_desc="Soft tee é"),
    dict(article_id=tc.C, product_code="2", product_type_no="20", department_no="6", index_code="B", product_group_name="Lower", prod_name="Jeans", detail_desc="   "),
    dict(article_id=D, product_code="3", product_type_no="20", department_no="6", index_code="B", product_group_name="Lower", prod_name="Skirt", detail_desc="Plain skirt"),
]


def write_articles(path, rows=ARTICLES):
    spec = load_yaml(DEFAULT_DATA_CONFIG)["files"]["articles.csv"]["columns"]
    cols = list(spec)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            row = {c: ("1" if str(spec[c]).startswith("integer") else "x") for c in cols}
            row.update(r)
            row["product_type_name"] = "t" + row["product_type_no"]      # names follow the codes, so no code/name warnings
            row["department_name"] = "d" + row["department_no"]
            row["index_name"] = "i" + row["index_code"]
            w.writerow([row[c] for c in cols])


@pytest.fixture
def env(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_articles(raw / "articles.csv")
    tc.write_transactions(raw / "transactions_train.csv")
    out = tmp_path / "processed"
    gate_dir = str(tmp_path / "gate")
    assert cn.main(["--raw-dir", str(raw), "--output-dir", str(out), "--gate-output-dir", gate_dir]) == 0
    return raw, out, gate_dir


def run(env, *extra):
    raw, out, gate_dir = env
    return am.main(["--raw-dir", str(raw), "--output-dir", str(out), "--gate-output-dir", gate_dir, *extra])


def manifest_of(out):
    return json.loads((out / "articles_metadata.manifest.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ table
def test_table_is_typed_cleaned_and_complete(env):
    _, out, _ = env
    assert run(env) == 0
    df = pl.read_parquet(out / "articles_metadata.parquet")
    assert df["article_id"].to_list() == [tc.A, tc.B, tc.C, D]
    assert df["prod_name"].to_list() == ["Tee", "Tee", "Jeans", "Skirt"]          # spaces removed
    assert df["detail_desc"].to_list() == ["Soft tee é", "Soft tee é", None, "Plain skirt"]  # blank -> null
    assert df["detail_desc_missing"].to_list() == [False, False, True, False]
    assert df["product_type_no"].dtype == pl.Int32 and df["product_code"].dtype == pl.Int32
    assert df["article_id"].dtype == pl.String and df["index_code"].dtype == pl.String
    assert df.width == 25 + 1


def test_integer_columns_come_from_config_and_exclude_the_key():
    cols = am.integer_columns(load_yaml(DEFAULT_DATA_CONFIG))
    assert "article_id" not in cols and {"product_code", "department_no", "colour_group_code"} <= set(cols)
    assert "prod_name" not in cols and "index_code" not in cols


def test_no_temporary_files_and_deterministic_hash(env):
    _, out, _ = env
    assert run(env) == 0
    first = manifest_of(out)["output"]["sha256"]
    assert run(env) == 0
    assert manifest_of(out)["output"]["sha256"] == first
    assert sorted(p.name for p in out.iterdir()) == [
        "article_day_counts.manifest.json", "article_day_counts.parquet",
        "articles_metadata.manifest.json", "articles_metadata.parquet",
    ]


# ----------------------------------------------------------------- report
def test_report_numbers_match_hand_computation(env):
    _, out, _ = env
    assert run(env) == 0
    r = manifest_of(out)["report"]
    assert (r["articles"], r["articles_with_sales"], r["articles_never_sold"], r["total_events"]) == (4, 3, 1, 8)
    t = r["text"]
    assert t["detail_desc_missing_articles"] == 1 and t["detail_desc_missing_sold_articles"] == 1
    assert t["detail_desc_missing_events_share"] == 0.125
    assert t["detail_desc_unique"] == 2 and t["articles_sharing_description_with_another"] == 2
    assert t["detail_desc_non_ascii_articles"] == 2 and t["prod_name_unique"] == 3
    assert r["null_counts"] == {"detail_desc": 1}
    c = r["categories"]["product_type_no"]
    assert c["categories"] == 2 and c["articles_per_category_min_median_max"] == [2, 2.0, 2]
    assert c["top_category_by_events"] == {"value": 10, "events_share": 0.875, "articles_share": 0.5}
    # default threshold is 10 articles, so both 2-article categories are "rare" here
    assert (c["rare_categories"], c["articles_in_rare_categories"], c["events_share_in_rare_categories"]) == (2, 4, 1.0)


def test_rare_category_threshold_is_applied():
    table = pl.DataFrame({"g": ["a", "a", "b"], "events": [7, 0, 1]})
    assert am.category_report(table, "g", rare_below=2)["rare_categories"] == 1
    c = am.category_report(table, "g", rare_below=2)
    assert c["articles_in_rare_categories"] == 1 and c["events_share_in_rare_categories"] == 0.125
    assert am.category_report(table, "g", rare_below=1)["rare_categories"] == 0


def test_nulls_form_their_own_category():
    table = pl.DataFrame({"g": ["a", None, None], "events": [1, 1, 2]})
    c = am.category_report(table, "g", rare_below=1)
    assert c["categories"] == 2 and c["null_articles"] == 2


# ----------------------------------------------------- manifest and ordering
def test_manifest_links_to_counts_and_gate(env):
    _, out, _ = env
    assert run(env) == 0
    m = manifest_of(out)
    counts = json.loads((out / "article_day_counts.manifest.json").read_text(encoding="utf-8"))
    assert m["inputs"]["counts_sha256"] == counts["output"]["sha256"]
    assert m["gate"]["overall"] == "passed" and m["gate"]["full_validation"] is True
    assert all(c["ok"] for c in m["checks"]) and m["output"]["rows"] == 4


def test_requires_counts_to_be_built_first(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_articles(raw / "articles.csv")
    tc.write_transactions(raw / "transactions_train.csv")
    code = am.main(["--raw-dir", str(raw), "--output-dir", str(tmp_path / "out"), "--gate-output-dir", str(tmp_path / "gate")])
    assert code == 1 and not (tmp_path / "out" / "articles_metadata.parquet").exists()


def test_tampered_counts_stop_the_step(env):
    _, out, _ = env
    (out / "article_day_counts.parquet").write_bytes(b"garbage")
    assert run(env) == 1 and not (out / "articles_metadata.parquet").exists()


def test_trial_counts_are_rejected(env):
    _, out, _ = env
    p = out / "article_day_counts.manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m["trial"] = True
    p.write_text(json.dumps(m), encoding="utf-8")
    assert run(env) == 1 and not (out / "articles_metadata.parquet").exists()


def test_failed_gate_writes_nothing(env):
    raw, out, _ = env
    write_articles(raw / "articles.csv", ARTICLES[:2] + [dict(ARTICLES[2], article_id=tc.A)])  # duplicate key
    assert run(env) == 1 and not (out / "articles_metadata.parquet").exists()


def test_unparseable_integer_writes_nothing(env):
    raw, out, _ = env
    bad = [dict(ARTICLES[0], product_type_no="abc")] + ARTICLES[1:]
    write_articles(raw / "articles.csv", bad)
    assert run(env) == 1 and not (out / "articles_metadata.parquet").exists()


def test_gate_failing_after_counts_were_built_still_blocks(env):
    """Counts and articles are fine, but the raw data now fails the gate: nothing may be written."""
    raw, out, _ = env
    tc.write_transactions(raw / "transactions_train.csv", tc.ROWS + [("2020-01-04", "c1", "0000000999", "0.05", "1")])
    assert run(env) == 1 and not (out / "articles_metadata.parquet").exists()


def test_failed_rebuild_removes_the_old_manifest(env, monkeypatch):
    _, out, _ = env
    assert run(env) == 0
    manifest = out / "articles_metadata.manifest.json"
    assert manifest.exists()

    def boom(*args, **kwargs):
        raise cn.CanonicalError("disk full")

    monkeypatch.setattr(cn, "write_parquet_verified", boom)
    assert run(env) == 1 and not manifest.exists()
    assert am.main(["--output-dir", str(out), "--verify-only"]) == 1


def test_bad_raw_dir_is_configuration_error(tmp_path):
    assert am.main(["--raw-dir", str(tmp_path / "nope"), "--output-dir", str(tmp_path), "--gate-output-dir", str(tmp_path / "g")]) == 2


# ------------------------------------------------------------- verification
def test_verify_only_passes_and_detects_tampering(env):
    _, out, gate_dir = env
    assert run(env) == 0
    args = ["--output-dir", str(out), "--verify-only"]
    assert am.main(args) == 0
    p = out / "articles_metadata.parquet"
    pl.read_parquet(p).with_columns(pl.lit("zzz").alias("prod_name")).write_parquet(p)
    assert am.main(args) == 1


def test_verify_detects_counts_rebuilt_after_metadata(env):
    raw, out, gate_dir = env
    assert run(env) == 0
    tc.write_transactions(raw / "transactions_train.csv", tc.ROWS + [("2020-01-04", "c9", tc.A, "0.05", "1")])
    assert cn.main(["--raw-dir", str(raw), "--output-dir", str(out), "--gate-output-dir", gate_dir]) == 0
    checks = am.verify_output(out / "articles_metadata.parquet", out / "articles_metadata.manifest.json", out / "article_day_counts.manifest.json")
    assert [c["name"] for c in checks if not c["ok"]] == ["built_from_current_counts"]


def test_read_verified_returns_table_and_rejects_garbage(env):
    _, out, _ = env
    assert run(env) == 0
    mp = out / "articles_metadata.manifest.json"
    assert am.read_verified(mp, out / "article_day_counts.manifest.json").height == 4
    (out / "articles_metadata.parquet").write_bytes(b"not parquet")
    with pytest.raises(cn.CanonicalError):
        am.read_verified(mp)


def test_verify_only_fails_when_files_missing(tmp_path):
    assert am.main(["--output-dir", str(tmp_path), "--verify-only"]) == 1


# ------------------------------------------------------------- unit checks
def good():
    table = pl.DataFrame({
        "article_id": [tc.A, tc.B], "detail_desc": ["x", None], "prod_name": ["a", "b"], "product_code": [1, 2],
    }).with_columns(pl.col("detail_desc").is_null().alias("detail_desc_missing"))
    return table, {"csv_rows": 2, "unparseable_integers": {}}


def failed(table, facts, counted):
    return [c["name"] for c in am.run_checks(table, facts, pl.Series(counted, dtype=pl.String)) if not c["ok"]]


def test_checks_pass_on_good_table():
    table, facts = good()
    assert failed(table, facts, [tc.A]) == []


def test_checks_detect_each_problem():
    table, facts = good()
    assert failed(table, facts, [tc.A, "0000000999"]) == ["every_counted_article_has_metadata"]
    assert failed(table, {**facts, "csv_rows": 3}, [tc.A]) == ["rows_match_csv"]
    assert failed(table, {**facts, "unparseable_integers": {"department_no": 2}}, [tc.A]) == ["integer_columns_parse"]
    dup = table.with_columns(pl.lit(tc.A).alias("article_id"))
    assert failed(dup, facts, [tc.A]) == ["key_present_unique_10_chars"]
    short = table.with_columns(pl.Series("article_id", ["101", tc.B]))
    assert failed(short, facts, [tc.B]) == ["key_present_unique_10_chars"]
    blank = table.with_columns(pl.Series("prod_name", ["", "b"]))
    assert failed(blank, facts, [tc.A]) == ["no_blank_text_left"]
    flag = table.with_columns(pl.Series("detail_desc_missing", [True, True]))
    assert failed(flag, facts, [tc.A]) == ["missing_flag_consistent"]


# ----------------------------------------------------------------- settings
def test_settings_validation_and_config_section():
    assert am.settings(None)["rare_category_articles"] == 10
    with pytest.raises(ValueError):
        am.settings({"article_metadata": {"rare_category_articles": 0}})
    assert set(load_yaml(DEFAULT_DATA_CONFIG)["article_metadata"]) == set(am.DEFAULTS)


def test_default_report_columns_exist_in_articles_schema():
    spec = load_yaml(DEFAULT_DATA_CONFIG)["files"]["articles.csv"]["columns"]
    assert set(am.DEFAULTS["report_columns"]) <= set(spec)
