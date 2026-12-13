"""Tests for the D-011 split definitions and the readiness report. Synthetic data only.

Small calendar used by most tests (everything below can be checked by hand):

    data 2020-01-01 .. 2020-02-20 (51 days), horizon 3, lookback 5
    train_first_origin 2020-01-05, validation_target_start 2020-02-01, test_target_start 2020-02-11, target_end 2020-02-20

    split       origins                    target dates             n origins
    train       2020-01-05 .. 2020-01-28   2020-01-06 .. 2020-01-31   24
    validation  2020-01-31 .. 2020-02-07   2020-02-01 .. 2020-02-10    8
    test        2020-02-10 .. 2020-02-17   2020-02-11 .. 2020-02-20    8
    in no split 01-29, 01-30 and 02-08, 02-09 (their windows would cross a boundary)

Sales: article A has one row every day; article B has two rows on every 7th day (2020-01-01, 01-08, ...).
"""

import copy
import json
from datetime import date, timedelta

import polars as pl
import pytest
import yaml

from hm_forecast.config import DEFAULT_DATA_CONFIG, load_yaml
from hm_forecast.data import canonical as cn
from hm_forecast.data import splits as sp

import test_canonical as tc

SMALL = {
    "horizon_days": 3, "lookback_days": 5, "origin_step_days": 1,
    "train_first_origin": "2020-01-05", "validation_target_start": "2020-02-01",
    "test_target_start": "2020-02-11", "target_end": "2020-02-20",
}
D = date


def small_cfg(**override):
    return sp.settings({"splits": {**SMALL, **override}})


# --------------------------------------------------------------- definitions
def test_repo_config_reproduces_the_d011_table():
    cfg = sp.settings(load_yaml(DEFAULT_DATA_CONFIG))
    r = sp.split_ranges(cfg)
    assert (r["train"]["n_origins"], r["validation"]["n_origins"], r["test"]["n_origins"]) == (588, 50, 50)
    assert (r["train"]["first_origin"], r["train"]["last_origin"]) == (D(2018, 10, 17), D(2020, 5, 26))
    assert (r["validation"]["first_origin"], r["validation"]["last_origin"]) == (D(2020, 6, 2), D(2020, 7, 21))
    assert (r["test"]["first_origin"], r["test"]["last_origin"]) == (D(2020, 7, 28), D(2020, 9, 15))
    assert (r["validation"]["target_start"], r["validation"]["target_end"]) == (D(2020, 6, 3), D(2020, 7, 28))
    assert (r["test"]["target_start"], r["test"]["target_end"]) == (D(2020, 7, 29), D(2020, 9, 22))
    assert r["train"]["target_end"] == D(2020, 6, 2)
    assert (r["validation"]["target_end"] - r["validation"]["target_start"]).days + 1 == 56
    assert (r["test"]["target_end"] - r["test"]["target_start"]).days + 1 == 56


def test_repo_config_unassigned_origins():
    cfg = sp.settings(load_yaml(DEFAULT_DATA_CONFIG))
    un = sp.unassigned_origins(cfg)
    assert un[:6] == [D(2020, 5, 27) + timedelta(days=i) for i in range(6)]
    assert un[6:] == [D(2020, 7, 22) + timedelta(days=i) for i in range(6)]


def test_small_calendar_ranges_by_hand():
    r = sp.split_ranges(small_cfg())
    assert [(r[n]["first_origin"], r[n]["last_origin"], r[n]["n_origins"]) for n in sp.SPLITS] == [
        (D(2020, 1, 5), D(2020, 1, 28), 24), (D(2020, 1, 31), D(2020, 2, 7), 8), (D(2020, 2, 10), D(2020, 2, 17), 8)]
    assert [(r[n]["target_start"], r[n]["target_end"]) for n in sp.SPLITS] == [
        (D(2020, 1, 6), D(2020, 1, 31)), (D(2020, 2, 1), D(2020, 2, 10)), (D(2020, 2, 11), D(2020, 2, 20))]
    assert sp.unassigned_origins(small_cfg()) == [D(2020, 1, 29), D(2020, 1, 30), D(2020, 2, 8), D(2020, 2, 9)]


@pytest.mark.parametrize("origin,expected", [
    (D(2020, 1, 4), None), (D(2020, 1, 5), "train"), (D(2020, 1, 28), "train"), (D(2020, 1, 29), None), (D(2020, 1, 30), None),
    (D(2020, 1, 31), "validation"), (D(2020, 2, 7), "validation"), (D(2020, 2, 8), None), (D(2020, 2, 9), None),
    (D(2020, 2, 10), "test"), (D(2020, 2, 17), "test"), (D(2020, 2, 18), None), (D(2020, 3, 1), None),
])
def test_assign_origin_at_the_boundaries(origin, expected):
    assert sp.assign_origin(small_cfg(), origin) == expected


def test_target_windows_never_leave_their_split_and_never_overlap_across_splits():
    cfg = small_cfg()
    r = sp.split_ranges(cfg)
    used = {}
    for name in sp.SPLITS:
        targets = set()
        for o in sp.origins(cfg, name):
            lo, hi = sp.target_window(cfg, o)
            assert r[name]["target_start"] <= lo and hi <= r[name]["target_end"]
            targets.update(lo + timedelta(days=i) for i in range((hi - lo).days + 1))
        used[name] = targets
    assert not (used["train"] & used["validation"]) and not (used["validation"] & used["test"]) and not (used["train"] & used["test"])
    assert max(used["train"]) < min(used["validation"]) and max(used["validation"]) < min(used["test"])


def test_origin_step_is_respected():
    cfg = small_cfg(origin_step_days=2)
    train = sp.origins(cfg, "train")
    assert train[:3] == [D(2020, 1, 5), D(2020, 1, 7), D(2020, 1, 9)] and len(train) == 12
    assert sp.assign_origin(cfg, D(2020, 1, 6)) is None  # off the grid
    assert sp.assign_origin(cfg, D(2020, 1, 7)) == "train"
    assert sp.origins(cfg, "test") == [D(2020, 2, 10), D(2020, 2, 12), D(2020, 2, 14), D(2020, 2, 16)]


def test_dates_may_be_yaml_dates_or_strings():
    as_dates = {**SMALL, **{k: D.fromisoformat(SMALL[k]) for k in sp.DATE_KEYS}}
    assert sp.settings({"splits": as_dates}) == small_cfg()
    loaded = yaml.safe_load("splits:\n  " + "\n  ".join(f"{k}: {v}" for k, v in SMALL.items()))
    assert sp.settings(loaded) == small_cfg()


@pytest.mark.parametrize("config,message", [
    (None, "no 'splits' section"),
    ({"splits": {k: v for k, v in SMALL.items() if k != "target_end"}}, "missing"),
    ({"splits": {**SMALL, "target_end": "20/02/2020"}}, "not a date"),
    ({"splits": {**SMALL, "horizon_days": 0}}, "at least 1"),
    ({"splits": {**SMALL, "horizon_days": True}}, "at least 1"),
    ({"splits": {**SMALL, "horizon_days": 30}}, "no forecast origin"),
    ({"splits": {**SMALL, "validation_target_start": "2020-01-07"}}, "no forecast origin"),
])
def test_settings_rejects_bad_definitions(config, message):
    with pytest.raises(ValueError, match=message):
        sp.settings(config)


def test_definition_hash_is_stable_and_sensitive():
    assert sp.definition_sha256(small_cfg()) == sp.definition_sha256(small_cfg())
    assert sp.definition_sha256(small_cfg()) != sp.definition_sha256(small_cfg(target_end="2020-02-21"))
    assert sp.definition_sha256(small_cfg()) != sp.definition_sha256(small_cfg(horizon_days=4))


# ---------------------------------------------------------------- guarded access
def frame():
    start = D(2020, 1, 1)
    days = [start + timedelta(days=i) for i in range(51)]
    return pl.DataFrame({"article_id": [tc.A] * 51, "date": days, "n_events": pl.Series([1] * 51, dtype=pl.Int32)})


def test_filter_visible_cuts_at_each_splits_last_target_date():
    cfg, df = small_cfg(), frame()
    assert sp.filter_visible(df, cfg, "train")["date"].max() == D(2020, 1, 31)
    assert sp.filter_visible(df, cfg, "validation")["date"].max() == D(2020, 2, 10)
    assert sp.filter_visible(df, cfg, "test", allow_test=True)["date"].max() == D(2020, 2, 20)


def test_test_split_is_locked_by_default():
    with pytest.raises(sp.SplitLockedError):
        sp.filter_visible(frame(), small_cfg(), "test")
    with pytest.raises(sp.SplitLockedError):
        sp.filter_visible(frame(), small_cfg(), "test", allow_test=False)


def test_unknown_split_name_is_rejected():
    with pytest.raises(ValueError, match="unknown split"):
        sp.filter_visible(frame(), small_cfg(), "val")


def test_lock_is_checked_before_any_file_is_read(tmp_path):
    with pytest.raises(sp.SplitLockedError):
        sp.read_split_counts(tmp_path / "does_not_exist.json", small_cfg(), "test")


# -------------------------------------------------------------- end to end
def write_config(tmp_path, **override):
    config = copy.deepcopy(load_yaml(DEFAULT_DATA_CONFIG))
    config["splits"] = {**SMALL, **override}
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def make_rows():
    rows = []
    for d in range(51):
        day = (D(2020, 1, 1) + timedelta(days=d)).isoformat()
        rows.append((day, f"c{d}", tc.A, "0.05", "1"))
        if d % 7 == 0:
            rows += [(day, "cb1", tc.B, "0.05", "1"), (day, "cb2", tc.B, "0.05", "2")]
    return rows


@pytest.fixture
def env(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    tc.write_articles(raw / "articles.csv")
    tc.write_transactions(raw / "transactions_train.csv", make_rows())
    config_path = write_config(tmp_path)
    out = tmp_path / "processed"
    assert cn.main(["--raw-dir", str(raw), "--config", str(config_path), "--output-dir", str(out), "--gate-output-dir", str(tmp_path / "gate")]) == 0
    return raw, out, config_path, tmp_path


def run(env, *extra, config_path=None):
    _, out, cfg_path, _ = env
    return sp.main(["--config", str(config_path or cfg_path), "--output-dir", str(out), *extra])


def manifest_of(env):
    return json.loads((env[1] / sp.MANIFEST_FILE).read_text(encoding="utf-8"))


def test_readiness_report_matches_hand_computation(env):
    assert run(env) == 0
    m = manifest_of(env)
    s = m["splits"]
    assert [(s[n]["origins"], s[n]["first_origin"], s[n]["last_origin"]) for n in sp.SPLITS] == [
        (24, "2020-01-05", "2020-01-28"), (8, "2020-01-31", "2020-02-07"), (8, "2020-02-10", "2020-02-17")]
    # train targets 01-06..01-31: A 26 events; B on 01-08, 01-15, 01-22, 01-29 (2 each) = 8
    assert (s["train"]["target_days"], s["train"]["events"], s["train"]["article_days"], s["train"]["active_articles"]) == (26, 34, 30, 2)
    assert s["train"]["events_per_day"] == 1.3
    # validation targets 02-01..02-10: A 10 events; B on 02-05 (2) = 12
    assert (s["validation"]["target_days"], s["validation"]["events"], s["validation"]["article_days"]) == (10, 12, 11)
    assert m["unassigned_origins"] == ["2020-01-29", "2020-01-30", "2020-02-08", "2020-02-09"]
    assert all(c["ok"] for c in m["checks"]) and len(m["checks"]) == 8


def test_no_volume_figures_are_computed_for_the_test_period(env):
    assert run(env) == 0
    test = manifest_of(env)["splits"]["test"]
    assert set(test) == {"origins", "first_origin", "last_origin", "target_start", "target_end", "target_days", "volume_figures"}
    assert "withheld" in test["volume_figures"]


def test_manifest_links_counts_and_definition(env):
    assert run(env) == 0
    m = manifest_of(env)
    counts = json.loads((env[1] / "article_day_counts.manifest.json").read_text(encoding="utf-8"))
    assert m["inputs"]["counts_sha256"] == counts["output"]["sha256"]
    assert m["definition_sha256"] == sp.definition_sha256(small_cfg()) and m["definition"]["horizon_days"] == 3


def test_read_split_counts_for_train_never_loads_later_dates(env):
    manifest = env[1] / "article_day_counts.manifest.json"
    train = sp.read_split_counts(manifest, small_cfg(), "train")
    assert train["date"].max() == D(2020, 1, 31)
    assert sp.read_split_counts(manifest, small_cfg(), "validation")["date"].max() == D(2020, 2, 10)
    assert sp.read_split_counts(manifest, small_cfg(), "test", allow_test=True)["date"].max() == D(2020, 2, 20)
    with pytest.raises(sp.SplitLockedError):
        sp.read_split_counts(manifest, small_cfg(), "test")


def test_read_split_counts_rejects_tampered_counts(env):
    (env[1] / "article_day_counts.parquet").write_bytes(b"garbage")
    with pytest.raises(cn.CanonicalError):
        sp.read_split_counts(env[1] / "article_day_counts.manifest.json", small_cfg(), "train")


def test_requires_counts_first(tmp_path):
    config_path = write_config(tmp_path)
    assert sp.main(["--config", str(config_path), "--output-dir", str(tmp_path / "none")]) == 1


def test_trial_counts_are_rejected(env):
    p = env[1] / "article_day_counts.manifest.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m["trial"] = True
    p.write_text(json.dumps(m), encoding="utf-8")
    assert run(env) == 1 and not (env[1] / sp.MANIFEST_FILE).exists()


def test_data_not_matching_the_definition_writes_nothing(env):
    bad = write_config(env[3], target_end="2020-02-27")  # data ends 2020-02-20
    assert run(env, config_path=bad) == 1 and not (env[1] / sp.MANIFEST_FILE).exists()


def test_first_origin_inconsistent_with_lookback_is_caught(env):
    bad = write_config(env[3], train_first_origin="2020-01-07")  # data start + lookback - 1 is 01-05
    assert run(env, config_path=bad) == 1


def test_failed_rerun_removes_the_old_report(env):
    assert run(env) == 0 and (env[1] / sp.MANIFEST_FILE).exists()
    bad = write_config(env[3], target_end="2020-02-27")
    assert run(env, config_path=bad) == 1
    assert not (env[1] / sp.MANIFEST_FILE).exists()


def test_bad_config_is_configuration_error(tmp_path):
    config = load_yaml(DEFAULT_DATA_CONFIG)
    del config["splits"]
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert sp.main(["--config", str(path), "--output-dir", str(tmp_path)]) == 2


def test_verify_only_passes_then_detects_changes(env):
    assert run(env) == 0
    assert run(env, "--verify-only") == 0
    changed = write_config(env[3], target_end="2020-02-19")
    assert run(env, "--verify-only", config_path=changed) == 1  # definition no longer the recorded one


def test_verify_only_detects_counts_rebuilt_later(env):
    raw, out, config_path, tmp = env
    assert run(env) == 0
    tc.write_transactions(raw / "transactions_train.csv", make_rows() + [("2020-02-20", "cx", tc.A, "0.05", "1")])
    assert cn.main(["--raw-dir", str(raw), "--config", str(config_path), "--output-dir", str(out), "--gate-output-dir", str(tmp / "gate")]) == 0
    assert run(env, "--verify-only") == 1


def test_verify_only_fails_without_a_report(env):
    assert run(env, "--verify-only") == 1


def test_printed_report_has_result_line_and_withheld_note(env, capsys):
    assert run(env) == 0
    text = capsys.readouterr().out
    assert "RESULT: SPLITS READY" in text and "volume figures withheld" in text
    assert "origins in no split" in text and "4" in text


# ------------------------------------------------------------------ run_checks
def test_checks_detect_data_that_does_not_cover_the_definition():
    df = frame().filter(pl.col("date") <= D(2020, 2, 19))
    failed = [c["name"] for c in sp.run_checks(small_cfg(), df) if not c["ok"]]
    assert failed == ["data_range_matches_definition"]


def test_checks_detect_missing_calendar_dates():
    df = frame().filter(pl.col("date") != D(2020, 1, 20))
    failed = [c["name"] for c in sp.run_checks(small_cfg(), df) if not c["ok"]]
    assert failed == ["every_calendar_date_has_records"]


def test_checks_detect_an_origin_whose_window_crosses_a_boundary(monkeypatch):
    real = sp.origins
    monkeypatch.setattr(sp, "origins", lambda cfg, name: real(cfg, name) + ([D(2020, 1, 29)] if name == "train" else []))
    failed = [c["name"] for c in sp.run_checks(small_cfg(), frame()) if not c["ok"]]
    assert failed == ["no_target_window_crosses_a_boundary", "origins_map_back_to_their_split"]


def test_config_section_exists_in_repo_config():
    section = load_yaml(DEFAULT_DATA_CONFIG)["splits"]
    assert set(section) == set(sp.REQUIRED_KEYS)
