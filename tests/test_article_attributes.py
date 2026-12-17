"""Tests for hm_forecast.features.article_attributes (synthetic data only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hm_forecast.data import article_metadata as am
from hm_forecast.features import article_attributes as aa
from hm_forecast.text import embed_texts as et

DIM = 6


class FakeEncoder:
    model_name = "fake/model"
    max_seq_length = 256
    dim = DIM

    def encode(self, texts, batch_size):
        out = []
        for t in texts:
            v = np.random.default_rng(int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "big")).normal(size=DIM)
            out.append(v / np.linalg.norm(v))
        return np.array(out, dtype=np.float32)

    def token_lengths(self, texts):
        return np.array([len(t.split()) + 2 for t in texts])


def metadata_frame(n=8) -> pl.DataFrame:
    """Small stand-in for articles_metadata.parquet (same columns and types for what this step reads)."""
    ids = [f"{i:010d}" for i in range(100, 100 + n)]
    desc = ["Jersey top", "Jersey  top", None, "Soft socks", None, "Soft socks", "Lined trousers", "Wool coat"][:n]
    norm = [et.normalize_text(d) for d in desc]
    return pl.DataFrame({
        "article_id": ids,
        "product_code": [100 + i // 2 for i in range(n)],
        "product_type_no": [253, 253, 302, None, 302, 273, 273, 253][:n],
        "product_group_name": ["Garment Upper body", "Garment Upper body", "Socks & Tights", "Socks & Tights", None, "Garment Lower body", "Garment Lower body", "Garment Upper body"][:n],
        "graphical_appearance_no": [1010016, 1010016, 1010001, 1010001, 1010016, 1010017, 1010017, 1010016][:n],
        "colour_group_code": [9, 9, 10, 10, 9, 13, 13, 9][:n],
        "perceived_colour_value_id": [4, 4, 3, 3, 4, 2, 2, 4][:n],
        "perceived_colour_master_id": [5, 5, 9, 9, 5, 2, 2, 5][:n],
        "department_no": [1676, 1676, 1339, 1339, 1676, 1500, 1500, 1676][:n],
        "index_code": ["A", "A", "B", "B", "A", "C", "C", "A"][:n],
        "index_group_no": [1, 1, 1, 1, 1, 2, 2, 1][:n],
        "section_no": [16, 16, 61, 61, 16, 62, 62, 16][:n],
        "garment_group_no": [1002, 1002, 1021, 1021, 1002, 1005, 1005, 1002][:n],
        "detail_desc": desc,
        "detail_desc_missing": [d is None for d in desc],
    }, schema_overrides={c: pl.Int32 for c in ("product_code", "product_type_no", "graphical_appearance_no", "colour_group_code",
                                               "perceived_colour_value_id", "perceived_colour_master_id", "department_no",
                                               "index_group_no", "section_no", "garment_group_no")})


def mapping_for(meta: pl.DataFrame, texts: list[str]) -> pl.DataFrame:
    idx = {t: i for i, t in enumerate(texts)}
    norm = [et.normalize_text(d) for d in meta["detail_desc"].to_list()]
    return pl.DataFrame({"article_id": meta["article_id"], "text_id": [idx[s] if s is not None else None for s in norm],
                         "has_text": [s is not None for s in norm]},
                        schema={"article_id": pl.String, "text_id": pl.Int32, "has_text": pl.Boolean})


@pytest.fixture()
def meta():
    return metadata_frame()


@pytest.fixture()
def env(tmp_path, meta, monkeypatch):
    """Metadata manifest + a real embedding output built with the fake encoder."""
    manifest = tmp_path / "articles_metadata.manifest.json"
    manifest.write_text('{"file": "articles_metadata.parquet"}')
    csv = tmp_path / "articles.csv"
    csv.write_text("article_id,detail_desc\n" + "\n".join(
        f'{a},{"" if d is None else chr(34) + d + chr(34)}' for a, d in zip(meta["article_id"], meta["detail_desc"])) + "\n")
    emb_dir = tmp_path / "emb"
    table = et.prepare_texts(et.read_articles(csv))
    et.build_output(table, FakeEncoder(), emb_dir, csv)
    state = {"meta": meta}
    monkeypatch.setattr(am, "read_verified", lambda path, counts_manifest_path=None: state["meta"])
    return {"tmp": tmp_path, "manifest": manifest, "emb": emb_dir, "out": tmp_path / "attrs", "csv": csv, "state": state, "table": table}


def built(env, meta):
    link = aa.read_text_link(env["emb"])
    return aa.build_attributes(meta, link.mapping), link


# ---------------------------------------------------------------- building


def test_build_by_hand(env, meta):
    attrs, link = built(env, meta)
    t = attrs.table
    assert t.columns[:3] == ["article_id", "article_idx", "product_code"] and dict(t.schema) == aa.TABLE_SCHEMA
    assert t["article_idx"].to_list() == list(range(8))
    # vocabularies: sorted distinct non-null values; codes start at 1; 0 = unknown
    assert attrs.vocab["product_type_no"] == [253, 273, 302]
    assert t["cat_product_type_no"].to_list() == [1, 1, 3, 0, 3, 2, 2, 1]  # row 3 had no value -> unknown
    assert attrs.vocab["product_group_name"] == ["Garment Lower body", "Garment Upper body", "Socks & Tights"]
    assert t["cat_product_group_name"].to_list() == [2, 2, 3, 3, 0, 1, 1, 2]
    assert attrs.vocab["index_code"] == ["A", "B", "C"] and t["cat_index_code"].to_list() == [1, 1, 2, 2, 1, 3, 3, 1]
    # text link: 0 for missing, text_id + 1 otherwise; same text -> same index
    assert t["has_text"].to_list() == [True, True, False, True, False, True, True, True]
    assert link.texts == ["Jersey top", "Lined trousers", "Soft socks", "Wool coat"]
    assert t["text_index"].to_list() == [1, 1, 0, 3, 0, 3, 2, 4]


def test_row_order_of_the_inputs_does_not_matter(env, meta):
    attrs, link = built(env, meta)
    shuffled = meta.sample(fraction=1.0, shuffle=True, seed=3)
    other = aa.build_attributes(shuffled, link.mapping.sample(fraction=1.0, shuffle=True, seed=5))
    assert other.table.equals(attrs.table) and other.vocab == attrs.vocab


def test_vocabulary_ignores_nothing_and_merges_nothing(env, meta):
    attrs, _ = built(env, meta)
    for col in aa.CATEGORICAL_COLUMNS:
        assert attrs.vocab[col] == sorted({v for v in meta[col].to_list() if v is not None})


@pytest.mark.parametrize("drop", ["detail_desc", "department_no", "detail_desc_missing"])
def test_missing_metadata_columns_are_refused(env, meta, drop):
    link = aa.read_text_link(env["emb"])
    with pytest.raises(aa.AttributesError):
        aa.build_attributes(meta.drop(drop), link.mapping)


def test_inconsistent_inputs_are_refused(env, meta):
    link = aa.read_text_link(env["emb"])
    with pytest.raises(aa.AttributesError):  # different articles
        aa.build_attributes(meta.head(7), link.mapping)
    with pytest.raises(aa.AttributesError):  # duplicate id
        aa.build_attributes(pl.concat([meta, meta.head(1)]), link.mapping)
    bad = link.mapping.with_columns(has_text=pl.lit(True))  # has_text True although text_id is null
    with pytest.raises(aa.AttributesError):
        aa.build_attributes(meta, bad)
    with pytest.raises(aa.AttributesError):
        aa.build_attributes(meta, link.mapping.drop("text_id"))


def test_category_stats_by_hand(env, meta):
    attrs, _ = built(env, meta)
    row = {r["column"]: r for r in aa.category_stats(attrs)}["product_type_no"]
    assert (row["n_codes"], row["n_unknown"], row["smallest"], row["largest"]) == (4, 1, 2, 3)
    assert row["n_rare"] == 3 and row["articles_in_rare"] == 7  # every known category has fewer than RARE_BELOW articles here


# ---------------------------------------------------------------- the text matrix


def test_text_matrix_has_a_zero_row_and_lines_up_with_text_index(env, meta):
    attrs, link = built(env, meta)
    matrix = aa.read_text_matrix(env["emb"])
    assert matrix.shape == (len(link.texts) + 1, DIM) and matrix.dtype == np.float32 and not matrix[0].any()
    enc = FakeEncoder()
    for desc, idx in zip(meta["detail_desc"].to_list(), attrs.table["text_index"].to_list()):
        s = et.normalize_text(desc)
        if s is None:
            assert idx == 0
        else:
            assert np.allclose(matrix[idx], enc.encode([s], 1)[0], atol=1e-6)


def test_embedding_files_are_checked_before_use(env):
    p = env["emb"] / et.EMB_FILE
    data = bytearray(p.read_bytes())
    data[-1] ^= 1
    p.write_bytes(bytes(data))
    for fn in (aa.read_text_link, aa.read_text_matrix):
        with pytest.raises(aa.AttributesError):
            fn(env["emb"])
    with pytest.raises(aa.AttributesError):
        aa.read_text_link(env["tmp"] / "nowhere")


# ---------------------------------------------------------------- content checks


def test_content_checks_pass_on_a_clean_build(env, meta):
    attrs, link = built(env, meta)
    checks = aa.content_checks(attrs, meta, link)
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]


def failed_names(attrs, meta, link):
    return {c["name"] for c in aa.content_checks(attrs, meta, link) if not c["ok"]}


def test_content_checks_notice_damage(env, meta):
    attrs, link = built(env, meta)
    t = attrs.table
    shifted = t.with_columns(cat_department_no=pl.col("cat_department_no") + 1)
    assert {"codes_in_range", "codes_decode_to_metadata"} & failed_names(aa.Attributes(shifted, attrs.vocab), meta, link)
    swapped = t.with_columns(cat_section_no=pl.col("cat_section_no").reverse())
    assert "codes_decode_to_metadata" in failed_names(aa.Attributes(swapped, attrs.vocab), meta, link)
    no_unknown = t.with_columns(cat_product_type_no=pl.when(pl.col("cat_product_type_no") == 0).then(1).otherwise(pl.col("cat_product_type_no")))
    assert "unknown_only_for_missing" in failed_names(aa.Attributes(no_unknown, attrs.vocab), meta, link)
    off_by_one = t.with_columns(text_index=pl.when(pl.col("text_index") > 0).then(pl.col("text_index") % 4 + 1).otherwise(0))
    assert "text_matches_description" in failed_names(aa.Attributes(off_by_one, attrs.vocab), meta, link)
    flagged = t.with_columns(has_text=pl.lit(True))
    assert "text_index_rule" in failed_names(aa.Attributes(flagged, attrs.vocab), meta, link)
    reordered = t.reverse()
    assert {"one_row_per_article", "article_idx_is_position"} & failed_names(aa.Attributes(reordered, attrs.vocab), meta, link)
    bad_vocab = dict(attrs.vocab, index_code=["C", "B", "A"])
    assert "codes_in_range" in failed_names(aa.Attributes(t, bad_vocab), meta, link)
    wrong_meta = meta.with_columns(detail_desc_missing=pl.lit(False))
    assert "missing_text_agrees_with_metadata" in failed_names(attrs, wrong_meta, link)
    long_idx = t.with_columns(text_index=pl.col("text_index") + 50)
    assert "text_index_rule" in failed_names(aa.Attributes(long_idx, attrs.vocab), meta, link)


# ---------------------------------------------------------------- write and verify


def write(env, meta, overwrite=False):
    attrs, link = built(env, meta)
    return aa.write_output(attrs, env["out"], env["manifest"], link, overwrite), attrs


def vfail(env):
    return {c["name"] for c in aa.verify_output(env["out"], env["manifest"], env["emb"]) if not c["ok"]}


def rewrite_sha(env, name):
    m = json.loads((env["out"] / aa.MANIFEST_FILE).read_text())
    m["files"][name] = {"bytes": (env["out"] / name).stat().st_size, "sha256": et.sha256_file(env["out"] / name)}
    (env["out"] / aa.MANIFEST_FILE).write_text(json.dumps(m))


def test_write_then_verify_passes_and_the_files_are_as_documented(env, meta):
    manifest, attrs = write(env, meta)
    checks = aa.verify_output(env["out"], env["manifest"], env["emb"])
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]
    assert sorted(p.name for p in env["out"].iterdir()) == sorted([*aa.OUTPUT_FILES, aa.MANIFEST_FILE])
    assert manifest["counts"]["n_articles"] == 8 and manifest["counts"]["n_without_text"] == 2
    assert manifest["counts"]["n_codes"]["product_type_no"] == 4
    vocab = json.loads((env["out"] / aa.VOCAB_FILE).read_text())
    assert vocab["unknown_code"] == 0 and vocab["columns"]["index_code"] == {"n_codes": 4, "values": ["A", "B", "C"]}
    assert pl.read_parquet(env["out"] / aa.TABLE_FILE).equals(attrs.table)


def test_existing_output_is_not_overwritten_without_the_flag(env, meta):
    write(env, meta)
    with pytest.raises(aa.AttributesError):
        write(env, meta)
    write(env, meta, overwrite=True)
    assert not vfail(env)


def test_verify_notices_a_changed_byte(env, meta):
    write(env, meta)
    p = env["out"] / aa.TABLE_FILE
    data = bytearray(p.read_bytes())
    data[-1] ^= 1
    p.write_bytes(bytes(data))
    assert "files_sha256" in vfail(env)


def test_verify_notices_changed_sources(env, meta):
    write(env, meta)
    env["manifest"].write_text('{"file": "something else"}')
    assert "metadata_unchanged" in vfail(env)
    env["manifest"].write_text('{"file": "articles_metadata.parquet"}')
    assert not vfail(env)
    m = json.loads((env["emb"] / et.MANIFEST_FILE).read_text())
    m["created_utc"] = "2000-01-01T00:00:00+00:00"
    (env["emb"] / et.MANIFEST_FILE).write_text(json.dumps(m))
    assert "text_embeddings_unchanged" in vfail(env)


def test_verify_notices_changed_metadata_content(env, meta):
    write(env, meta)
    # new values with the same ranking: the codes stay, the vocabulary no longer decodes to the metadata
    env["state"]["meta"] = meta.with_columns(department_no=pl.col("department_no") + 1)
    assert {"vocab_equals_rebuild", "codes_decode_to_metadata"} <= vfail(env) and "table_equals_rebuild" not in vfail(env)
    # a different assignment of values to articles: the codes themselves change
    env["state"]["meta"] = meta.with_columns(department_no=pl.col("department_no").reverse())
    assert "table_equals_rebuild" in vfail(env)


def test_verify_notices_a_consistent_looking_but_wrong_table(env, meta):
    write(env, meta)
    t = pl.read_parquet(env["out"] / aa.TABLE_FILE)
    t.with_columns(text_index=pl.col("text_index").reverse()).write_parquet(env["out"] / aa.TABLE_FILE)
    rewrite_sha(env, aa.TABLE_FILE)  # the manifest is made to agree, so only the content checks can catch it
    assert {"table_equals_rebuild"} <= vfail(env)


def test_verify_notices_a_changed_vocabulary(env, meta):
    write(env, meta)
    v = json.loads((env["out"] / aa.VOCAB_FILE).read_text())
    v["columns"]["index_code"]["values"] = ["A", "B", "Z"]
    (env["out"] / aa.VOCAB_FILE).write_text(json.dumps(v))
    rewrite_sha(env, aa.VOCAB_FILE)
    assert "vocab_equals_rebuild" in vfail(env)


def test_verify_notices_stray_files_and_a_missing_manifest(env, meta):
    write(env, meta)
    (env["out"] / "extra.txt").write_text("x")
    assert "no_unlisted_files" in vfail(env)
    (env["out"] / aa.MANIFEST_FILE).unlink()
    assert "manifest_readable" in vfail(env)


# ---------------------------------------------------------------- command line


def run(args, capsys):
    code = aa.main(args)
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def cli_args(env, *extra):
    return ["--metadata-manifest", str(env["manifest"]), "--embeddings-dir", str(env["emb"]), "--output-dir", str(env["out"]), *extra]


def test_cli_dry_run_write_verify(env, capsys):
    code, out, _ = run(cli_args(env), capsys)
    assert code == 0 and "dry run, nothing written" in out and "product_type_no" in out and not env["out"].exists()
    code, out, _ = run(cli_args(env, "--write"), capsys)
    assert code == 0 and "RESULT: all checks passed" in out and (env["out"] / aa.MANIFEST_FILE).exists()
    code, out, _ = run(cli_args(env, "--verify"), capsys)
    assert code == 0 and "table_equals_rebuild" in out
    code, _, err = run(cli_args(env, "--write"), capsys)
    assert code == 2 and "already holds" in err
    (env["out"] / aa.TABLE_FILE).write_bytes(b"x")
    code, out, _ = run(cli_args(env, "--verify"), capsys)
    assert code == 1 and "CHECKS FAILED" in out


def test_cli_exit_2_and_exclusive_modes(env, capsys):
    assert run(["--embeddings-dir", str(env["tmp"] / "none"), "--metadata-manifest", str(env["manifest"])], capsys)[0] == 2
    assert run(cli_args(env, "--verify"), capsys)[0] == 1  # nothing written yet: manifest unreadable is a failed check
    with pytest.raises(SystemExit):
        aa.main(["--write", "--verify"])


def test_cli_refuses_inconsistent_sources_before_writing(env, capsys):
    env["state"]["meta"] = env["state"]["meta"].with_columns(detail_desc_missing=pl.lit(False))
    code, out, _ = run(cli_args(env, "--write"), capsys)
    assert code == 1 and "NOT written" in out and not env["out"].exists()
