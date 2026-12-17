"""Tests for hm_forecast.text.embed_texts (synthetic data and a fake encoder; no model is downloaded)."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from hm_forecast.text import embed_texts as et

DIM = 8


class FakeEncoder:
    """Deterministic stand-in: the vector of a text depends only on the text (like a real model)."""

    model_name = "fake/model"
    max_seq_length = 6
    dim = DIM

    def __init__(self):
        self.calls = []

    def encode(self, texts, batch_size):
        self.calls.append(list(texts))
        out = []
        for t in texts:
            seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "big")
            v = np.random.default_rng(seed).normal(size=DIM)
            out.append(v / np.linalg.norm(v))
        return np.array(out, dtype=np.float32)

    def token_lengths(self, texts):
        return np.array([len(t.split()) + 2 for t in texts])


ROWS = [  # article_id, detail_desc
    ("0000000001", "Jersey top with narrow shoulder straps."),
    ("0000000002", "Jersey   top with\nnarrow shoulder straps. "),  # same text after normalisation
    ("0000000003", "Soft cotton socks"),
    ("0000000004", None),
    ("0000000005", "   "),
    ("0000000006", "Soft cotton socks"),
    ("0000000007", "A very long description that certainly has more than six words in it"),
    ("0000000008", "Lined trousers"),
]


def write_csv(path: Path, rows=ROWS) -> Path:
    def q(v):
        return "" if v is None else '"' + v.replace('"', '""') + '"'

    path.write_text("article_id,prod_name,detail_desc\n" + "\n".join(f"{a},x,{q(d)}" for a, d in rows) + "\n", encoding="utf-8")
    return path


@pytest.fixture()
def csv(tmp_path) -> Path:
    return write_csv(tmp_path / "articles.csv")


@pytest.fixture()
def table(csv):
    return et.prepare_texts(et.read_articles(csv))


# ---------------------------------------------------------------- the text rule


@pytest.mark.parametrize(
    "raw, want",
    [(None, None), ("", None), ("   ", None), ("\n\t ", None), ("\u00a0", None), ("a  b", "a b"), (" a\nb\t c ", "a b c"),
     ("Soft Cotton", "Soft Cotton"), ("x\u00a0y", "x y")],
)
def test_normalize_text(raw, want):
    assert et.normalize_text(raw) == want
    assert et.normalize_text(et.normalize_text(raw)) == et.normalize_text(raw)


def test_read_articles_keeps_ids_as_text_and_sorts(tmp_path):
    p = write_csv(tmp_path / "a.csv", [("0000000009", "b"), ("0000000001", "a")])
    df = et.read_articles(p)
    assert df["article_id"].to_list() == ["0000000001", "0000000009"] and df.schema["article_id"] == pl.String


@pytest.mark.parametrize(
    "rows",
    [[("0000000001", "a"), ("0000000001", "b")], [("000001", "a")], [("00000000012", "a")]],
)
def test_read_articles_refuses_bad_ids(tmp_path, rows):
    with pytest.raises(et.EmbedError):
        et.read_articles(write_csv(tmp_path / "a.csv", rows))


def test_read_articles_refuses_a_missing_file_and_a_missing_column(tmp_path):
    with pytest.raises(et.EmbedError):
        et.read_articles(tmp_path / "nope.csv")
    p = tmp_path / "b.csv"
    p.write_text("article_id,prod_name\n0000000001,x\n", encoding="utf-8")
    with pytest.raises(et.EmbedError):
        et.read_articles(p)


def test_prepare_texts_by_hand(table):
    assert table.texts == ["A very long description that certainly has more than six words in it", "Jersey top with narrow shoulder straps.",
                           "Lined trousers", "Soft cotton socks"]
    ids = dict(zip(table.mapping["article_id"], table.mapping["text_id"]))
    assert ids == {"0000000001": 1, "0000000002": 1, "0000000003": 3, "0000000004": None, "0000000005": None,
                   "0000000006": 3, "0000000007": 0, "0000000008": 2}
    has = dict(zip(table.mapping["article_id"], table.mapping["has_text"]))
    assert [a for a, v in has.items() if not v] == ["0000000004", "0000000005"]
    s = table.stats
    assert (s["n_articles"], s["n_missing"], s["n_with_text"]) == (8, 2, 6)
    assert (s["n_unique_raw"], s["n_unique"], s["n_changed_by_normalisation"]) == (5, 4, 1)
    assert s["max_articles_sharing_a_text"] == 2


def test_text_ids_do_not_depend_on_the_row_order(tmp_path):
    a = et.prepare_texts(et.read_articles(write_csv(tmp_path / "a.csv", ROWS)))
    b = et.prepare_texts(et.read_articles(write_csv(tmp_path / "b.csv", ROWS[::-1])))
    assert a.texts == b.texts and a.mapping.equals(b.mapping) and a.texts_sha256 == b.texts_sha256


def test_limit_keeps_the_first_articles_by_id(csv):
    t = et.prepare_texts(et.read_articles(csv), limit=3)
    assert t.stats["n_articles"] == 3 and t.texts == ["Jersey top with narrow shoulder straps.", "Soft cotton socks"]
    for bad in (0, -1, 1.5, True):
        with pytest.raises(et.EmbedError):
            et.prepare_texts(et.read_articles(csv), limit=bad)


def test_every_text_is_used_and_checks_pass(table):
    assert all(c["ok"] for c in et.prepare_checks(table))


def test_all_missing_gives_no_texts(tmp_path):
    t = et.prepare_texts(et.read_articles(write_csv(tmp_path / "a.csv", [("0000000001", None), ("0000000002", " ")])))
    assert t.texts == [] and t.stats["n_missing"] == 2 and all(c["ok"] for c in et.prepare_checks(t))


def test_hash_is_order_and_boundary_sensitive():
    assert et.texts_sha256(["ab", "c"]) != et.texts_sha256(["a", "bc"])
    assert et.texts_sha256(["a", "b"]) != et.texts_sha256(["b", "a"])
    assert et.texts_sha256(["a"]) != et.texts_sha256(["a "])
    assert et.texts_sha256(["x"]) == et.texts_sha256(["x"])


def test_token_stats():
    s = et.token_stats(np.array([3, 6, 7, 10]), 6)
    assert (s["n_truncated"], s["share_truncated"], s["tokens_max"]) == (2, 0.5, 10)
    assert et.token_stats(np.array([]), 6)["n_truncated"] == 0


# ---------------------------------------------------------------- embedding and resuming


def test_embed_all_matches_direct_encoding_and_is_chunk_invariant(tmp_path, table):
    enc = FakeEncoder()
    direct = enc.encode(table.texts, 64)
    for k, chunk in enumerate((1, 3, 100)):
        got = et.embed_all(table.texts, enc, tmp_path / f"w{k}", batch_size=2, chunk_size=chunk)
        assert got.shape == (4, DIM) and got.dtype == np.float32 and np.array_equal(got, direct)


def test_embed_all_resumes_and_reuses_finished_chunks(tmp_path, table):
    enc = FakeEncoder()
    et.embed_all(table.texts[:2] + table.texts[2:], enc, tmp_path / "w", chunk_size=2)
    enc2 = FakeEncoder()
    again = et.embed_all(table.texts, enc2, tmp_path / "w", chunk_size=2)
    assert enc2.calls == [] and again.shape == (4, DIM)
    (tmp_path / "w" / "chunk_00001.npy").unlink()
    enc3 = FakeEncoder()
    et.embed_all(table.texts, enc3, tmp_path / "w", chunk_size=2)
    assert enc3.calls == [table.texts[2:4]]


def test_a_damaged_chunk_is_encoded_again(tmp_path, table):
    et.embed_all(table.texts, FakeEncoder(), tmp_path / "w", chunk_size=2)
    bad = np.full((2, DIM), np.nan, dtype=np.float32)
    np.save(tmp_path / "w" / "chunk_00000.npy", bad)
    (tmp_path / "w" / "chunk_00001.npy").write_bytes(b"not an npy file")
    enc = FakeEncoder()
    got = et.embed_all(table.texts, enc, tmp_path / "w", chunk_size=2)
    assert len(enc.calls) == 2 and np.isfinite(got).all()


def test_leftover_work_for_other_texts_is_refused(tmp_path, table):
    et.embed_all(table.texts, FakeEncoder(), tmp_path / "w", chunk_size=2)
    with pytest.raises(et.EmbedError):
        et.embed_all(table.texts + ["one more"], FakeEncoder(), tmp_path / "w", chunk_size=2)


def test_bad_sizes_and_a_misshaped_encoder_are_refused(tmp_path, table):
    for kw in ({"batch_size": 0}, {"chunk_size": 0}, {"chunk_size": True}):
        with pytest.raises(et.EmbedError):
            et.embed_all(table.texts, FakeEncoder(), tmp_path / "w", **kw)

    class Wrong(FakeEncoder):
        def encode(self, texts, batch_size):
            return super().encode(texts, batch_size)[:-1]

    with pytest.raises(et.EmbedError):
        et.embed_all(table.texts, Wrong(), tmp_path / "w2")


# ---------------------------------------------------------------- build and verify


@pytest.fixture()
def built(tmp_path, csv, table):
    out = tmp_path / "out"
    manifest = et.build_output(table, FakeEncoder(), out, csv)
    return {"out": out, "csv": csv, "manifest": manifest, "table": table}


def failed(out, csv):
    return {c["name"] for c in et.verify_output(out, csv) if not c["ok"]}


def test_build_then_verify_passes_and_leaves_no_work_files(built):
    checks = et.verify_output(built["out"], built["csv"])
    assert all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]
    assert sorted(p.name for p in built["out"].iterdir()) == sorted([*et.OUTPUT_FILES, et.MANIFEST_FILE])
    m = built["manifest"]
    assert m["embedding"]["shape"] == [4, DIM] and m["counts"]["n_missing"] == 2 and m["tokens"]["n_truncated"] == 2
    assert m["source"]["sha256"] == et.sha256_file(built["csv"]) and m["missing_rule"] == et.MISSING_RULE


def test_stored_files_have_the_documented_layout(built):
    texts = pl.read_parquet(built["out"] / et.TEXTS_FILE)
    mapping = pl.read_parquet(built["out"] / et.MAP_FILE)
    assert texts.columns == ["text_id", "text", "n_chars"] and mapping.columns == ["article_id", "text_id", "has_text"]
    assert mapping.schema["article_id"] == pl.String and mapping.height == 8
    emb = np.load(built["out"] / et.EMB_FILE)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-5)


def test_existing_output_is_not_overwritten_without_the_flag(built):
    with pytest.raises(et.EmbedError):
        et.build_output(built["table"], FakeEncoder(), built["out"], built["csv"])
    et.build_output(built["table"], FakeEncoder(), built["out"], built["csv"], overwrite=True)
    assert not failed(built["out"], built["csv"])


def test_nothing_to_embed_is_refused(tmp_path):
    p = write_csv(tmp_path / "a.csv", [("0000000001", None)])
    with pytest.raises(et.EmbedError):
        et.build_output(et.prepare_texts(et.read_articles(p)), FakeEncoder(), tmp_path / "o", p)


def rewrite_manifest_sha(out, name):
    m = json.loads((out / et.MANIFEST_FILE).read_text())
    m["files"][name] = {"bytes": (out / name).stat().st_size, "sha256": et.sha256_file(out / name)}
    (out / et.MANIFEST_FILE).write_text(json.dumps(m))


def test_verify_notices_a_changed_byte(built):
    p = built["out"] / et.EMB_FILE
    data = bytearray(p.read_bytes())
    data[-1] ^= 1
    p.write_bytes(bytes(data))
    assert "files_sha256" in failed(built["out"], built["csv"])


def test_verify_notices_a_changed_source_description(built):
    rows = [(a, "Different text" if a == "0000000008" else d) for a, d in ROWS]
    write_csv(built["csv"], rows)
    assert {"source_file_unchanged", "texts_match_source"} <= failed(built["out"], built["csv"])


def test_verify_notices_non_unit_vectors_and_zero_rows_and_nan(built):
    emb = np.load(built["out"] / et.EMB_FILE)
    for mutate, name in ((lambda e: e * 2, "embeddings_unit_length"), (lambda e: np.vstack([np.zeros((1, DIM), np.float32), e[1:]]), "no_zero_vectors"),
                         (lambda e: np.where(np.arange(e.size).reshape(e.shape) == 0, np.nan, e).astype(np.float32), "embeddings_finite")):
        et._save_npy_atomic(built["out"] / et.EMB_FILE, mutate(emb).astype(np.float32))
        rewrite_manifest_sha(built["out"], et.EMB_FILE)
        assert name in failed(built["out"], built["csv"]), name


def test_verify_notices_a_wrong_shape(built):
    emb = np.load(built["out"] / et.EMB_FILE)
    et._save_npy_atomic(built["out"] / et.EMB_FILE, emb[:-1])
    rewrite_manifest_sha(built["out"], et.EMB_FILE)
    assert "embedding_shape" in failed(built["out"], built["csv"])


def test_verify_notices_a_wrong_mapping_or_missing_flag(built):
    mp = pl.read_parquet(built["out"] / et.MAP_FILE)
    swapped = mp.with_columns(text_id=pl.col("text_id").reverse())
    et._write_parquet_atomic(swapped, built["out"] / et.MAP_FILE)
    rewrite_manifest_sha(built["out"], et.MAP_FILE)
    assert "mapping_matches_source" in failed(built["out"], built["csv"])
    flagged = mp.with_columns(has_text=pl.lit(True))
    et._write_parquet_atomic(flagged, built["out"] / et.MAP_FILE)
    rewrite_manifest_sha(built["out"], et.MAP_FILE)
    assert "missing_rule" in failed(built["out"], built["csv"])
    # same number of missing articles, but the flags sit on the wrong articles (3 has text, 4 has none)
    flip = {"0000000003": False, "0000000004": True}
    wrong = mp.with_columns(has_text=pl.struct("article_id", "has_text").map_elements(
        lambda r: flip.get(r["article_id"], r["has_text"]), return_dtype=pl.Boolean))
    et._write_parquet_atomic(wrong, built["out"] / et.MAP_FILE)
    rewrite_manifest_sha(built["out"], et.MAP_FILE)
    assert "missing_rule" in failed(built["out"], built["csv"])


def test_verify_notices_stray_files_and_a_missing_manifest(built):
    (built["out"] / "extra.txt").write_text("x")
    assert "no_unlisted_files" in failed(built["out"], built["csv"])
    (built["out"] / et.MANIFEST_FILE).unlink()
    assert "manifest_readable" in failed(built["out"], built["csv"])


def test_trial_runs_verify_against_the_same_first_articles(tmp_path, csv):
    t = et.prepare_texts(et.read_articles(csv), limit=3)
    out = tmp_path / "trial"
    et.build_output(t, FakeEncoder(), out, csv, limit=3)
    assert not failed(out, csv)


def test_alignment_check_catches_misaligned_rows(built):
    enc, emb, texts = FakeEncoder(), np.load(built["out"] / et.EMB_FILE), built["table"].texts
    assert et.alignment_check(texts, emb, enc)["ok"]
    assert not et.alignment_check(texts, emb[::-1].copy(), enc)["ok"]
    assert et.alignment_check([], np.zeros((0, DIM), np.float32), enc)["ok"]


def test_neighbour_examples(built):
    emb, texts = np.load(built["out"] / et.EMB_FILE), built["table"].texts
    ex = et.neighbour_examples(texts, emb, k=3)
    assert len(ex) == 3 and all(e["nearest"] != e["text"] and -1 <= e["cosine"] <= 1.0001 for e in ex)
    assert et.neighbour_examples(texts[:1], emb[:1]) == []


# ---------------------------------------------------------------- the real encoder wrapper (library faked)


def test_sentence_transformer_wrapper_calls_the_library_correctly(monkeypatch):
    seen = {}

    class FakeST:
        max_seq_length = 256
        tokenizer = staticmethod(lambda texts, **kw: {"input_ids": [[1] * (len(t.split()) + 2) for t in texts]})

        def __init__(self, name, **kw):
            seen["init"] = (name, kw)

        def encode(self, texts, **kw):
            seen["encode"] = kw
            return np.ones((len(texts), 5), dtype=np.float64)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST))
    enc = et.SentenceTransformerEncoder("m/x", revision="abc", device="cpu")
    assert seen["init"] == ("m/x", {"device": "cpu", "revision": "abc"}) and enc.dim == 5 and enc.max_seq_length == 256
    out = enc.encode(["a b", "c"], 32)
    assert out.dtype == np.float32 and out.shape == (2, 5)
    assert seen["encode"] == {"batch_size": 32, "show_progress_bar": False, "convert_to_numpy": True, "normalize_embeddings": True}
    assert list(enc.token_lengths(["a b", "c"])) == [4, 3]


def test_a_missing_library_gives_a_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(et.EmbedError, match="pip install sentence-transformers"):
        et.SentenceTransformerEncoder()


# ---------------------------------------------------------------- command line


def run(args, capsys):
    code = et.main(args, encoder_factory=FakeEncoder)
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def test_cli_dry_run_embed_and_verify(tmp_path, csv, capsys):
    out = tmp_path / "o"
    code, text, _ = run(["--articles-csv", str(csv)], capsys)
    assert code == 0 and "unique texts (normalised): 4" in text and "RESULT: all checks passed" in text
    code, text, _ = run(["--articles-csv", str(csv), "--tokens"], capsys)
    assert code == 0 and "texts cut by the limit : 2 of 4" in text
    code, text, _ = run(["--articles-csv", str(csv), "--embed", "--output-dir", str(out)], capsys)
    assert code == 0 and "alignment_spot_check" in text and "nearest-neighbour" in text
    code, text, _ = run(["--articles-csv", str(csv), "--verify", "--output-dir", str(out)], capsys)
    assert code == 0 and "RESULT: all checks passed" in text
    code, _, err = run(["--articles-csv", str(csv), "--embed", "--output-dir", str(out)], capsys)
    assert code == 2 and "already holds" in err
    (out / et.EMB_FILE).write_bytes(b"x")
    code, text, _ = run(["--articles-csv", str(csv), "--verify", "--output-dir", str(out)], capsys)
    assert code == 1 and "RESULT: CHECKS FAILED" in text


def test_cli_exit_2_cases(tmp_path, csv, capsys):
    assert run(["--articles-csv", str(tmp_path / "nope.csv")], capsys)[0] == 2
    assert run(["--config", str(tmp_path / "nope.yaml")], capsys)[0] == 2
    cfg = tmp_path / "local.yaml"
    cfg.write_text("other: 1\n")
    assert run(["--config", str(cfg)], capsys)[0] == 2
    assert run(["--articles-csv", str(csv), "--verify", "--output-dir", str(tmp_path / "none")], capsys)[0] == 2
    code, _, err = run(["--articles-csv", str(csv), "--embed", "--limit", "3"], capsys)
    assert code == 2 and "--limit" in err


def test_cli_reads_the_raw_dir_from_the_local_config(tmp_path, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    write_csv(raw / "articles.csv")
    cfg = tmp_path / "local.yaml"
    cfg.write_text(f'raw_data_dir: "{raw.as_posix()}"\n')
    assert run(["--config", str(cfg)], capsys)[0] == 0


def test_cli_modes_are_exclusive():
    with pytest.raises(SystemExit):
        et.main(["--embed", "--verify"])
