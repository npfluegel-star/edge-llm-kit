import json

from edgellm.finetune import data as d


def test_chat_record_shape():
    r = d.to_chat_record("hi", "hello", system="be terse")
    roles = [m["role"] for m in r["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert r["messages"][1]["content"] == "hi"
    assert r["messages"][2]["content"] == "hello"


def test_chat_record_no_system():
    r = d.to_chat_record("q", "a")
    assert [m["role"] for m in r["messages"]] == ["user", "assistant"]


def test_from_json_skips_incomplete():
    recs = d.from_json(
        [{"prompt": "p1", "completion": "c1"}, {"prompt": "only"}, {"completion": "only"}])
    assert len(recs) == 1
    assert recs[0]["messages"][0]["content"] == "p1"


def test_write_splits_ratios_and_determinism(tmp_path):
    recs = d.from_pairs([(f"q{i}", f"a{i}") for i in range(20)])
    counts = d.write_splits(recs, tmp_path, ratios=(0.8, 0.1, 0.1), seed=7)
    assert counts == {"train": 16, "valid": 2, "test": 2}
    # every line is valid JSON with a messages list
    for name in ("train", "valid", "test"):
        for line in (tmp_path / f"{name}.jsonl").read_text().splitlines():
            assert "messages" in json.loads(line)
    # deterministic: same seed → identical train file
    recs2 = d.from_pairs([(f"q{i}", f"a{i}") for i in range(20)])
    out2 = tmp_path / "again"
    d.write_splits(recs2, out2, seed=7)
    assert (tmp_path / "train.jsonl").read_text() == (out2 / "train.jsonl").read_text()


def test_write_splits_guarantees_eval_sets(tmp_path):
    # Even with many records the valid/test splits are non-empty (mlx-lm needs them).
    counts = d.write_splits(d.from_pairs([(f"q{i}", f"a{i}") for i in range(50)]), tmp_path)
    assert counts["valid"] >= 1 and counts["test"] >= 1
