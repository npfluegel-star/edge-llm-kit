import numpy as np

from edgellm.vrag.store import VectorStore


def _vec(*xs) -> np.ndarray:
    return np.array(xs, dtype=np.float32)


def test_search_returns_nearest_by_cosine():
    s = VectorStore(dim=2)
    s.add(np.vstack([_vec(1, 0), _vec(0, 1), _vec(1, 1)]),
          [{"text": "east"}, {"text": "north"}, {"text": "ne"}])
    hits = s.search(_vec(1, 0), top_k=2)
    assert hits[0]["text"] == "east"          # exact match ranks first
    assert len(hits) == 2                       # top_k respected
    assert hits[0]["score"] >= hits[1]["score"]


def test_store_is_float32():
    s = VectorStore(dim=3)
    s.add(np.ones((2, 3), dtype=np.float64), [{"text": "a"}, {"text": "b"}])
    assert s._vecs.dtype == np.float32          # downcast for half the RAM


def test_top_k_caps_at_corpus_size():
    s = VectorStore(dim=2)
    s.add(np.vstack([_vec(1, 0)]), [{"text": "only"}])
    assert len(s.search(_vec(1, 0), top_k=30)) == 1


def test_empty_store_search_is_safe():
    assert VectorStore(dim=4).search(_vec(1, 0, 0, 0)) == []


def test_save_load_roundtrip(tmp_path):
    s = VectorStore(dim=2)
    s.add(np.vstack([_vec(1, 0), _vec(0, 1)]), [{"text": "a"}, {"text": "b"}])
    p = tmp_path / "store.npz"
    s.save(p)
    loaded = VectorStore.load(p)
    assert len(loaded) == 2
    assert loaded.search(_vec(0, 1), top_k=1)[0]["text"] == "b"


def test_add_rejects_wrong_dim():
    s = VectorStore(dim=3)
    try:
        s.add(np.ones((1, 2), dtype=np.float32), [{"text": "x"}])
        assert False, "expected ValueError"
    except ValueError:
        pass
