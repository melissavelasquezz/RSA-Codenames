from codenames_rsa.conditions import MeaningRegistry
from codenames_rsa.meaning import EmbeddingModel
from codenames_rsa.meaning.swow_netset import has_netset_swow, load_netset_swow


def _write(d):
    (d / "names.tsv").write_text("Sea\nocean\nwater\ndog\ncat\n")
    (d / "adjacency.tsv").write_text("0\t1\t6\n0\t2\t2\n1\t0\t5\n3\t4\t3\n4\t3\t3\n2\t0\t1\n")


def test_load_netset_swow(tmp_path):
    _write(tmp_path)
    assert has_netset_swow(tmp_path)
    s = load_netset_swow(tmp_path)
    assert s["sea"] == {"ocean": 0.75, "water": 0.25}  # counts -> per-cue proportions
    assert s["dog"] == {"cat": 1.0}


def test_registry_uses_netset_when_no_csv(tmp_path):
    (tmp_path / "swow").mkdir()
    _write(tmp_path / "swow")
    emb = MeaningRegistry(tmp_path, swow_dim=3).get("swow")
    assert isinstance(emb, EmbeddingModel) and "ocean" in emb
