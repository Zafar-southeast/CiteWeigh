"""Verify released result records and split files without training or inference."""
from pathlib import Path
import csv
import json
import statistics
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("MRR10", "nDCG10", "R5", "R10", "R20", "R100")

def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def verify():
    for folder, tag, year in (("acl_ocl", "pct100", 2021), ("refseer", "refseer_pure_70k", 2013)):
        base = ROOT / "results" / folder
        data = load_json(base / "locked_summary.json")
        assert data["n_test_queries"] == 1500 and data["test_year"] == year
        assert len(data["summary"]) == 17 and len(data["bootstrap_95ci"]) == 7
        original = next((base / "original").glob("locked_*")).read_text(encoding="utf-8")
        prefix, sep, _ = original.partition(',\n  "slices":')
        assert sep
        original_fields = json.loads(prefix + "\n}")
        assert all(data[key] == value for key, value in original_fields.items())
        for row in data["summary"].values():
            assert all(0 <= row[m] <= 1 for m in METRICS)
        with np.load(base / "frozen" / f"v6_splits_manifest_{tag}.npz", allow_pickle=False) as manifest:
            parts = [set(manifest[k].tolist()) for k in manifest.files if k != "years"]
            assert [len(x) for x in parts] == [8000, 900, 1000, 1200, 1200, 1500]
            assert sum(map(len, parts)) == len(set.union(*parts))
            if folder == "refseer":
                ref_ids = manifest["test"].tolist()
        print(f"{folder}: verified aggregate recovery and disjoint mention-index splits")
    base = ROOT / "results/refseer/baselines"
    lookup = {
        "specter2": ("specter2_ce", "specter2_only"),
        "specter2_ce": ("specter2_ce", "specter2_ce"),
        "saa_duallcr": ("saa_duallcr_ce", "saa_only"),
        "saa_duallcr_ce": ("saa_duallcr_ce", "saa_ce"),
        "qwen3_emb06b": ("bm25_qwen3_reranker06b", "qwen3_dense"),
        "bm25_qwen3_emb06b": ("bm25_qwen3_reranker06b", "qwen3_hybrid"),
        "bm25_qwen3_reranker06b": ("bm25_qwen3_reranker06b", "qwen3_hybrid_reranker"),
    }
    for model, (aggregate, key) in lookup.items():
        name = f"baseline_{model}_refseer_pure_70k_test_2013.csv"
        with (base / name).open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert [int(r["m_idx"]) for r in rows] == ref_ids
        expected = load_json(base / f"baseline_{aggregate}_refseer_pure_70k_test_2013.json")[key]
        for metric in METRICS:
            assert abs(statistics.mean(float(r[metric]) for r in rows) - expected[metric]) < 1e-12
        print(f"{model}: 1,500 query IDs and all six metric means verified")
    print("All available artifact checks passed.")

if __name__ == "__main__":
    verify()
