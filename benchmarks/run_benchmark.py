import json
import time
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, DhatuOntology


def run_reproducible_benchmark(dataset_path: str = "data/hsaa_vault_dataset.json") -> dict:
    with open(dataset_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    vault = HSAAVault()
    idx = DisposableVectorIndex(vault)
    raw_chars, seed_chars, zoom_latencies_us = 0, 0, []

    for i, item in enumerate(records if isinstance(records, list) else records.get("entries", [])):
        body = json.dumps(item)
        raw_chars += len(body)
        root = DhatuOntology.canonicalize("√budh (to awaken / know)", body)
        syn = DhatuOntology.synthesize_paninian_sutra(root, "bench", body)
        seed = " ".join(body.split()[:10])
        seed_chars += len(seed)
        n0 = {"node_id": f"b0_{i}", "tier": 0, "dhatu_root": root, "sanskrit_sutra": syn["sanskrit_sutra"], "literal_meaning": seed, "hooks": [{"target_node_id": f"b1_{i}"}]}
        n1 = {"node_id": f"b1_{i}", "tier": 1, "dhatu_root": root, "sanskrit_sutra": syn["sanskrit_sutra"], "literal_meaning": body, "hooks": []}
        vault.ingest_nodes([n0, n1])
        idx.add_node(f"b0_{i}")
        t0 = time.perf_counter()
        vault.zoom(f"b0_{i}", 0)
        zoom_latencies_us.append((time.perf_counter() - t0) * 1_000_000)

    reduction = round((1.0 - (seed_chars / max(raw_chars, 1))) * 100.0, 2)
    median_us = round(sorted(zoom_latencies_us)[len(zoom_latencies_us) // 2], 3) if zoom_latencies_us else 0.0
    veto_vault = HSAAVault()
    veto_idx = DisposableVectorIndex(veto_vault)
    s_know = DhatuOntology.synthesize_paninian_sutra("√budh (to awaken / know)", "theory", "Quantum shield theory paper")["sanskrit_sutra"]
    veto_vault.ingest_nodes([{"node_id": "v0", "tier": 0, "dhatu_root": "√budh (to awaken / know)", "sanskrit_sutra": s_know, "literal_meaning": "Quantum shield theory paper", "hooks": []}])
    veto_idx.add_node("v0")
    unvetoed_fp = len(veto_idx.search("protect habitat with radiation shield", enforce_symbolic_veto=False))
    vetoed_fp = len(veto_idx.search("protect habitat with radiation shield", enforce_symbolic_veto=True))
    return {"records": len(zoom_latencies_us), "raw_index_chars": raw_chars, "hsaa_seed_chars": seed_chars, "storage_reduction_pct": reduction, "median_sqlite_zoom_us": median_us, "unvetoed_false_positives": unvetoed_fp, "paninian_vetoed_false_positives": vetoed_fp}


if __name__ == "__main__":
    print(json.dumps(run_reproducible_benchmark(), indent=2))
  
