"""Reproducible HSAA benchmarks.

Two suites are provided:

* ``smoke``      - the fast 3-record CI benchmark over ``data/hsaa_vault_dataset.json``.
* ``six_domain`` - a deterministic 6-domain suite over ``data/hsaa_6domain_benchmark.json``.

Every size / token / payload / false-positive metric is a pure function of the committed
datasets and is therefore bit-for-bit reproducible. Zoom latency is a wall-clock median and
depends on the host CPU; the reference value quoted in README.md and docs/hf_space_index.html
is the one recorded in ``benchmarks/results.json`` (regenerate with ``make bench-record``).

Usage::

    PYTHONPATH=. python benchmarks/run_benchmark.py                  # smoke suite (CI default)
    PYTHONPATH=. python benchmarks/run_benchmark.py --suite all
    PYTHONPATH=. python benchmarks/run_benchmark.py --suite all --write benchmarks/results.json
"""

import argparse
import json
import re
import statistics
import time
from typing import Any, Dict, List

from src.hsaa_prototype import DhatuOntology, DisposableVectorIndex, HSAAVault

SMOKE_DATASET = "data/hsaa_vault_dataset.json"
SIX_DOMAIN_DATASET = "data/hsaa_6domain_benchmark.json"
ZOOM_REPETITIONS = 2000
ZOOM_WARMUP = 200

# Metrics that do not depend on wall-clock timing and must reproduce exactly.
DETERMINISTIC_KEYS = {
    "smoke": (
        "records",
        "raw_index_chars",
        "hsaa_seed_chars",
        "storage_reduction_pct",
        "unvetoed_false_positives",
        "paninian_vetoed_false_positives",
    ),
    "six_domain": (
        "domains",
        "tier1_sections",
        "flat_index_chars",
        "hsaa_index_chars",
        "storage_reduction_pct",
        "flat_index_tokens",
        "hsaa_index_tokens",
        "token_reduction_pct",
        "flat_context_chars",
        "hsaa_context_chars",
        "context_payload_pct",
        "context_reduction_pct",
        "retrieved_unvetoed",
        "cross_domain_fp_unvetoed",
        "cross_domain_fp_rate_unvetoed_pct",
        "retrieved_vetoed",
        "cross_domain_fp_vetoed",
        "cross_domain_fp_rate_vetoed_pct",
        "per_domain",
    ),
}


def _tokens(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def _pct_reduction(small: int, large: int) -> float:
    return round((1.0 - (small / max(large, 1))) * 100.0, 2)


def run_reproducible_benchmark(dataset_path: str = SMOKE_DATASET) -> Dict[str, Any]:
    """Fast 3-record CI smoke benchmark (unchanged methodology)."""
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

    reduction = _pct_reduction(seed_chars, raw_chars)
    median_us = round(sorted(zoom_latencies_us)[len(zoom_latencies_us) // 2], 3) if zoom_latencies_us else 0.0
    veto_vault = HSAAVault()
    veto_idx = DisposableVectorIndex(veto_vault)
    s_know = DhatuOntology.synthesize_paninian_sutra("√budh (to awaken / know)", "theory", "Quantum shield theory paper")["sanskrit_sutra"]
    veto_vault.ingest_nodes([{"node_id": "v0", "tier": 0, "dhatu_root": "√budh (to awaken / know)", "sanskrit_sutra": s_know, "literal_meaning": "Quantum shield theory paper", "hooks": []}])
    veto_idx.add_node("v0")
    unvetoed_fp = len(veto_idx.search("protect habitat with radiation shield", enforce_symbolic_veto=False))
    vetoed_fp = len(veto_idx.search("protect habitat with radiation shield", enforce_symbolic_veto=True))
    return {"records": len(zoom_latencies_us), "raw_index_chars": raw_chars, "hsaa_seed_chars": seed_chars, "storage_reduction_pct": reduction, "median_sqlite_zoom_us": median_us, "unvetoed_false_positives": unvetoed_fp, "paninian_vetoed_false_positives": vetoed_fp}


def run_six_domain_benchmark(
    dataset_path: str = SIX_DOMAIN_DATASET,
    zoom_repetitions: int = ZOOM_REPETITIONS,
) -> Dict[str, Any]:
    """Deterministic 6-domain suite.

    * Storage / tokens: a flat vector RAG index embeds every raw Tier-1 section, whereas HSAA
      embeds only one Tier-0 seed per domain.
    * Context payload: flat RAG hands the LLM the whole domain document; HSAA hands it the
      Tier-0 seed plus the single Tier-1 section reached by ``vault.zoom``.
    * Cross-domain false positives: every query is scored against all Tier-0 seeds
      (``top_k`` = index size, so counts are independent of embedding order) with and without
      ``PaninianConstraintVeto``; any returned seed from another domain is a false positive.
    * Zoom latency: median wall-clock time of ``vault.zoom`` over ``zoom_repetitions`` calls per
      domain after warm-up (host dependent).
    """
    with open(dataset_path, "r", encoding="utf-8") as f:
        domains: List[Dict[str, Any]] = json.load(f)["domains"]

    vault = HSAAVault()
    idx = DisposableVectorIndex(vault)
    flat_chars = flat_tokens = hsaa_chars = hsaa_tokens = sections_total = 0
    node_domain: Dict[str, str] = {}

    for d in domains:
        name, root, seed, sections = d["domain"], d["dhatu_root"], d["tier0_seed"], d["sections"]
        syn = DhatuOntology.synthesize_paninian_sutra(root, name, seed)
        t0_id = f"{name}_t0"
        t1_ids = [f"{name}_t1_{k}" for k in range(len(sections))]
        nodes = [{
            "node_id": t0_id, "tier": 0, "dhatu_root": root, "sanskrit_sutra": syn["sanskrit_sutra"],
            "literal_meaning": seed, "hooks": [{"target_node_id": t} for t in t1_ids],
        }]
        nodes += [{
            "node_id": t1_ids[k], "tier": 1, "dhatu_root": root, "sanskrit_sutra": syn["sanskrit_sutra"],
            "literal_meaning": sections[k], "hooks": [],
        } for k in range(len(sections))]
        vault.ingest_nodes(nodes)
        idx.add_node(t0_id)
        node_domain[t0_id] = name

        sections_total += len(sections)
        flat_chars += sum(len(s) for s in sections)
        flat_tokens += sum(_tokens(s) for s in sections)
        hsaa_chars += len(seed)
        hsaa_tokens += _tokens(seed)

    flat_ctx = hsaa_ctx = 0
    fp_un = fp_ve = ret_un = ret_ve = 0
    per_domain: List[Dict[str, Any]] = []
    zoom_medians: List[float] = []
    top_k = len(idx.ids)

    for d in domains:
        name, query, k = d["domain"], d["query"], int(d.get("answer_section", 0))
        t0_id = f"{name}_t0"
        zoomed = vault.zoom(t0_id, k)
        flat_ctx += sum(len(s) for s in d["sections"])
        hsaa_ctx += len(d["tier0_seed"]) + len(zoomed["literal_meaning"])

        un = idx.search(query, top_k=top_k, enforce_symbolic_veto=False)
        ve = idx.search(query, top_k=top_k, enforce_symbolic_veto=True)
        un_fp = sum(1 for nid, _ in un if node_domain[nid] != name)
        ve_fp = sum(1 for nid, _ in ve if node_domain[nid] != name)
        ret_un += len(un)
        ret_ve += len(ve)
        fp_un += un_fp
        fp_ve += ve_fp
        per_domain.append({
            "domain": name,
            "query_root": DhatuOntology.canonicalize("", query),
            "own_seed_retrieved_vetoed": any(node_domain[nid] == name for nid, _ in ve),
            "cross_domain_fp_unvetoed": un_fp,
            "cross_domain_fp_vetoed": ve_fp,
            "vetoed_false_positive_domains": sorted(node_domain[nid] for nid, _ in ve if node_domain[nid] != name),
        })

        for _ in range(ZOOM_WARMUP):
            vault.zoom(t0_id, k)
        samples = []
        for _ in range(zoom_repetitions):
            s = time.perf_counter()
            vault.zoom(t0_id, k)
            samples.append((time.perf_counter() - s) * 1_000_000)
        zoom_medians.append(statistics.median(samples))

    return {
        "domains": len(domains),
        "tier1_sections": sections_total,
        "flat_index_chars": flat_chars,
        "hsaa_index_chars": hsaa_chars,
        "storage_reduction_pct": _pct_reduction(hsaa_chars, flat_chars),
        "flat_index_tokens": flat_tokens,
        "hsaa_index_tokens": hsaa_tokens,
        "token_reduction_pct": _pct_reduction(hsaa_tokens, flat_tokens),
        "flat_context_chars": flat_ctx,
        "hsaa_context_chars": hsaa_ctx,
        "context_payload_pct": round(hsaa_ctx / max(flat_ctx, 1) * 100.0, 2),
        "context_reduction_pct": _pct_reduction(hsaa_ctx, flat_ctx),
        "retrieved_unvetoed": ret_un,
        "cross_domain_fp_unvetoed": fp_un,
        "cross_domain_fp_rate_unvetoed_pct": round(fp_un / max(ret_un, 1) * 100.0, 2),
        "retrieved_vetoed": ret_ve,
        "cross_domain_fp_vetoed": fp_ve,
        "cross_domain_fp_rate_vetoed_pct": round(fp_ve / max(ret_ve, 1) * 100.0, 2),
        "zoom_repetitions_per_domain": zoom_repetitions,
        "median_sqlite_zoom_us": round(statistics.median(zoom_medians), 3),
        "per_domain": per_domain,
    }


def run_all() -> Dict[str, Any]:
    return {"smoke": run_reproducible_benchmark(), "six_domain": run_six_domain_benchmark()}


def deterministic_view(results: Dict[str, Any]) -> Dict[str, Any]:
    """Strips host-dependent timing fields so results can be compared exactly."""
    return {suite: {k: results[suite][k] for k in keys} for suite, keys in DETERMINISTIC_KEYS.items() if suite in results}


def main() -> None:
    parser = argparse.ArgumentParser(description="HSAA reproducible benchmarks")
    parser.add_argument("--suite", choices=("smoke", "six-domain", "all"), default="smoke")
    parser.add_argument("--write", metavar="PATH", help="Write the results JSON to PATH (e.g. benchmarks/results.json).")
    args = parser.parse_args()

    if args.suite == "smoke":
        results: Dict[str, Any] = run_reproducible_benchmark()
    elif args.suite == "six-domain":
        results = run_six_domain_benchmark()
    else:
        results = run_all()

    text = json.dumps(results, indent=2, ensure_ascii=False)
    print(text)
    if args.write:
        with open(args.write, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
