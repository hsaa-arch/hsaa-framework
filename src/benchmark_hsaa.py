import time
import json
from hsaa_prototype import HSAAVault, DisposableVectorIndex

SAMPLE_DOMAINS = [
    {
        "domain": "Quantum Computing",
        "raw_text": (
            "Quantum computers leverage subatomic particles called qubits that exist in superposition "
            "of zero and one simultaneously while using quantum entanglement to solve complex calculations."
        ),
        "nodes": [
            {
                "node_id": "qc_t0",
                "tier": 0,
                "tier_label": "Sūtra",
                "dhatu_root": "√gaṇ (to compute)",
                "sanskrit_sutra": "सूक्ष्मकणः युगपत्-द्विभाव-सम्बन्धाभ्यां जटिलगणनां शीघ्रं साधयति।",
                "transliteration": "Sūkṣma-kaṇaḥ yugapat-dvibhāva-sambandhābhyāṃ jaṭila-gaṇanāṃ śīghraṃ sādhayati.",
                "literal_meaning": "A subatomic particle, via simultaneous dual-state and entanglement, swiftly accomplishes complex computation.",
                "hooks": [{"sanskrit_stem": "युगपत्-द्विभाव", "transliteration": "Yugapat-dvibhāva", "concept": "Superposition", "target_node_id": "qc_t1"}]
            },
            {
                "node_id": "qc_t1",
                "tier": 1,
                "tier_label": "Vṛtti",
                "dhatu_root": "√sthā (to exist)",
                "sanskrit_sutra": "अमापितः सूक्ष्मकणः एकस्मिन् एव काले उभयोः स्थित्योः तिष्ठति।",
                "transliteration": "Amāpitaḥ sūkṣma-kaṇaḥ ekasmin eva kāle ubhayoḥ sthityoḥ tiṣṭhati.",
                "literal_meaning": "An unmeasured subatomic particle exists in both states at the very same time.",
                "hooks": []
            }
        ]
    }
]

def run_benchmark():
    vault = HSAAVault()
    raw_words_total = 0
    sutra_words_total = 0

    for item in SAMPLE_DOMAINS:
        raw_words_total += len(item["raw_text"].split())
        vault.ingest_nodes(item["nodes"])
        t0 = next(n for n in item["nodes"] if n["tier"] == 0)
        sutra_words_total += len(t0["sanskrit_sutra"].split())

    compression_pct = (1 - (sutra_words_total / raw_words_total)) * 100

    start = time.perf_counter()
    for _ in range(10_000):
        vault.zoom("qc_t0", 0)
    elapsed_us = ((time.perf_counter() - start) / 10_000) * 1_000_000

    report = {
        "raw_word_count": raw_words_total,
        "tier0_sutra_word_count": sutra_words_total,
        "tier0_compression_percent": round(compression_pct, 2),
        "avg_deterministic_zoom_latency_us": round(elapsed_us, 3),
    }
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    run_benchmark()
  
