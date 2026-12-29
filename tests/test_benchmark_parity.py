"""Guards that published benchmark numbers match the reproducible benchmark output."""

import importlib.util
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "benchmarks" / "results.json").read_text(encoding="utf-8"))

_spec = importlib.util.spec_from_file_location("run_benchmark", ROOT / "benchmarks" / "run_benchmark.py")
run_benchmark = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_benchmark)


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def _fmt_int(n: int) -> str:
    return f"{n:,}"


def test_deterministic_metrics_match_recorded_results():
    fresh = {
        "smoke": run_benchmark.run_reproducible_benchmark(),
        "six_domain": run_benchmark.run_six_domain_benchmark(zoom_repetitions=50),
    }
    assert run_benchmark.deterministic_view(fresh) == run_benchmark.deterministic_view(RESULTS)


def test_smoke_storage_reduction_is_stable():
    assert RESULTS["smoke"]["storage_reduction_pct"] == 86.69


def test_readme_headlines_match_results():
    readme = _read("README.md")
    six, smoke = RESULTS["six_domain"], RESULTS["smoke"]
    expected = [
        f"`-{six['storage_reduction_pct']}%` storage reduction",
        f"`{_fmt_int(six['flat_index_chars'])}` chars",
        f"`{_fmt_int(six['hsaa_index_chars'])}` chars",
        f"`-{six['token_reduction_pct']}%` compute savings",
        f"`{_fmt_int(six['flat_index_tokens'])}` tokens",
        f"`{six['hsaa_index_tokens']}` tokens",
        f"`-{six['context_reduction_pct']}%` LLM context",
        f"`{six['context_payload_pct']}%`",
        f"`{six['median_sqlite_zoom_us']} µs` median",
        f"`{six['cross_domain_fp_rate_unvetoed_pct']}%`",
        f"`{six['cross_domain_fp_rate_vetoed_pct']}%`",
        f"**`-{smoke['storage_reduction_pct']}%`** storage",
        f"median zoom `{smoke['median_sqlite_zoom_us']} µs`",
    ]
    missing = [e for e in expected if e not in readme]
    assert not missing, f"README.md out of sync with benchmarks/results.json: {missing}"


def test_hf_space_headlines_match_results():
    html = _read("docs/hf_space_index.html")
    six, smoke = RESULTS["six_domain"], RESULTS["smoke"]
    expected = [
        f'<div class="stat-value ok">-{six["storage_reduction_pct"]}% (6-domain)</div>',
        f'<div class="stat-value">{six["median_sqlite_zoom_us"]} &micro;s O(1)</div>',
        f'<div class="stat-value ok">{six["cross_domain_fp_rate_unvetoed_pct"]}% &rarr; {six["cross_domain_fp_rate_vetoed_pct"]}%</div>',
        f'"{six["storage_reduction_pct"]}% (6-domain) / {smoke["storage_reduction_pct"]}% (CI smoke)"',
        f'{six["median_sqlite_zoom_us"]} &micro;s benchmark median',
    ]
    missing = [e for e in expected if e not in html]
    assert not missing, f"docs/hf_space_index.html out of sync with benchmarks/results.json: {missing}"


def test_no_stale_or_misleading_claims():
    for rel in ("README.md", "ARCHITECTURE.md", "docs/hf_space_index.html", "docs/HSAA_Whitepaper.md"):
        text = _read(rel)
        for stale in ("93.27", "0.543", "92.16", "Post-P=NP"):
            assert stale not in text, f"{rel} still contains '{stale}'"


def test_hf_space_markup_text_is_escaped():
    html = _read("docs/hf_space_index.html")
    for raw in ("${n.label}", "${n.sub}", "${b.label}", "${label}", "${e.verdict}", 'zoom_chain.join(" &rarr; ")'):
        assert raw not in html, f"Unescaped interpolation {raw} in docs/hf_space_index.html"
    assert re.search(r"sqlite_pk_zoom_chain\.map\(escapeHtml\)", html)
