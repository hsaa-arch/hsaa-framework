
import json
import os
import urllib.request
from typing import List, Dict, Any
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, TieredDistillationRouter


def call_llm_endpoint(base_url: str, api_key: str, model: str, prompt: str) -> List[Dict[str, Any]]:
    """Calls local Ollama/vLLM (Qwen-2.5-7B / Llama-3-8B) or frontier API endpoint."""
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "Output strictly a JSON list of HSAA Tier 0-2 Pāṇinian nodes."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return json.loads(data["choices"]["message"]["content"])


def run_batch_distillation(passages: List[Dict[str, str]], db_path: str = "hsaa_vault.db") -> Dict[str, Any]:
    """Distills raw text/Wikipedia/PDF passages via 7B local model, escalating only rejections."""
    vault = HSAAVault(db_path=db_path)
    index = DisposableVectorIndex(vault)
    router = TieredDistillationRouter(vault, index)

    local_url = os.getenv("LOCAL_LLM_URL", "http://localhost:11434/v1")
    local_model = os.getenv("LOCAL_LLM_MODEL", "qwen2.5:7b")
    frontier_url = os.getenv("FRONTIER_LLM_URL", "https://openai.com")
    frontier_key = os.getenv("FRONTIER_API_KEY", "")
    frontier_model = os.getenv("FRONTIER_LLM_MODEL", "gpt-4o")

    def small_extractor(text: str) -> List[Dict[str, Any]]:
        return call_llm_endpoint(local_url, "local", local_model, f"Distill into HSAA nodes:\n{text}")

    def frontier_repair(text: str, errors: List[str]) -> List[Dict[str, Any]]:
        if not frontier_key:
            return []
        prompt = f"Fix validation errors {errors} and distill accurately:\n{text}"
        return call_llm_endpoint(frontier_url, frontier_key, frontier_model, prompt)

    return router.distill_batch(passages, small_extractor, frontier_repair if frontier_key else None)


if __name__ == "__main__":
    print("HSAA Tiered Distillation Pipeline ready (Qwen-2.5-7B / Llama-3-8B -> Frontier Escalation).")
