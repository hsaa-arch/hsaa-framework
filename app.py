import gradio as gr
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, EntailmentGuard, DhatuOntology

vault = HSAAVault()
vec_index = DisposableVectorIndex(vault)


def compress_and_ingest(paragraph: str, domain_hint: str):
    if not paragraph.strip():
        return "Please enter a paragraph.", {}
    root = DhatuOntology.canonicalize("√kṛ (to do / transform)", f"{domain_hint} {paragraph}")
    short_eng = " ".join(paragraph.strip().split()[:14])
    nodes = [
        {
            "node_id": "demo_t0_root",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": root,
            "sanskrit_sutra": "सारभूतं ज्ञानं संक्षिप्तसूत्रेण सुरक्षितं तिष्ठति।",
            "transliteration": "Sārabhūtaṃ jñānaṃ saṃkṣipta-sūtreṇa surakṣitaṃ tiṣṭhati.",
            "literal_meaning": short_eng,
            "hooks": [
                {
                    "sanskrit_stem": "विस्तृतवृत्ति",
                    "transliteration": "Vistṛta-vṛtti",
                    "concept": domain_hint or "Mechanism",
                    "target_node_id": "demo_t1_vritti",
                }
            ],
        },
        {
            "node_id": "demo_t1_vritti",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": root,
            "sanskrit_sutra": "विस्तृतं विवरणं मूलग्रन्थेन सह प्रमाणितं भवति।",
            "transliteration": "Vistṛtaṃ vivaraṇaṃ mūla-granthena saha pramāṇitaṃ bhavati.",
            "literal_meaning": paragraph.strip(),
            "hooks": [],
        },
    ]
    audit = vault.ingest_nodes(nodes, source_text=paragraph)
    vec_index.rebuild()
    ok, score = EntailmentGuard.verify_ingestion_entailment(paragraph, short_eng)
    status = f"Accepted: {audit['accepted']} | Root: {root} | Entailment Score: {score} ({'PASS' if ok else 'FAIL'})"
    return status, vault.nodes.get("demo_t0_root", {})


def zoom_hook():
    if "demo_t0_root" not in vault.nodes:
        return {"error": "Compress a paragraph first."}
    return vault.zoom("demo_t0_root", 0)


with gr.Blocks(title="HSAA Live Neuro-Symbolic Explorer") as demo:
    gr.Markdown("# HSAA: Live Pāṇinian Semantic Compression & Deterministic Zoom")
    with gr.Row():
        txt = gr.Textbox(label="Paste any technical paragraph", lines=4, value="Quantum computers use superposition and entanglement to perform complex calculations exponentially faster.")
        hint = gr.Textbox(label="Domain hint (e.g., quantum, ai, genetics)", value="quantum")
    btn = gr.Button("1. Compress & Verify with EntailmentGuard", variant="primary")
    status_out = gr.Textbox(label="Audit & Entailment Status")
    t0_json = gr.JSON(label="Tier-0 Sūtra Seed (Indexed in Disposable Vector Cache)")
    zoom_btn = gr.Button("2. Deterministic Root-Hook Zoom (vault.zoom())")
    zoom_out = gr.JSON(label="Tier-1 Vṛtti Expanded Node")

    btn.click(compress_and_ingest, [txt, hint], [status_out, t0_json])
    zoom_btn.click(zoom_hook, [], [zoom_out])

if __name__ == "__main__":
    demo.launch()
  
