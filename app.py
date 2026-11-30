import gradio as gr
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, EntailmentGuard, DhatuOntology
from src.hsaa_production_studio import ProductionStudioDirector, VALID_GENDERS, VALID_AGES, VALID_PITCHES, VALID_EMOTIONS
from src.hsaa_multimodal import SUPPORTED_AUDIO_CATEGORIES
from src.hsaa_world_engine import MultiDimensionalWorldEngine, SUPPORTED_DIMENSIONS

vault = HSAAVault()
vec_index = DisposableVectorIndex(vault)
studio = ProductionStudioDirector(vault, vec_index)
world_engine = MultiDimensionalWorldEngine(vault, vec_index)


def run_text_compression(paragraph: str, domain_hint: str):
    if not paragraph.strip():
        return "Please enter a paragraph.", {}
    root = DhatuOntology.canonicalize("√kṛ (to do / transform)", f"{domain_hint} {paragraph}")
    short_eng = " ".join(paragraph.strip().split()[:14])
    nodes = [
        {
            "node_id": "demo_t0",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": root,
            "sanskrit_sutra": "सारभूतं ज्ञानं संक्षिप्तसूत्रेण सुरक्षितं तिष्ठति।",
            "transliteration": "Sārabhūtaṃ jñānaṃ saṃkṣipta-sūtreṇa surakṣitaṃ tiṣṭhati.",
            "literal_meaning": short_eng,
            "hooks": [{"sanskrit_stem": "विस्तृतवृत्ति", "transliteration": "Vistṛta-vṛtti", "concept": domain_hint or "Mechanism", "target_node_id": "demo_t1"}],
        },
        {
            "node_id": "demo_t1",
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
    return f"Accepted: {audit['accepted']} | Root: {root} | Entailment: {score} ({'PASS' if ok else 'FAIL'})", vault.nodes.get("demo_t0", {})


def run_studio_scene(char_name: str, gender: str, age: str, pitch: str, emotion: str, audio_cat: str, dialogue: str):
    try:
        studio.register_character("char_1", char_name, gender, age, pitch, "Protagonist")
    except ValueError as err:
        return {"error": str(err)}
    nodes = [
        {
            "node_id": "scene_t0",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": "√kṛ (to do / transform)",
            "sanskrit_sutra": "नाट्यदृश्यस्य मुख्यभावः संक्षिप्तसूत्रेण निबद्धः।",
            "transliteration": "Nāṭya-dṛśyasya mukhya-bhāvaḥ saṃkṣipta-sūtreṇa nibaddhaḥ.",
            "literal_meaning": "Fictional dramatic scene performance beat.",
            "hooks": [{"sanskrit_stem": "संवादः", "transliteration": "Saṃvādaḥ", "concept": "Vocal Performance", "target_node_id": "scene_t1"}],
        },
        {
            "node_id": "scene_t1",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": "√kṛ (to do / transform)",
            "sanskrit_sutra": "पात्रस्य स्वरः भावः च स्पष्टतया निर्दिष्टः।",
            "transliteration": "Pātrasya svaraḥ bhāvaḥ ca spaṣṭatayā nirdiṣṭaḥ.",
            "literal_meaning": dialogue,
            "hooks": [],
        },
    ]
    res = studio.direct_scene_tree(
        "s3://studio/scene_01.mp4",
        nodes,
        {"scene_t1": {"character_id": "char_1", "emotion": emotion, "pitch": pitch, "background_audio": audio_cat, "dialogue": dialogue}},
    )
    if res.get("rejected"):
        return res
    return studio.get_performance_cue("scene_t0", 0)


def run_world_sim(world_name: str, dim: str, action: str, env_resp: str, npc_resp: str):
    try:
        world_engine.define_world("w_1", world_name, dim, "Deterministic causal physics", "Dynamic spatial audio")
    except ValueError as err:
        return {"error": str(err)}
    nodes = [
        {
            "node_id": "world_t0",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": "√sthā (to exist / stand)",
            "sanskrit_sutra": "बहुआयामीयलोके कर्मणः प्रतिक्रिया तत्कालं जायते।",
            "transliteration": "Bahu-āyāmīya-loke karmaṇaḥ pratikriyā tatkālaṃ jāyate.",
            "literal_meaning": "Character action triggers immediate surrounding reaction in dimensional world.",
            "hooks": [{"sanskrit_stem": "प्रतिक्रिया", "transliteration": "Pratikriyā", "concept": "Action-Reaction", "target_node_id": "world_t1"}],
        },
        {
            "node_id": "world_t1",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": "√sthā (to exist / stand)",
            "sanskrit_sutra": "वातावरणं जनाः च कर्मणः अनुसारं परिवर्तन्ते।",
            "transliteration": "Vātāvaraṇaṃ janāḥ ca karmaṇaḥ anusāraṃ parivartante.",
            "literal_meaning": f"{action} -> {env_resp}",
            "hooks": [],
        },
    ]
    res = world_engine.simulate_action_reaction_tree(
        "w_1",
        nodes,
        {"world_t1": {"character_action": action, "environment_reaction": env_resp, "npc_crowd_reaction": npc_resp}},
    )
    if res.get("rejected"):
        return res
    return world_engine.zoom_world_reaction("world_t0", 0)


with gr.Blocks(title="HSAA v6.0 Studio & Dimensional Explorer") as demo:
    gr.Markdown("# HSAA v6.0: Neuro-Symbolic Memory, Ethical Voice Studio & Multi-Dimensional World Engine")
    gr.Markdown("*Ethical AI Notice: Strictly fictional adult character archetypes only; minors and harmful scenarios are blocked by `SafetyEthicsGuard`.*")

    with gr.Tab("1. Pāṇinian Compression & Zoom"):
        txt = gr.Textbox(label="Technical Paragraph", lines=3, value="Quantum computers use superposition and entanglement to perform complex calculations swiftly.")
        hint = gr.Textbox(label="Domain Hint", value="quantum")
        b1 = gr.Button("Compress & Verify", variant="primary")
        s1 = gr.Textbox(label="Audit & Entailment Status")
        j1 = gr.JSON(label="Tier-0 Sūtra Seed")
        z1 = gr.Button("Deterministic Root-Hook Zoom")
        z1_out = gr.JSON(label="Tier-1 Vṛtti Expanded Node")
        b1.click(run_text_compression, [txt, hint], [s1, j1])
        z1.click(lambda: vault.zoom("demo_t0", 0) if "demo_t0" in vault.nodes else {"error": "Compress first"}, [], [z1_out])

    with gr.Tab("2. Ethical Voice, Emotion & Audio Studio"):
        with gr.Row():
            cname = gr.Textbox(label="Fictional Adult Character Name", value="Captain Aria")
            cgen = gr.Dropdown(sorted(VALID_GENDERS), value="female", label="Gender")
            cage = gr.Dropdown(sorted(VALID_AGES), value="adult", label="Age Group (Adult Only)")
        with gr.Row():
            cpitch = gr.Dropdown(sorted(VALID_PITCHES), value="medium", label="Vocal Pitch")
            cemo = gr.Dropdown(sorted(VALID_EMOTIONS), value="calm", label="Emotion")
            caud = gr.Dropdown(sorted(SUPPORTED_AUDIO_CATEGORIES), value="music", label="Acoustic Track")
        cdial = gr.Textbox(label="Dialogue / Scene Line", value="All navigation beacons are locked onto the orbital relay.")
        b2 = gr.Button("Direct Scene & Zoom Performance Cue", variant="primary")
        out2 = gr.JSON(label="Deterministic Production & Vocal Cue")
        b2.click(run_studio_scene, [cname, cgen, cage, cpitch, cemo, caud, cdial], [out2])

    with gr.Tab("3. Dimensional World & Action-Reaction"):
        with gr.Row():
            wname = gr.Textbox(label="World Name", value="Aetheris Prime")
            wdim = gr.Dropdown(sorted(SUPPORTED_DIMENSIONS), value="4D_spatiotemporal", label="Dimension")
        wact = gr.Textbox(label="Character Action", value="Activates harmonic resonance crystal at the central spire")
        wenv = gr.Textbox(label="Surrounding Environment Response", value="Gravity waves stabilize and crystalline bridges illuminate across the valley")
        wnpc = gr.Textbox(label="NPC / Crowd Response", value="Archivists gather in awe as harmonic chimes echo")
        b3 = gr.Button("Simulate & Zoom World Reaction", variant="primary")
        out3 = gr.JSON(label="Deterministic World State & Surrounding Response")
        b3.click(run_world_sim, [wname, wdim, wact, wenv, wnpc], [out3])

if __name__ == "__main__":
    demo.launch()
                     
