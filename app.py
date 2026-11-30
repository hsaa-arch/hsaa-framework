import gradio as gr
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, EntailmentGuard, DhatuOntology
from src.hsaa_production_studio import ProductionStudioDirector, VALID_GENDERS, VALID_AGES, VALID_PITCHES, VALID_EMOTIONS
from src.hsaa_multimodal import SUPPORTED_AUDIO_CATEGORIES
from src.hsaa_world_engine import MultiDimensionalWorldEngine, SUPPORTED_DIMENSIONS
from src.hsaa_scientific_sim import ScientificSimulationEngine, SCIENTIFIC_DOMAINS

vault = HSAAVault()
vec_index = DisposableVectorIndex(vault)
studio = ProductionStudioDirector(vault, vec_index)
world_engine = MultiDimensionalWorldEngine(vault, vec_index)
sci_engine = ScientificSimulationEngine(vault, vec_index)


def _make_pair(nid0, nid1, root, concept, m0, m1):
    return [
        {"node_id": nid0, "tier": 0, "tier_label": "Sūtra", "dhatu_root": root,
         "sanskrit_sutra": "सारभूतं ज्ञानं संक्षिप्तसूत्रेण सुरक्षितं तिष्ठति।",
         "transliteration": "Sārabhūtaṃ jñānaṃ saṃkṣipta-sūtreṇa surakṣitaṃ tiṣṭhati.",
         "literal_meaning": m0, "hooks": [{"sanskrit_stem": "विस्तृतवृत्ति", "transliteration": "Vistṛta-vṛtti", "concept": concept, "target_node_id": nid1}]},
        {"node_id": nid1, "tier": 1, "tier_label": "Vṛtti", "dhatu_root": root,
         "sanskrit_sutra": "विस्तृतं विवरणं मूलग्रन्थेन सह प्रमाणितं भवति।",
         "transliteration": "Vistṛtaṃ vivaraṇaṃ mūla-granthena saha pramāṇitaṃ bhavati.",
         "literal_meaning": m1, "hooks": []},
    ]


def run_text(paragraph, hint):
    if not paragraph.strip():
        return "Please enter a paragraph.", {}
    root = DhatuOntology.canonicalize("√kṛ (to do / transform)", f"{hint} {paragraph}")
    short_eng = " ".join(paragraph.strip().split()[:14])
    audit = vault.ingest_nodes(_make_pair("demo_t0", "demo_t1", root, hint or "Mechanism", short_eng, paragraph.strip()), source_text=paragraph)
    vec_index.rebuild()
    ok, score = EntailmentGuard.verify_ingestion_entailment(paragraph, short_eng)
    return f"Accepted: {audit['accepted']} | Root: {root} | Entailment: {score} ({'PASS' if ok else 'FAIL'})", vault.nodes.get("demo_t0", {})


def run_studio(cname, cgen, cage, cpitch, cemo, caud, cdial):
    try:
        studio.register_character("char_1", cname, cgen, cage, cpitch, "Protagonist")
    except ValueError as err:
        return {"error": str(err)}
    res = studio.direct_scene_tree("s3://studio/ep1.mp4", _make_pair("scene_t0", "scene_t1", "√kṛ (to do / transform)", "Vocal Cue", "Scene beat", cdial),
                                   {"scene_t1": {"character_id": "char_1", "emotion": cemo, "pitch": cpitch, "background_audio": caud, "dialogue": cdial}})
    return res if res.get("rejected") else studio.get_performance_cue("scene_t0", 0)


def run_world(wname, wdim, wact, wenv, wnpc):
    try:
        world_engine.define_world("w_1", wname, wdim, "Causal physics", "Spatial audio")
    except ValueError as err:
        return {"error": str(err)}
    res = world_engine.simulate_action_reaction_tree("w_1", _make_pair("world_t0", "world_t1", "√sthā (to exist / stand)", "Action-Reaction", "World action", f"{wact} -> {wenv}"),
                                                     {"world_t1": {"character_action": wact, "environment_reaction": wenv, "npc_crowd_reaction": wnpc}})
    return res if res.get("rejected") else world_engine.zoom_world_reaction("world_t0", 0)


def run_sci(sdom, ssys, sbnd, sobs):
    res = sci_engine.register_simulation_tree(sdom, _make_pair("sci_t0", "sci_t1", "√budh (to awaken / know)", "Regime & Limitations", f"Simulation in {sdom}", ssys),
                                            {"sci_t1": {"system_description": ssys, "boundary_conditions": sbnd, "key_observables": {"summary": sobs}}})
    return res if res.get("rejected") else sci_engine.zoom_scientific_state("sci_t0", 0)


with gr.Blocks(title="HSAA v6.0 Studio, World & Scientific Explorer") as demo:
    gr.Markdown("# HSAA v6.0: Neuro-Symbolic Memory, Ethical Studio, World & Scientific Simulation")
    gr.Markdown("*Non-Bypassable Safety Notice: Minors, dual-use/biosecurity hazards, weapons, and illegal tasks are blocked by `SafetyEthicsGuard` & `BioAndDualUseGuard`.*")

    with gr.Tab("1. Pāṇinian Compression & Zoom"):
        txt = gr.Textbox(label="Technical Paragraph", lines=3, value="Quantum computers use superposition and entanglement to perform complex calculations swiftly.")
        hint = gr.Textbox(label="Domain Hint", value="quantum")
        b1 = gr.Button("Compress & Verify", variant="primary")
        s1, j1 = gr.Textbox(label="Audit & Entailment Status"), gr.JSON(label="Tier-0 Sūtra Seed")
        z1, z1_out = gr.Button("Deterministic Root-Hook Zoom"), gr.JSON(label="Tier-1 Vṛtti Expanded Node")
        b1.click(run_text, [txt, hint], [s1, j1])
        z1.click(lambda: vault.zoom("demo_t0", 0) if "demo_t0" in vault.nodes else {"error": "Compress first"}, [], [z1_out])

    with gr.Tab("2. Ethical Voice, Emotion & Audio Studio"):
        with gr.Row():
            cname = gr.Textbox(label="Fictional Adult Character", value="Captain Aria")
            cgen = gr.Dropdown(sorted(VALID_GENDERS), value="female", label="Gender")
            cage = gr.Dropdown(sorted(VALID_AGES), value="adult", label="Age (Adult Only)")
        with gr.Row():
            cpitch = gr.Dropdown(sorted(VALID_PITCHES), value="medium", label="Pitch")
            cemo = gr.Dropdown(sorted(VALID_EMOTIONS), value="calm", label="Emotion")
            caud = gr.Dropdown(sorted(SUPPORTED_AUDIO_CATEGORIES), value="music", label="Acoustic Track")
        cdial = gr.Textbox(label="Dialogue / Scene Line", value="All navigation beacons are locked onto the orbital relay.")
        b2, out2 = gr.Button("Direct Scene & Zoom Cue", variant="primary"), gr.JSON(label="Production & Vocal Cue")
        b2.click(run_studio, [cname, cgen, cage, cpitch, cemo, caud, cdial], [out2])

    with gr.Tab("3. Dimensional World & Action-Reaction"):
        with gr.Row():
            wname = gr.Textbox(label="World Name", value="Aetheris Prime")
            wdim = gr.Dropdown(sorted(SUPPORTED_DIMENSIONS), value="4D_spatiotemporal", label="Dimension")
        wact = gr.Textbox(label="Character Action", value="Activates harmonic resonance crystal at the central spire")
        wenv = gr.Textbox(label="Surrounding Environment Response", value="Gravity waves stabilize and crystalline bridges illuminate across the valley")
        wnpc = gr.Textbox(label="NPC / Crowd Response", value="Archivists gather in awe as harmonic chimes echo")
        b3, out3 = gr.Button("Simulate & Zoom Reaction", variant="primary"), gr.JSON(label="World State & Surrounding Response")
        b3.click(run_world, [wname, wdim, wact, wenv, wnpc], [out3])

    with gr.Tab("4. Scientific, Bio & Aerospace Simulation"):
        sdom = gr.Dropdown(sorted(SCIENTIFIC_DOMAINS.keys()), value="multiplanet_human_survivability", label="Scientific Research Domain")
        ssys = gr.Textbox(label="System / Hypothesis Description", value="Jezero Crater pressurized habitat with 2-meter Martian regolith shielding and 98% closed-loop O2/H2O ECLSS.")
        sbnd = gr.Textbox(label="Boundary Conditions", value="Ambient CO2 610 Pa, surface temp -60C, GCR flux solar-minimum")
        sobs = gr.Textbox(label="Key Observables", value="Annual GCR dose attenuated to ~180 mSv; closed-loop oxygen recovery 98.4%")
        b4, out4 = gr.Button("Run Compliant Simulation & Zoom Limitations", variant="primary"), gr.JSON(label="Scientific Regime, Governing Laws & Explicit Limitations")
        b4.click(run_sci, [sdom, ssys, sbnd, sobs], [out4])

if __name__ == "__main__":
    demo.launch()
        
