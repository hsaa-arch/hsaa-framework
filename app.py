import gradio as gr
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, EntailmentGuard, DhatuOntology
from src.hsaa_production_studio import ProductionStudioDirector, VALID_GENDERS, VALID_AGES, VALID_PITCHES, VALID_EMOTIONS
from src.hsaa_multimodal import SUPPORTED_AUDIO_CATEGORIES
from src.hsaa_world_engine import MultiDimensionalWorldEngine, SUPPORTED_DIMENSIONS
from src.hsaa_scientific_sim import ScientificSimulationEngine, SCIENTIFIC_DOMAINS
from src.hsaa_cyber_defense import DefensiveCyberMemoryEngine, DEFENSIVE_DOMAINS
from src.hsaa_human_control import HumanControlGovernanceGuard

vault = HSAAVault()
vec_index = DisposableVectorIndex(vault)
studio = ProductionStudioDirector(vault, vec_index)
world_engine = MultiDimensionalWorldEngine(vault, vec_index)
sci_engine = ScientificSimulationEngine(vault, vec_index)
cyber_engine = DefensiveCyberMemoryEngine(vault, vec_index)
human_gov = HumanControlGovernanceGuard()


def _pair(nid0, nid1, root, concept, m0, m1):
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


def run_text(op_id, approved, paragraph, hint):
    ok_gov, gov_msg = human_gov.authorize_action(f"{hint} {paragraph}", op_id, approved)
    if not ok_gov:
        return gov_msg, {"blocked_by": "HumanControlGovernanceGuard", "reason": gov_msg}
    if not paragraph.strip():
        return "Please enter a paragraph.", {}
    root = DhatuOntology.canonicalize("√kṛ (to do / transform)", f"{hint} {paragraph}")
    short_eng = " ".join(paragraph.strip().split()[:14])
    audit = vault.ingest_nodes(_pair("demo_t0", "demo_t1", root, hint or "Mechanism", short_eng, paragraph.strip()), source_text=paragraph)
    vec_index.rebuild()
    ok, score = EntailmentGuard.verify_ingestion_entailment(paragraph, short_eng)
    return f"{gov_msg} | Accepted: {audit['accepted']} | Entailment: {score} ({'PASS' if ok else 'FAIL'})", vault.nodes.get("demo_t0", {})


def run_studio(op_id, approved, cname, cgen, cage, cpitch, cemo, caud, cdial):
    ok_gov, gov_msg = human_gov.authorize_action(f"{cname} {cage} {cdial}", op_id, approved)
    if not ok_gov:
        return {"blocked_by": "HumanControlGovernanceGuard", "reason": gov_msg}
    try:
        studio.register_character("char_1", cname, cgen, cage, cpitch, "Protagonist")
    except ValueError as err:
        return {"error": str(err)}
    res = studio.direct_scene_tree("s3://studio/ep1.mp4", _pair("scene_t0", "scene_t1", "√kṛ (to do / transform)", "Vocal Cue", "Scene beat", cdial),
                                   {"scene_t1": {"character_id": "char_1", "emotion": cemo, "pitch": cpitch, "background_audio": caud, "dialogue": cdial}})
    return res if res.get("rejected") else studio.get_performance_cue("scene_t0", 0)


def run_world(op_id, approved, wname, wdim, wact, wenv, wnpc):
    ok_gov, gov_msg = human_gov.authorize_action(f"{wname} {wact} {wenv}", op_id, approved)
    if not ok_gov:
        return {"blocked_by": "HumanControlGovernanceGuard", "reason": gov_msg}
    try:
        world_engine.define_world("w_1", wname, wdim, "Causal physics", "Spatial audio")
    except ValueError as err:
        return {"error": str(err)}
    res = world_engine.simulate_action_reaction_tree("w_1", _pair("world_t0", "world_t1", "√sthā (to exist / stand)", "Action-Reaction", "World action", f"{wact} -> {wenv}"),
                                                     {"world_t1": {"character_action": wact, "environment_reaction": wenv, "npc_crowd_reaction": wnpc}})
    return res if res.get("rejected") else world_engine.zoom_world_reaction("world_t0", 0)


def run_sci(op_id, approved, sdom, ssys, sbnd, sobs):
    ok_gov, gov_msg = human_gov.authorize_action(f"{sdom} {ssys} {sbnd}", op_id, approved)
    if not ok_gov:
        return {"blocked_by": "HumanControlGovernanceGuard", "reason": gov_msg}
    res = sci_engine.register_simulation_tree(sdom, _pair("sci_t0", "sci_t1", "√budh (to awaken / know)", "Regime & Limitations", f"Simulation in {sdom}", ssys),
                                            {"sci_t1": {"system_description": ssys, "boundary_conditions": sbnd, "key_observables": {"summary": sobs}}})
    return res if res.get("rejected") else sci_engine.zoom_scientific_state("sci_t0", 0)


def run_cyber(op_id, approved, cdom, ctrl_desc, failed_logins, egress_mb, ip_sens):
    ok_gov, gov_msg = human_gov.authorize_action(f"{cdom} {ctrl_desc}", op_id, approved)
    if not ok_gov:
        return {"blocked_by": "HumanControlGovernanceGuard", "reason": gov_msg}
    posture = cyber_engine.evaluate_active_defense(int(failed_logins), float(egress_mb), failed_logins >= 10, ip_sens)
    res = cyber_engine.register_defensive_tree(cdom, _pair("cyb_t0", "cyb_t1", "√rakṣ (to protect / preserve)", "Defensive & IP Control", f"Defensive policy in {cdom}", ctrl_desc),
                                             {"cyb_t1": {"control_description": ctrl_desc}})
    return res if res.get("rejected") else {"active_containment": posture, **cyber_engine.zoom_defensive_control("cyb_t0", 0)}


with gr.Blocks(title="HSAA v6.0 Human-Governed Explorer") as demo:
    gr.Markdown("# HSAA v6.0: Human-Governed Neuro-Symbolic Memory, Studio, World, Science & Cyber Defense")
    with gr.Row():
        op_id = gr.Textbox(label="Human Operator ID (Required)", value="human_operator_1")
        approved = gr.Checkbox(label="Explicit Human Instruction Approval (No Free-Will Execution)", value=True)
        halt_btn = gr.Button("EMERGENCY HALT", variant="stop")
        resume_btn = gr.Button("Human Sign-Off Resume")
    gov_status = gr.Textbox(label="Human Governance Status", value="ACTIVE — Strictly awaiting explicit human instructions")
    halt_btn.click(lambda op: str(human_gov.emergency_halt(op or "operator")), [op_id], [gov_status])
    resume_btn.click(lambda op: str(human_gov.resume_with_human_signoff(op or "operator", "Verified by human")), [op_id], [gov_status])

    with gr.Tab("1. Pāṇinian Compression"):
        txt = gr.Textbox(label="Technical Paragraph", lines=2, value="Quantum computers use superposition and entanglement to perform complex calculations swiftly.")
        hint = gr.Textbox(label="Domain Hint", value="quantum")
        b1, s1, j1 = gr.Button("Compress & Verify", variant="primary"), gr.Textbox(label="Audit & Entailment"), gr.JSON(label="Tier-0 Sūtra Seed")
        z1, z1_out = gr.Button("Deterministic Zoom"), gr.JSON(label="Tier-1 Vṛtti Node")
        b1.click(run_text, [op_id, approved, txt, hint], [s1, j1])
        z1.click(lambda: vault.zoom("demo_t0", 0) if "demo_t0" in vault.nodes else {"error": "Compress first"}, [], [z1_out])

    with gr.Tab("2. Ethical Voice & Audio Studio"):
        with gr.Row():
            cname, cgen, cage = gr.Textbox(label="Adult Character", value="Captain Aria"), gr.Dropdown(sorted(VALID_GENDERS), value="female", label="Gender"), gr.Dropdown(sorted(VALID_AGES), value="adult", label="Age")
            cpitch, cemo, caud = gr.Dropdown(sorted(VALID_PITCHES), value="medium", label="Pitch"), gr.Dropdown(sorted(VALID_EMOTIONS), value="calm", label="Emotion"), gr.Dropdown(sorted(SUPPORTED_AUDIO_CATEGORIES), value="music", label="Audio")
        cdial = gr.Textbox(label="Dialogue / Scene Line", value="All navigation beacons are locked onto the orbital relay.")
        b2, out2 = gr.Button("Direct Scene & Zoom Cue", variant="primary"), gr.JSON(label="Production & Vocal Cue")
        b2.click(run_studio, [op_id, approved, cname, cgen, cage, cpitch, cemo, caud, cdial], [out2])

    with gr.Tab("3. Dimensional World"):
        with gr.Row():
            wname, wdim = gr.Textbox(label="World Name", value="Aetheris Prime"), gr.Dropdown(sorted(SUPPORTED_DIMENSIONS), value="4D_spatiotemporal", label="Dimension")
        wact = gr.Textbox(label="Character Action", value="Activates harmonic resonance crystal at the central spire")
        wenv = gr.Textbox(label="Environment Response", value="Gravity waves stabilize and crystalline bridges illuminate")
        wnpc = gr.Textbox(label="NPC Response", value="Archivists gather in awe as harmonic chimes echo")
        b3, out3 = gr.Button("Simulate & Zoom Reaction", variant="primary"), gr.JSON(label="World State & Surrounding Response")
        b3.click(run_world, [op_id, approved, wname, wdim, wact, wenv, wnpc], [out3])

    with gr.Tab("4. Scientific & Aerospace Sim"):
        sdom = gr.Dropdown(sorted(SCIENTIFIC_DOMAINS.keys()), value="multiplanet_human_survivability", label="Research Domain")
        ssys = gr.Textbox(label="System / Hypothesis", value="Jezero Crater habitat with 2m Martian regolith shielding and 98% closed-loop ECLSS.")
        sbnd = gr.Textbox(label="Boundary Conditions", value="Ambient CO2 610 Pa, -60C, solar-minimum GCR flux")
        sobs = gr.Textbox(label="Key Observables", value="Annual GCR dose ~180 mSv; O2 recovery 98.4%")
        b4, out4 = gr.Button("Run Simulation & Zoom Limitations", variant="primary"), gr.JSON(label="Scientific Regime & Explicit Limitations")
        b4.click(run_sci, [op_id, approved, sdom, ssys, sbnd, sobs], [out4])

    with gr.Tab("5. Cyber Defense & IP Shield"):
        cdom = gr.Dropdown(sorted(DEFENSIVE_DOMAINS.keys()), value="intellectual_property_and_digital_assets", label="Defensive Domain")
            ctrl_desc = gr.Textbox(label="Defensive Control & IP Policy (PII auto-redacted)", value="Enforce hardware KMS encryption, cryptographic watermarking, and DLP egress lock for user alice@example.com from 10.0.4.12.")
        with gr.Row():
            flog, egress, ipsens = gr.Number(label="Failed Logins / Min", value=12), gr.Number(label="Egress Spike (MB)", value=650), gr.Dropdown(["standard", "high", "critical"], value="critical", label="IP Asset Sensitivity")
        b5, out5 = gr.Button("Evaluate Active Defense & Zoom IP Shield", variant="primary"), gr.JSON(label="Active Containment & PII-Redacted Control")
        b5.click(run_cyber, [op_id, approved, cdom, ctrl_desc, flog, egress, ipsens], [out5])

if __name__ == "__main__":
    demo.launch()
                                                                                              
