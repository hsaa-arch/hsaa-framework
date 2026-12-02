import gradio as gr
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, EntailmentGuard, DhatuOntology
from src.hsaa_production_studio import ProductionStudioDirector, VALID_GENDERS, VALID_AGES, VALID_PITCHES, VALID_EMOTIONS
from src.hsaa_multimodal import SUPPORTED_AUDIO_CATEGORIES
from src.hsaa_world_engine import MultiDimensionalWorldEngine, SUPPORTED_DIMENSIONS
from src.hsaa_scientific_sim import ScientificSimulationEngine, SCIENTIFIC_DOMAINS
from src.hsaa_cyber_defense import DefensiveCyberMemoryEngine, DEFENSIVE_DOMAINS
from src.hsaa_human_control import HumanControlGovernanceGuard
from src.hsaa_omni_root import UniversalOmniRootMesh

vault, human_gov = HSAAVault(), HumanControlGovernanceGuard()
vec_index = DisposableVectorIndex(vault)
studio, world_engine = ProductionStudioDirector(vault, vec_index), MultiDimensionalWorldEngine(vault, vec_index)
sci_engine, cyber_engine = ScientificSimulationEngine(vault, vec_index), DefensiveCyberMemoryEngine(vault, vec_index)
omni_mesh = UniversalOmniRootMesh(vault)


def run_paninian_veto_demo(query: str) -> str:
    from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, DhatuOntology
    v = HSAAVault()
    idx = DisposableVectorIndex(v)
    s_know = DhatuOntology.synthesize_paninian_sutra("√budh (to awaken / know)", "theory", "Quantum shield theory paper")["sanskrit_sutra"]
    v.ingest_nodes([{"node_id": "k0", "tier": 0, "dhatu_root": "√budh (to awaken / know)", "sanskrit_sutra": s_know, "literal_meaning": "Quantum shield theory paper", "hooks": []}])
    idx.add_node("k0")
    unvetoed = idx.search(query, enforce_symbolic_veto=False)
    vetoed = idx.search(query, enforce_symbolic_veto=True)
    return f"Unvetoed Vector Hits: {unvetoed}\nPāṇinian Vetoed Hits: {vetoed} (False Positives Blocked!)"




def _pair(nid0, nid1, root, concept, m0, m1):
    return [
        {"node_id": nid0, "tier": 0, "tier_label": "Sūtra", "dhatu_root": root, "sanskrit_sutra": "सारभूतं ज्ञानं संक्षिप्तसूत्रेण सुरक्षितं तिष्ठति।", "transliteration": "Sārabhūtaṃ jñānaṃ saṃkṣipta-sūtreṇa surakṣitaṃ tiṣṭhati.", "literal_meaning": m0, "hooks": [{"sanskrit_stem": "विस्तृतवृत्ति", "transliteration": "Vistṛta-vṛtti", "concept": concept, "target_node_id": nid1}]},
        {"node_id": nid1, "tier": 1, "tier_label": "Vṛtti", "dhatu_root": root, "sanskrit_sutra": "विस्तृतं विवरणं मूलग्रन्थेन सह प्रमाणितं भवति।", "transliteration": "Vistṛtaṃ vivaraṇaṃ mūla-granthena saha pramāṇitaṃ bhavati.", "literal_meaning": m1, "hooks": []},
    ]


def run_text(op_id, approved, paragraph, hint):
    ok_g, msg = human_gov.authorize_action(f"{hint} {paragraph}", op_id, approved)
    if not ok_g: return msg, {"blocked_by": "HumanControlGovernanceGuard", "reason": msg}
    root = DhatuOntology.canonicalize("√kṛ (to do / transform)", f"{hint} {paragraph}")
    short_eng = " ".join(paragraph.strip().split()[:14])
    audit = vault.ingest_nodes(_pair("demo_t0", "demo_t1", root, hint or "Mechanism", short_eng, paragraph.strip()), source_text=paragraph)
    vec_index.rebuild(); ok, score = EntailmentGuard.verify_ingestion_entailment(paragraph, short_eng)
    return f"{msg} | Accepted: {audit['accepted']} | Entailment: {score} ({'PASS' if ok else 'FAIL'})", vault.nodes.get("demo_t0", {})


def run_studio(op_id, approved, cname, cgen, cage, cpitch, cemo, caud, cdial):
    ok_g, msg = human_gov.authorize_action(f"{cname} {cage} {cdial}", op_id, approved)
    if not ok_g: return {"blocked_by": "HumanControlGovernanceGuard", "reason": msg}
    try: studio.register_character("char_1", cname, cgen, cage, cpitch, "Protagonist")
    except ValueError as err: return {"error": str(err)}
    res = studio.direct_scene_tree("s3://studio/ep1.mp4", _pair("scene_t0", "scene_t1", "√kṛ (to do / transform)", "Vocal Cue", "Scene beat", cdial), {"scene_t1": {"character_id": "char_1", "emotion": cemo, "pitch": cpitch, "background_audio": caud, "dialogue": cdial}})
    return res if res.get("rejected") else studio.get_performance_cue("scene_t0", 0)


def run_world(op_id, approved, wname, wdim, wact, wenv, wnpc):
    ok_g, msg = human_gov.authorize_action(f"{wname} {wact} {wenv}", op_id, approved)
    if not ok_g: return {"blocked_by": "HumanControlGovernanceGuard", "reason": msg}
    try: world_engine.define_world("w_1", wname, wdim, "Causal physics", "Spatial audio")
    except ValueError as err: return {"error": str(err)}
    res = world_engine.simulate_action_reaction_tree("w_1", _pair("world_t0", "world_t1", "√sthā (to exist / stand)", "Action-Reaction", "World action", f"{wact} -> {wenv}"), {"world_t1": {"character_action": wact, "environment_reaction": wenv, "npc_crowd_reaction": wnpc}})
    return res if res.get("rejected") else world_engine.zoom_world_reaction("world_t0", 0)


def run_sci(op_id, approved, sdom, ssys, sbnd, sobs):
    ok_g, msg = human_gov.authorize_action(f"{sdom} {ssys} {sbnd}", op_id, approved)
    if not ok_g: return {"blocked_by": "HumanControlGovernanceGuard", "reason": msg}
    res = sci_engine.register_simulation_tree(sdom, _pair("sci_t0", "sci_t1", "√budh (to awaken / know)", "Regime & Limitations", f"Simulation in {sdom}", ssys), {"sci_t1": {"system_description": ssys, "boundary_conditions": sbnd, "key_observables": {"summary": sobs}}})
    return res if res.get("rejected") else sci_engine.zoom_scientific_state("sci_t0", 0)


def run_cyber(op_id, approved, cdom, ctrl_desc, flog, egress, ip_sens):
    ok_g, msg = human_gov.authorize_action(f"{cdom} {ctrl_desc}", op_id, approved)
    if not ok_g: return {"blocked_by": "HumanControlGovernanceGuard", "reason": msg}
    posture = cyber_engine.evaluate_active_defense(int(flog), float(egress), flog >= 10, ip_sens)
    res = cyber_engine.register_defensive_tree(cdom, _pair("cyb_t0", "cyb_t1", "√rakṣ (to protect / preserve)", "Defensive & IP Control", f"Defensive policy in {cdom}", ctrl_desc), {"cyb_t1": {"control_description": ctrl_desc}})
    return res if res.get("rejected") else {"active_containment": posture, **cyber_engine.zoom_defensive_control("cyb_t0", 0)}


def run_omni(op_id, approved, nid, modality, raw_txt, media_uri, ts_sec):
    ok_g, msg = human_gov.authorize_action(f"{nid} {raw_txt}", op_id, approved)
    if not ok_g: return {"blocked_by": "HumanControlGovernanceGuard", "reason": msg}
    if modality == "image_text": info = omni_mesh.ingest_image_text_as_omni_root(nid, media_uri, raw_txt)
    elif modality == "video_frame_text": info = omni_mesh.ingest_video_frame_text_as_omni_root(nid, media_uri, float(ts_sec), raw_txt)
    else: info = omni_mesh.auto_ingest_unstructured(nid, raw_txt)
    omni_mesh.weave_existing_vault()
    return {"ingested_omni_root": info, "direct_o1_jumps_with_full_nuance": omni_mesh.omni_jump(nid, include_full_nuance=True)}


with gr.Blocks(title="HSAA v6.0 Human-Governed OmniRoot Explorer") as demo:
    gr.Markdown("# HSAA v6.0: Human-Governed Neuro-Symbolic Memory, Studio, World, Science, Cyber & OmniRoot Mesh")
    with gr.Row():
        op_id, approved = gr.Textbox(label="Human Operator ID", value="human_operator_1"), gr.Checkbox(label="Explicit Human Approval", value=True)
        halt_btn, resume_btn = gr.Button("EMERGENCY HALT", variant="stop"), gr.Button("Human Sign-Off Resume")
    gov_status = gr.Textbox(label="Human Governance Status", value="ACTIVE — Strictly awaiting explicit human instructions")
    halt_btn.click(lambda op: str(human_gov.emergency_halt(op or "operator")), [op_id], [gov_status])
    resume_btn.click(lambda op: str(human_gov.resume_with_human_signoff(op or "operator", "Verified by human")), [op_id], [gov_status])

    with gr.Tab("1. Pāṇinian Compression"):
        txt, hint = gr.Textbox(label="Technical Paragraph", lines=2, value="Quantum computers use superposition and entanglement to perform complex calculations swiftly."), gr.Textbox(label="Domain Hint", value="quantum")
        b1, s1, j1 = gr.Button("Compress & Verify", variant="primary"), gr.Textbox(label="Audit & Entailment"), gr.JSON(label="Tier-0 Sūtra Seed")
        z1, z1_out = gr.Button("Deterministic Zoom"), gr.JSON(label="Tier-1 Vṛtti Node")
        b1.click(run_text, [op_id, approved, txt, hint], [s1, j1]); z1.click(lambda: vault.zoom("demo_t0", 0) if "demo_t0" in vault.nodes else {"error": "Compress first"}, [], [z1_out])

    with gr.Tab("2. Ethical Voice & Studio"):
        with gr.Row():
            cname, cgen, cage = gr.Textbox(label="Adult Character", value="Captain Aria"), gr.Dropdown(sorted(VALID_GENDERS), value="female", label="Gender"), gr.Dropdown(sorted(VALID_AGES), value="adult", label="Age")
            cpitch, cemo, caud = gr.Dropdown(sorted(VALID_PITCHES), value="medium", label="Pitch"), gr.Dropdown(sorted(VALID_EMOTIONS), value="calm", label="Emotion"), gr.Dropdown(sorted(SUPPORTED_AUDIO_CATEGORIES), value="music", label="Audio")
        cdial = gr.Textbox(label="Dialogue / Scene Line", value="All navigation beacons are locked onto the orbital relay.")
        b2, out2 = gr.Button("Direct Scene & Zoom Cue", variant="primary"), gr.JSON(label="Production & Vocal Cue")
        b2.click(run_studio, [op_id, approved, cname, cgen, cage, cpitch, cemo, caud, cdial], [out2])

    with gr.Tab("3. Dimensional World"):
        with gr.Row(): wname, wdim = gr.Textbox(label="World Name", value="Aetheris Prime"), gr.Dropdown(sorted(SUPPORTED_DIMENSIONS), value="4D_spatiotemporal", label="Dimension")
        wact, wenv, wnpc = gr.Textbox(label="Character Action", value="Activates harmonic resonance crystal"), gr.Textbox(label="Environment Response", value="Gravity waves stabilize and bridges glow"), gr.Textbox(label="NPC Response", value="Archivists gather in awe")
        b3, out3 = gr.Button("Simulate & Zoom Reaction", variant="primary"), gr.JSON(label="World State & Surrounding Response")
        b3.click(run_world, [op_id, approved, wname, wdim, wact, wenv, wnpc], [out3])

    with gr.Tab("4. Scientific & Aerospace"):
        sdom = gr.Dropdown(sorted(SCIENTIFIC_DOMAINS.keys()), value="multiplanet_human_survivability", label="Research Domain")
        ssys, sbnd, sobs = gr.Textbox(label="System / Hypothesis", value="Jezero Crater habitat with 2m regolith shielding and 98% closed-loop ECLSS."), gr.Textbox(label="Boundary Conditions", value="610 Pa CO2, -60C"), gr.Textbox(label="Observables", value="180 mSv/yr GCR")
        b4, out4 = gr.Button("Run Simulation & Zoom Limitations", variant="primary"), gr.JSON(label="Scientific Regime & Explicit Limitations")
        b4.click(run_sci, [op_id, approved, sdom, ssys, sbnd, sobs], [out4])

    with gr.Tab("5. Cyber Defense & IP Shield"):
            cdom = gr.Dropdown(sorted(DEFENSIVE_DOMAINS.keys()), value="intellectual_property_and_digital_assets", label="Defensive Domain")
        ctrl_desc = gr.Textbox(label="Defensive Control & IP Policy (PII auto-redacted)", value="Enforce KMS encryption and DLP lock for alice@example.com from 10.0.4.12.")
        with gr.Row(): flog, egress, ipsens = gr.Number(label="Failed Logins / Min", value=12), gr.Number(label="Egress Spike (MB)", value=650), gr.Dropdown(["standard", "high", "critical"], value="critical", label="IP Sensitivity")
        b5, out5 = gr.Button("Evaluate Active Defense & Zoom IP Shield", variant="primary"), gr.JSON(label="Active Containment & PII-Redacted Control")
        b5.click(run_cyber, [op_id, approved, cdom, ctrl_desc, flog, egress, ipsens], [out5])

    with gr.Tab("6. Universal OmniRoot Mesh"):
        with gr.Row():
            onid = gr.Textbox(label="OmniRoot ID", value="brief_vid_42s")
            omod = gr.Dropdown(["unstructured_text", "image_text", "video_frame_text"], value="video_frame_text", label="Input Modality")
            ouri = gr.Textbox(label="Media URI (if Image/Video)", value="s3://videos/mars_brief.mp4")
            ots = gr.Number(label="Video Timestamp (sec)", value=42.5)
        otxt = gr.Textbox(label="Raw Text or Extracted Image/Video Frame OCR Text", value="Martian regolith shielding protects crew from cosmic radiation and locks habitat systems.")
        b6, out6 = gr.Button("Ingest as OmniRoot & Execute O(1) Cross-Domain Jump", variant="primary"), gr.JSON(label="Compressed OmniRoot & Direct O(1) Full-Nuance Jumps")
        b6.click(run_omni, [op_id, approved, onid, omod, otxt, ouri, ots], [out6])

if __name__ == "__main__":
    demo.launch()
        
