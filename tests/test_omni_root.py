from src.hsaa_prototype import HSAAVault
from src.hsaa_hyperscale import ShardedKVStore
from src.hsaa_omni_root import UniversalOmniRootMesh


def test_complete_omni_root_zero_schema_media_ocr_and_synthesis():
    vault = HSAAVault()
    shards = ShardedKVStore(num_shards=8)
    mesh = UniversalOmniRootMesh(vault, sharded_store=shards, max_peers_per_tag=64)

    full_mars = "Two-meter Martian regolith attenuates Galactic Cosmic Rays with subtle secondary neutron scattering."
    r1 = mesh.auto_ingest_unstructured("mars_doc", full_mars, domain="aerospace")
    assert len(r1["compressed_seed"].split()) <= 10

    mesh.ingest_image_text_as_omni_root("blueprint_img", "s3://docs/blueprint.png", "Security blueprint: regolith radiation barrier.", bbox=[0.1, 0.1, 0.9, 0.9])
    mesh.ingest_video_frame_text_as_omni_root("lecture_vid_42s", "s3://videos/mars_brief.mp4", timestamp_sec=42.5, extracted_frame_text="Slide 4: Martian regolith shielding test results.", frame_index=1020)

    meta = mesh.synthesize_emergent_root("meta_shield", ["mars_doc", "blueprint_img", "lecture_vid_42s"], "Unified Regolith Radiation Shielding")
    assert len(meta["bridged_roots"]) == 3

    jumps = mesh.omni_jump("lecture_vid_42s", include_full_nuance=True)
    by_id = {j["target_node_id"]: j for j in jumps}
    assert by_id["mars_doc"]["full_payload"] == full_mars
    assert by_id["blueprint_img"]["media_ref"]["modality"] == "image_text"
    assert vault.nodes["lecture_vid_42s"]["media_ref"]["timestamp_sec"] == 42.5
