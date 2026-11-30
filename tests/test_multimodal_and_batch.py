from src.hsaa_prototype import HSAAVault, DisposableVectorIndex
from src.hsaa_multimodal import MultimodalMediaAdapter
from src.hsaa_batch_quantizer import DynamicMicroBatcher


def test_multimodal_video_and_image_zoom():
    vault = HSAAVault()
    index = DisposableVectorIndex(vault)
    adapter = MultimodalMediaAdapter(vault, index)

    video_nodes = [
        {
            "node_id": "vid_t0",
            "tier": 0,
            "tier_label": "Sūtra",
            "dhatu_root": "√kṛ (to do / transform)",
            "sanskrit_sutra": "यन्त्रचालनस्य मुख्यक्रमः संक्षिप्तसूत्रेण दर्शितः।",
            "transliteration": "Yantra-cālanasya mukhya-kramaḥ saṃkṣipta-sūtreṇa darśitaḥ.",
            "literal_meaning": "Core assembly sequence demonstrated in factory video.",
            "hooks": [
                {
                    "sanskrit_stem": "विद्युत्संयोजनम्",
                    "transliteration": "Vidyut-saṃyojanam",
                    "concept": "Battery Weld Step",
                    "target_node_id": "vid_t1_weld",
                }
            ],
        },
        {
            "node_id": "vid_t1_weld",
            "tier": 1,
            "tier_label": "Vṛtti",
            "dhatu_root": "√kṛ (to do / transform)",
            "sanskrit_sutra": "द्वितीयचरणे विद्युत्कोशस्य संयोजनं क्रियते।",
            "transliteration": "Dvitīya-caraṇe vidyut-kośasya saṃyojanaṃ kriyate.",
            "literal_meaning": "Laser welding of battery busbars occurs in step two.",
            "hooks": [],
        },
    ]

    res = adapter.register_video_tree(
        media_uri="s3://factory-vault/assembly_01.mp4",
        nodes=video_nodes,
        timestamps={"vid_t0": {"start_sec": 0.0, "end_sec": 600.0}, "vid_t1_weld": {"start_sec": 142.5, "end_sec": 198.0}},
    )
    assert res["accepted"] == ["vid_t0", "vid_t1_weld"]

    clip = adapter.zoom_to_media_clip("vid_t0", 0)
    assert clip["media_pointer"]["modality"] == "video"
    assert clip["media_pointer"]["start_sec"] == 142.5
    assert clip["media_pointer"]["end_sec"] == 198.0


def test_1bit_binary_quantization_and_micro_batch_nli():
    batcher = DynamicMicroBatcher(batch_size=64, dim=128)
    bits = batcher.encode_1bit_binary_batch([
        "Quantum entanglement links subatomic particles",
        "Quantum entanglement links subatomic particles",
        "Medieval agricultural crop rotation schedules",
    ])
    assert batcher.hamming_similarity(bits[0], bits[1]) == 1.0
    assert batcher.hamming_similarity(bits[0], bits[2]) < 0.85

    verdicts = batcher.verify_entailment_batch([
        ("Laser welding joins battery busbars.", "Battery busbars are joined via laser welding."),
        ("Laser welding joins battery busbars.", "Bananas grow on tropical trees."),
    ])
    assert len(verdicts) == 2
    assert verdicts[0]["entailed"] is True
    assert verdicts[1]["entailed"] is False
  
