import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, HybridMemoryRouter, DhatuOntology
from src.hsaa_hyperscale import (
    ShardedKVStore,
    TemporalVersionManager,
    SambandhaBridgeGraph,
    QuantizedHybridRRFIndex,
)

app = FastAPI(title="HSAA Neuro-Symbolic Archival API", version="6.0.0")
VAULT_DB_PATH = os.getenv("HSAA_DB_PATH", "hsaa_vault.db")
vault = HSAAVault(db_path=VAULT_DB_PATH)
vec_index = DisposableVectorIndex(vault)
hybrid_router = HybridMemoryRouter(vault, vec_index)

# Hyperscale Subsystem (Sharded WAL KV + Temporal Versioning + Saṃbandha Bridges + Int8 BM25/Dense RRF)
sharded_store = ShardedKVStore(num_shards=4)
temporal_mgr = TemporalVersionManager(sharded_store)
bridge_graph = SambandhaBridgeGraph()
rrf_index = QuantizedHybridRRFIndex(dim=128)


class IngestPayload(BaseModel):
    nodes: List[Dict[str, Any]]
    source_text: Optional[str] = None


class StreamEventPayload(BaseModel):
    event_id: str
    is_volatile_stream: bool = True
    payload: Any
    ttl_seconds: int = 300
    source_text: Optional[str] = None


class SupersedePayload(BaseModel):
    old_node_id: str
    new_node: Dict[str, Any]


class BridgePayload(BaseModel):
    from_node_id: str
    relation: str
    to_node_id: str
    shared_entity: str


@app.post("/ingest")
def ingest(payload: IngestPayload):
    result = vault.ingest_nodes(payload.nodes, source_text=payload.source_text)
    vec_index.rebuild()
    for nid in result["accepted"]:
        node = vault.nodes[nid]
        sharded_store.put(node)
        if node.get("tier") == 0:
            rrf_index.add(nid, f"{node['literal_meaning']} {node['dhatu_root']}")
    return result


@app.post("/ingest/stream")
def ingest_stream(event: StreamEventPayload):
    return hybrid_router.ingest_event(
        event.event_id, event.is_volatile_stream, event.payload, event.ttl_seconds, event.source_text
    )


@app.post("/hyperscale/supersede")
def hyperscale_supersede(payload: SupersedePayload):
    res = temporal_mgr.supersede(payload.old_node_id, payload.new_node)
    if payload.new_node.get("tier") == 0:
        rrf_index.add(payload.new_node["node_id"], payload.new_node.get("literal_meaning", ""))
    return res


@app.post("/hyperscale/bridge")
def hyperscale_bridge(payload: BridgePayload):
    bridge_graph.link(
        payload.from_node_id,
        payload.to_node_id,
        relation=payload.relation,
        shared_entity=payload.shared_entity,
    )
    return {"linked": True, "bridges": bridge_graph.traverse_bridges(payload.from_node_id, store=sharded_store)}


@app.get("/hyperscale/query")
def hyperscale_query(q: str, top_k: int = 3):
    hits = rrf_index.search_rrf(q, sharded_store, top_k=top_k)
    return {
        "query": q,
        "matches": [
            {
                "node_id": nid,
                "rrf_score": sc,
                "node": sharded_store.get(nid),
                "cross_tree_bridges": bridge_graph.traverse_bridges(nid, store=sharded_store),
            }
            for nid, sc in hits
        ],
    }


@app.get("/query")
def query(q: str, top_k: int = 3):
    matches = vec_index.search(q, top_k=top_k)
    return {"query": q, "matches": [{"node_id": nid, "score": sc, "node": vault.nodes[nid]} for nid, sc in matches]}


@app.get("/query/hybrid")
def query_hybrid(q: str, top_k: int = 3):
    return hybrid_router.query_hybrid(q, top_k=top_k)


@app.get("/nodes/{node_id}/zoom/{hook_index}")
def zoom(node_id: str, hook_index: int = 0):
    try:
        return vault.zoom(node_id, hook_index)
    except (KeyError, IndexError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/audit")
def audit():
    return {
        "total_nodes": len(vault.nodes),
        "tier0_indexed": len(vec_index.ids),
        "ephemeral_events_cached": len(getattr(hybrid_router, "ephemeral_cache", {})),
        "storage_backend": f"sqlite-wal:{vault.db_path}",
        "hyperscale_shards": sharded_store.num_shards,
        "canonical_dhatu_roots": len(DhatuOntology.ROOTS),
        "vector_backend": getattr(vec_index, "backend", "numpy-cosine"),
    }
from src.hsaa_frontier_coprocessor import FrontierCoProcessorBridge

coprocessor = FrontierCoProcessorBridge(vault)

@app.post("/coprocessor/reasoning")
def coprocessor_reasoning(anchor_node_id: str, question: str, operator_id: str, approved: bool = False, signature: Optional[str] = None):
    try:
        return coprocessor.prepare_reasoning_packet(anchor_node_id, question, operator_id, approved, signature)
    except (KeyError, PermissionError) as err:
        raise HTTPException(status_code=403, detail=str(err))


@app.post("/coprocessor/orchestrate")
def coprocessor_orchestrate(task_id: str, raw_perception_text: str, media_uri: str, novel_goal: str, operator_id: str, modality: str = "multimodal_neural", approved: bool = False, signature: Optional[str] = None):
    try:
        return coprocessor.orchestrate_end_to_end_pipeline(task_id, raw_perception_text, media_uri, novel_goal, operator_id, modality, approved, signature)
    except (KeyError, PermissionError) as err:
        raise HTTPException(status_code=403, detail=str(err))


@app.post("/coprocessor/writeback")
def coprocessor_writeback(new_node_id: str, source_evidence: str, frontier_output: str, domain: str, concept_tags: List[str], operator_id: str, approved: bool = False, signature: Optional[str] = None):
    try:
        return coprocessor.commit_verified_synthesis(new_node_id, source_evidence, frontier_output, domain, concept_tags, operator_id, approved, signature)
    except (KeyError, PermissionError) as err:
        raise HTTPException(status_code=403, detail=str(err))


@app.post("/coprocessor/verify-code")
def coprocessor_verify_code(code_node_id: str, task_spec: str, generated_code: str, operator_id: str, approved: bool = False, signature: Optional[str] = None):
    try:
        return coprocessor.verify_and_commit_code(code_node_id, task_spec, generated_code, operator_id, approved, signature)
    except (KeyError, PermissionError) as err:
        raise HTTPException(status_code=403, detail=str(err)) 
from src.hsaa_it_governance import InformationTheoreticGovernanceGuard

it_gov = InformationTheoreticGovernanceGuard()


class ITExecutePayload(BaseModel):
    action_text: str
    operator_id: Optional[str] = None
    approved: bool = False
    nonce: Optional[str] = None
    tag: Optional[str] = None


@app.post("/v6/execute-it")
def execute_it(payload: ITExecutePayload):
    ok, msg = it_gov.authorize_action(
        action_text=payload.action_text,
        operator_id=payload.operator_id,
        approved=payload.approved,
        nonce=payload.nonce,
        tag=payload.tag,
    )
    if not ok:
        raise HTTPException(status_code=403, detail=msg)
    return {
        "authorized": True,
        "operator_id": payload.operator_id.strip() if payload.operator_id else "",
        "nonce": payload.nonce.strip() if payload.nonce else "",
        "message": msg,
        "scheme": "wegman-carter-mersenne-127",
    }


from src.hsaa_sambandha_reasoner import SambandhaPathFinder

path_finder = SambandhaPathFinder(vault=vault, bridge_graph=bridge_graph, store=sharded_store)


class MultiHopReasonPayload(BaseModel):
    start_node_id: str
    query: str
    target_node_id: Optional[str] = None
    max_hops: int = 3


@app.post("/v6/reason-multihop")
def reason_multihop(payload: MultiHopReasonPayload):
    try:
        result = path_finder.find_causal_paths(
            start_node_id=payload.start_node_id,
            query=payload.query,
            target_node_id=payload.target_node_id,
            max_hops=payload.max_hops,
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    if not result["accepted"]:
        raise HTTPException(status_code=403, detail=result)
    return result


from src.hsaa_batch_ingest import BatchSutraIngestor

batch_ingestor = BatchSutraIngestor(vault=vault, vec_index=vec_index, store=sharded_store)


class BatchIngestPayload(BaseModel):
    nodes: List[Dict[str, Any]]
    source_text: Optional[str] = ""
    query_context: Optional[str] = None
    quantization: str = "both"
    atomic: bool = False


@app.post("/v6/ingest-batch")
def ingest_batch_v6(payload: BatchIngestPayload):
    try:
        result = batch_ingestor.ingest_batch(
            nodes=payload.nodes,
            source_text=payload.source_text or "",
            query_context=payload.query_context,
            quantization=payload.quantization,
            atomic=payload.atomic,
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    if result["rolled_back"]:
        raise HTTPException(status_code=422, detail=result)
    return result


from src.hsaa_compute_router import MatrixComputeBypassRouter
from src.hsaa_protocols import create_default_registry

plugin_registry = create_default_registry()
compute_router = MatrixComputeBypassRouter(
    registry=plugin_registry,
    vault=vault,
    path_finder=path_finder,
    it_gov=it_gov,
)


class RouteComputePayload(BaseModel):
    workload_type: str
    params: Dict[str, Any] = {}
    matrix_dim: int = 0
    omega_exponent: Optional[float] = None


@app.post("/v6/route-compute")
def route_compute(payload: RouteComputePayload):
    try:
        decision = compute_router.route(
            workload_type=payload.workload_type,
            params=payload.params,
            matrix_dim=payload.matrix_dim,
            omega_exponent=payload.omega_exponent,
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    data = decision.to_dict()
    if not decision.accepted:
        raise HTTPException(status_code=403, detail=data)
    return data


from src.hsaa_latent_imagination import LatentImaginationEngine, LatentWorldSimulator

latent_simulator = LatentWorldSimulator(dim=vec_index.dim)
plugin_registry.swap("world_model", latent_simulator)
imagination_engine = LatentImaginationEngine(
    vault=vault,
    vec_index=vec_index,
    simulator=latent_simulator,
    compute_router=compute_router,
)


class ImaginePayload(BaseModel):
    mode: str = "latent"
    rollout_type: str = "interpolation"
    query: str = ""
    seed_node_id: Optional[str] = None
    target_node_id: Optional[str] = None
    seed_vector: Optional[List[float]] = None
    target_vector: Optional[List[float]] = None
    perturbation: Optional[List[float]] = None
    perturbation_scale: float = 0.25
    steps: int = 5
    alpha: float = 0.35
    tolerance: float = 1e-2
    world_id: str = "default_world"
    dimension_type: str = "3D_spatial"
    physical_state: Optional[Dict[str, Any]] = None
    dt: float = 0.1
    gravity: Optional[List[float]] = None
    damping: float = 0.0
    external_force: Optional[List[float]] = None
    agents: Optional[List[Dict[str, Any]]] = None
    obstacles: Optional[List[Dict[str, Any]]] = None
    bounds: Optional[Dict[str, List[float]]] = None
    energy_tolerance: float = 1e-3
    conservation_tolerance: float = 1e-3
    min_collision_margin: float = 0.2
    min_separation_margin: float = 0.5
    cooperation_weight: float = 1.0
    adversarial_aggression: float = 1.0
    omega_exponent: Optional[float] = None
    num_branches: int = 1
    branch_configs: Optional[List[Dict[str, Any]]] = None
    check_step_neighbors: bool = False
    strict_all: bool = False


@app.post("/v6/imagine")
def imagine_v6(payload: ImaginePayload):
    try:
        result = imagination_engine.imagine(**payload.model_dump())
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    if not result["accepted"]:
        raise HTTPException(status_code=403, detail=result)
    return result


from src.hsaa_rsi_optimizer import BoundedRecursiveSelfImprover

rsi_optimizer = BoundedRecursiveSelfImprover(
    it_gov=it_gov,
    vault=vault,
    vec_index=vec_index,
    imagination_engine=imagination_engine,
)


class RSIEvolvePayload(BaseModel):
    iterations: int = 5
    population_size: int = 4
    seed: int = 42
    mutation_rate: float = 0.25
    initial_override: Optional[Dict[str, Any]] = None
    candidate_override: Optional[Dict[str, Any]] = None
    promote: bool = False
    approved: bool = False
    operator_id: Optional[str] = None
    nonce: Optional[str] = None
    tag: Optional[str] = None
    action_text: Optional[str] = None
    benchmark_probes: Optional[List[Dict[str, Any]]] = None


@app.post("/v6/rsi-evolve")
def rsi_evolve_v6(payload: RSIEvolvePayload):
    try:
        result = rsi_optimizer.evolve(**payload.model_dump())
    except PermissionError as err:
        raise HTTPException(status_code=403, detail=str(err))
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    if payload.promote and result["status"] in ("DENIED_BY_GOVERNANCE", "BLOCKED_CONSTITUTIONAL"):
        raise HTTPException(status_code=403, detail=result)
    return result


@app.get("/telemetry")
def system_telemetry():
    return coprocessor.get_system_telemetry()
@app.get("/health")
def health_check():
    return {"status": "ok", "version": "6.0.0"}
    
