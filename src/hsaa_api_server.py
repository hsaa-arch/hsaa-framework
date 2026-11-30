import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex, HybridMemoryRouter, DhatuOntology

app = FastAPI(title="HSAA Neuro-Symbolic Archival API", version="5.1.0")
VAULT_DB_PATH = os.getenv("HSAA_DB_PATH", "hsaa_vault.db")
vault = HSAAVault(db_path=VAULT_DB_PATH)
vec_index = DisposableVectorIndex(vault)
hybrid_router = HybridMemoryRouter(vault, vec_index)

class IngestPayload(BaseModel):
    nodes: List[Dict[str, Any]]
    source_text: Optional[str] = None

class StreamEventPayload(BaseModel):
    event_id: str
    is_volatile_stream: bool = True
    payload: Any
    ttl_seconds: int = 300
    source_text: Optional[str] = None

@app.post("/ingest")
def ingest(payload: IngestPayload):
    result = vault.ingest_nodes(payload.nodes, source_text=payload.source_text)
    vec_index.rebuild()
    return result

@app.post("/ingest/stream")
def ingest_stream(event: StreamEventPayload):
    return hybrid_router.ingest_event(
        event.event_id, event.is_volatile_stream, event.payload, event.ttl_seconds, event.source_text
    )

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
        "tier0_indexed": len(vec_index.node_ids),
        "ephemeral_events_cached": len(hybrid_router.ephemeral_cache),
        "storage_backend": f"sqlite-wal:{vault.db_path}",
        "canonical_dhatu_roots": len(DhatuOntology.CANONICAL_ROOTS),
        "vector_backend": vec_index.backend,
    }
    
