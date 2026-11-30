from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
from src.hsaa_prototype import HSAAVault, DisposableVectorIndex

app = FastAPI(title="HSAA Neuro-Symbolic Archival API", version="4.2.0")
vault = HSAAVault()
vec_index = DisposableVectorIndex(vault)

class IngestPayload(BaseModel):
    nodes: List[Dict[str, Any]]

@app.post("/ingest")
def ingest(payload: IngestPayload):
    result = vault.ingest_nodes(payload.nodes)
    vec_index.rebuild()
    return result

@app.get("/query")
def query(q: str, top_k: int = 3):
    matches = vec_index.search(q, top_k=top_k)
    return {"query": q, "matches": [{"node_id": nid, "score": sc, "node": vault.nodes[nid]} for nid, sc in matches]}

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
        "vector_backend": vec_index.backend,
    }
    
