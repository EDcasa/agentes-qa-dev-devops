from fastapi import FastAPI, HTTPException, UploadFile, File
from typing import Optional, Dict, Any
from application.agent_service import AgentService
from infrastructure.openai_embedding import OpenAIEmbedding
from infrastructure.openai_chat import OpenAIChat
from config.config import OPENAI_API_KEY, EMBED_MODEL, CHAT_MODEL, DATA_DIR, AGENTS, EMBED_DIM
from pydantic import BaseModel
import time
import uuid

# Inicialización de adaptadores y servicios
embedding_adapter = OpenAIEmbedding(api_key=OPENAI_API_KEY, model=EMBED_MODEL)
chat_adapter = OpenAIChat(api_key=OPENAI_API_KEY, model=CHAT_MODEL)
agent_services = {a: AgentService(a, EMBED_DIM, DATA_DIR) for a in AGENTS}

app = FastAPI(title="Agentes (Dev, QA, DevOps) con OpenAI Embeddings")






# ===== SCHEMAS =====
from application.schemas import IngestRequest, QueryRequest, TaskRequest








# ===== ENDPOINTS =====
@app.get("/agents")
def list_agents():
    return {"agents": AGENTS}

@app.post("/agents/{agent_name}/ingest")
async def ingest(agent_name: str, payload: IngestRequest):
    if agent_name not in agent_services:
        raise HTTPException(status_code=404, detail="Agent not found")
    if not payload.text:
        raise HTTPException(status_code=400, detail="No text provided")
    result = agent_services[agent_name].ingest(
        text=payload.text,
        source=payload.source,
        metadata=payload.metadata
    )
    return result

@app.post("/agents/{agent_name}/upload")
async def upload_file(agent_name: str, file: UploadFile = File(...), source: Optional[str] = "upload"):
    if agent_name not in agent_services:
        raise HTTPException(status_code=404, detail="Agent not found")
    contents = await file.read()
    try:
        text = contents.decode("utf-8")
    except Exception:
        raise HTTPException(status_code=400, detail="File must be text (utf-8)")
    result = agent_services[agent_name].upload_file(
        file_content=text,
        source=source,
        filename=file.filename
    )
    return result

@app.post("/agents/{agent_name}/query")
def query_agent(agent_name: str, req: QueryRequest):
    if agent_name not in agent_services:
        raise HTTPException(status_code=404, detail="Agent not found")
    result = agent_services[agent_name].query(
        question=req.question,
        top_k=req.top_k
    )
    return result



# ===== TASKS CONTROLADAS =====
ALLOWED_TASKS = {
    "dev": ["run_tests", "lint", "explain_code"],
    "qa": ["generate_test_cases", "report_bug_template"],
    "devops": ["check_infrastructure", "generate_deploy_steps"]
}

@app.post("/agents/{agent_name}/task")
def run_task(agent_name: str, task: TaskRequest):
    if agent_name not in agent_services:
        raise HTTPException(status_code=404, detail="Agent not found")
    result = agent_services[agent_name].run_task(
        task_name=task.task_name,
        parameters=task.parameters or {}
    )
    return result


@app.get("/health")
def health():
    totals = {name: agent_services[name].vector_store.index.ntotal for name in AGENTS}
    return {"status": "ok", "agent_docs": totals}
