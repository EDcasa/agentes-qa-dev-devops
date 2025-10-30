from typing import Optional, Dict, Any
from pydantic import BaseModel

class IngestRequest(BaseModel):
    text: Optional[str] = None
    source: Optional[str] = "api"
    metadata: Optional[Dict[str, Any]] = None

class QueryRequest(BaseModel):
    question: str
    top_k: int = 4
    max_tokens: int = 512
    temperature: float = 0.0

class TaskRequest(BaseModel):
    task_name: str
    parameters: Optional[Dict[str, Any]] = None
