from infrastructure.faiss_vector_store import FaissVectorStore
from infrastructure.openai_embedding import OpenAIEmbedding
from infrastructure.openai_chat import OpenAIChat
from domain.agent import Agent
from config.config import OPENAI_API_KEY, EMBED_MODEL, CHAT_MODEL, DATA_DIR, AGENTS, EMBED_DIM
import time
import uuid

embedding_adapter = OpenAIEmbedding(api_key=OPENAI_API_KEY, model=EMBED_MODEL)
chat_adapter = OpenAIChat(api_key=OPENAI_API_KEY, model=CHAT_MODEL)

class AgentService:
    @staticmethod
    def build_context_snippet(results):
        return "\n".join(
            f"--- Source: {r['metadata'].get('source', 'unknown')}\n{r['metadata'].get('text', '')}"
            for r in results
        )
    def __init__(self, agent_name: str, dim: int, data_dir):
        self.agent = Agent(agent_name)
        self.vector_store = FaissVectorStore(agent_name, dim, data_dir)

    def ingest(self, text: str, source: str = "api", metadata = None):
        emb = embedding_adapter.make_embedding(text)
        meta = {
            "id": str(uuid.uuid4()),
            "text": text,
            "source": source or "api",
            "metadata": metadata or {},
            "ts": time.time(),
        }
        self.vector_store.add(emb, meta)
        return {"status": "ok", "ingested_id": meta["id"]}

    def query(self, question: str, top_k: int = 4):
        q_emb = embedding_adapter.make_embedding(question)
        results = self.vector_store.search(q_emb, k=top_k)
        context = self.build_context_snippet(results)
        system_prompt = f"You are the {self.agent.name} agent. Use the context to answer accurately."
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}"
        answer = chat_adapter.chat_completion(system_prompt, user_prompt)
        return {"answer": answer, "retrieved": results}

    def upload_file(self, file_content: str, source: str = "upload", filename: str = None):
        CHUNK_SIZE = 1000
        chunks = [file_content[i:i+CHUNK_SIZE] for i in range(0, len(file_content), CHUNK_SIZE)]
        ids = []
        for chunk in chunks:
            emb = embedding_adapter.make_embedding(chunk)
            meta = {
                "id": str(uuid.uuid4()),
                "text": chunk,
                "source": source,
                "filename": filename,
                "ts": time.time(),
            }
            self.vector_store.add(emb, meta)
            ids.append(meta["id"])
        return {"status": "ok", "ingested_chunks": len(chunks), "ids": ids}

    def run_task(self, task_name: str, parameters):
        if task_name == "explain_code":
            code = (parameters or {}).get("code", "")
            if not code:
                return {"error": "Missing code parameter"}
            explanation = chat_adapter.chat_completion(f"You are a {self.agent.name} expert.", f"Explain this code:\n{code}")
            return {"task": "explain_code", "result": explanation}
        if task_name == "generate_test_cases":
            desc = (parameters or {}).get("description", "")
            result = chat_adapter.chat_completion("You are a QA engineer.", f"Generate test cases for: {desc}")
            return {"task": "generate_test_cases", "result": result}
        if task_name == "report_bug_template":
            bug = (parameters or {}).get("bug", "")
            result = chat_adapter.chat_completion("You are a QA engineer.", f"Generate a bug report for:\n{bug}")
            return {"task": "report_bug_template", "result": result}
        if task_name == "check_infrastructure":
            return {"task": "check_infrastructure", "status": "simulated", "details": "Infra OK (simulated)"}
        if task_name == "generate_deploy_steps":
            app_name = (parameters or {}).get("app", "my-app")
            result = chat_adapter.chat_completion("You are a DevOps engineer.", f"Generate safe deploy steps for {app_name}")
            return {"task": "generate_deploy_steps", "result": result}
        return {"status": "unknown_task"}

