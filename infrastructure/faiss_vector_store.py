import faiss
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, Any, List
from application.ports import VectorStorePort

class FaissVectorStore(VectorStorePort):
	def __init__(self, agent_name: str, dim: int, data_dir: Path):
		self.name = agent_name
		self.dim = dim
		self.dir = data_dir / agent_name
		self.dir.mkdir(parents=True, exist_ok=True)
		self.index_file = self.dir / "faiss.index"
		self.meta_file = self.dir / "meta.pkl"
		if self.index_file.exists() and self.meta_file.exists():
			self.index = faiss.read_index(str(self.index_file))
			with open(self.meta_file, "rb") as f:
				self.metadatas = pickle.load(f)
		else:
			self.index = faiss.IndexFlatL2(self.dim)
			self.metadatas = []
	def persist(self):
		faiss.write_index(self.index, str(self.index_file))
		with open(self.meta_file, "wb") as f:
			pickle.dump(self.metadatas, f)
	def add(self, embedding: np.ndarray, metadata: Dict[str, Any]):
		if embedding.ndim == 1:
			embedding = embedding.reshape(1, -1)
		self.index.add(embedding.astype(np.float32))
		self.metadatas.append(metadata)
		self.persist()
	def search(self, query_emb: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
		if self.index.ntotal == 0:
			return []
		if query_emb.ndim == 1:
			query_emb = query_emb.reshape(1, -1)
		D, I = self.index.search(query_emb.astype(np.float32), k)
		results = []
		for dist_list, idx_list in zip(D.tolist(), I.tolist()):
			for dist, idx in zip(dist_list, idx_list):
				if idx == -1:
					continue
				meta = self.metadatas[idx]
				results.append({"score": float(dist), "metadata": meta})
		return results
