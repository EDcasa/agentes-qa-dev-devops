import numpy as np
from openai import OpenAI
from application.ports import EmbeddingPort

class OpenAIEmbedding(EmbeddingPort):
	def __init__(self, api_key: str, model: str):
		self.client = OpenAI(api_key=api_key)
		self.model = model
	def make_embedding(self, text: str) -> np.ndarray:
		res = self.client.embeddings.create(model=self.model, input=text)
		emb = np.array(res.data[0].embedding, dtype=np.float32)
		return emb
