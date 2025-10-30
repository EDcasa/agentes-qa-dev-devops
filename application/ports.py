class VectorStorePort:
    def add(self, embedding, metadata):
        raise NotImplementedError
    def search(self, query_emb, k=5):
        raise NotImplementedError
    def persist(self):
        raise NotImplementedError

class EmbeddingPort:
    def make_embedding(self, text):
        raise NotImplementedError

class ChatPort:
    def chat_completion(self, system_prompt, user_prompt, max_tokens=512, temperature=0.0):
        raise NotImplementedError
