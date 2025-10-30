from openai import OpenAI
from application.ports import ChatPort

class OpenAIChat(ChatPort):
	def __init__(self, api_key: str, model: str):
		self.client = OpenAI(api_key=api_key)
		self.model = model
	def chat_completion(self, system_prompt: str, user_prompt: str, max_tokens: int = 512, temperature: float = 0.0) -> str:
		response = self.client.chat.completions.create(
			model=self.model,
			messages=[
				{"role": "system", "content": system_prompt},
				{"role": "user", "content": user_prompt},
			],
			temperature=temperature,
			max_tokens=max_tokens,
		)
		return response.choices[0].message.content
