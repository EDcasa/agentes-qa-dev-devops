from typing import Dict, Any

class Agent:
    def __init__(self, name: str):
        self.name = name
        # ...otros atributos de dominio...

class AgentDocument:
    def __init__(self, id: str, text: str, source: str, metadata: Dict[str, Any], ts: float):
        self.id = id
        self.text = text
        self.source = source
        self.metadata = metadata
        self.ts = ts
