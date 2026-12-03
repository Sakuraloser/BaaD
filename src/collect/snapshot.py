from dataclasses import asdict, dataclass

from .storage import digest, read_json, write_json


DIMENSIONS = (
    "fact_recall", "fact_retrieval", "multi_hop_retrieval", "comparison",
    "reasoning", "arithmetic", "format_conversion",
)


@dataclass
class Snapshot:
    question_id: str
    split: str
    messages: list
    dimension: str
    subtask: str
    tool_name: str
    tool_arguments: dict
    remaining_calls: int | None
    versions: dict
    original_decision: str = "I"

    def __post_init__(self):
        if self.split not in {"train", "validation", "test"}:
            raise ValueError("Invalid data split")
        if self.dimension not in DIMENSIONS or (self.remaining_calls is not None and self.remaining_calls < 0):
            raise ValueError("Invalid dimension or insufficient continuation budget")
        if self.original_decision not in {"I", "E"}:
            raise ValueError("Invalid original decision")
        if not self.question_id or not self.messages or not self.subtask:
            raise ValueError("Snapshot requires an identity, messages and a subtask")
        if any(set(message) != {"role", "content"} for message in self.messages):
            raise ValueError("Messages must contain only role and content")
        if any(not isinstance(message["content"], str) for message in self.messages):
            raise ValueError("Message content must be text")

    @property
    def checkpoint_id(self):
        return digest(self.state_dict())

    def state_dict(self):
        state = asdict(self)
        if getattr(self, "_legacy_schema", False):
            state.pop("original_decision")
        return state

    def save(self, path):
        write_json(path, {"checkpoint_id": self.checkpoint_id, "state": self.state_dict()})

    @classmethod
    def load(cls, path):
        record = read_json(path)
        if digest(record["state"]) != record["checkpoint_id"]:
            raise ValueError("Snapshot checksum mismatch")
        snapshot = cls(**record["state"])
        snapshot._legacy_schema = "original_decision" not in record["state"]
        return snapshot


def decision_messages(snapshot):
    return snapshot.messages + [{
        "role": "user",
        "content": f"Capability: {snapshot.dimension}\nPending subtask: {snapshot.subtask}\n"
                   "Decide whether to perform this subtask internally or with the configured tool.",
    }]
