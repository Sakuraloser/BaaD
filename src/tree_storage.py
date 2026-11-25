"""Tree topology on disk, with separately stored execution details."""
from .snapshot import Snapshot
from .storage import digest, read_json, write_json


def expand(root, topology):
    if topology.get("format") != "edges-v1":
        return topology
    details = read_json(root / "tree_details" / (topology["details_id"] + ".json"))
    if digest(details) != topology["details_id"]:
        raise ValueError("Tree detail checksum mismatch")
    nodes = details["nodes"]
    for node in nodes.values():
        if "checkpoint_id" in node:
            snap = Snapshot.load(root / "snapshots" / (node["checkpoint_id"] + ".json"))
            node["messages"] = snap.messages
    for parent, action, child in topology["edges"]:
        nodes[parent].setdefault("children", {})[action] = nodes[child]
    return dict(details["metadata"], root=nodes[topology["root"]])


def save_tree(root, record):
    nodes, edges = {}, []
    def visit(node, key):
        payload = {k: v for k, v in node.items() if k != "children"}
        if "checkpoint_id" in payload:
            del payload["messages"]
        nodes[key] = payload
        for action, child in node.get("children", {}).items():
            child_key = key + action
            edges.append([key, action, child_key])
            visit(child, child_key)
    visit(record["root"], "R")
    details = dict(nodes=nodes, metadata={k:v for k,v in record.items() if k != "root"})
    key = digest(details)
    write_json(root / "tree_details" / (key + ".json"), details)
    topology = dict(format="edges-v1", question_id=record["question_id"], root="R",
                    details_id=key, edges=edges)
    if expand(root, topology) != record:
        raise ValueError("Tree round-trip mismatch")
    write_json(root / "trees" / (record["question_id"] + ".json"), topology)
