"""Validate the V7.3 ONNX KV contract for the V7.4 persistent-ring prototype."""
import argparse
import json
from pathlib import Path

import onnx


LAYOUT = ((1, 4, 500, 4), (3, 8, 800, 2), (5, 16, 1200, 2), (7, 32, 1600, 4))


def shape(value):
    return [dimension.dim_param or dimension.dim_value for dimension in value.type.tensor_type.shape.dim]


def validate(model):
    inputs = {value.name: value for value in model.graph.input}
    outputs = {value.name: value for value in model.graph.output}
    layers = []
    concat_consumers = []
    for stage, scale, window, count in LAYOUT:
        for layer in range(count):
            tag = f"chunk_{stage}_{layer}_"
            past_k, past_v = tag + "past_k", tag + "past_v"
            next_k, next_v = tag + "next_k", tag + "next_v"
            assert past_k in inputs and past_v in inputs, f"missing {tag} past inputs"
            assert next_k in outputs and next_v in outputs, f"missing {tag} next outputs"
            assert shape(inputs[past_k]) == [1, 4, 64, f"{tag}past"]
            assert shape(inputs[past_v]) == [1, 4, f"{tag}past", 64]
            assert shape(outputs[next_k]) == [1, 4, 64, f"{tag}total"]
            assert shape(outputs[next_v]) == [1, 4, f"{tag}total", 64]
            layers.append({"stage": stage, "layer": layer, "scale": scale, "window": window,
                           "pastK": shape(inputs[past_k]), "pastV": shape(inputs[past_v]),
                           "nextK": shape(outputs[next_k]), "nextV": shape(outputs[next_v])})
    for node in model.graph.node:
        if node.op_type == "Concat" and any("next_k" in name or "next_v" in name for name in node.output):
            concat_consumers.append({"name": node.name, "outputs": list(node.output)})
    assert len(layers) == 12, f"expected 12 KV layers, got {len(layers)}"
    assert concat_consumers, "expected the variable-history Concat nodes"
    return {"format": "v7.4-persistent-kv-contract", "layers": layers,
            "concatNodes": concat_consumers,
            "status": "ring storage requires a replacement attention consumer"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = validate(onnx.load(args.model))
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"validated {len(report['layers'])} KV layers and {len(report['concatNodes'])} history Concat nodes")
