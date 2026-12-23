"""Build the causal chunk graph from the shipped decoder.onnx (pip install onnx).

The browser restores the original initializers from decoder.js, so only the
graph structure is distributed twice. Use --onnx for a standalone test model.
"""
import argparse
import base64
import gzip
from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper


def make_stream(model):
    graph = model.graph
    original = {node.name: node for node in graph.node}
    producers = {name: node for node in graph.node for name in node.output}
    layers = [(stage, layer, 2 ** (index + 2), window)
              for index, (stage, count, window) in enumerate(((1, 4, 500), (3, 2, 800), (5, 2, 1200), (7, 4, 1600)))
              for layer in range(count)]
    convolutions = [n for n in graph.node if n.op_type in ('Conv', 'ConvTranspose')]
    assert len(convolutions) == 17
    assert all(n.op_type == 'Conv' and any(a.name == 'kernel_shape' and list(a.ints) == [1] for a in n.attribute)
               and any(a.name == 'pads' and list(a.ints) == [0, 0] for a in n.attribute) for n in convolutions)
    graph.input.append(helper.make_tensor_value_info('frame_offset', TensorProto.INT32, []))
    replacements = {}

    def output(name):
        return original[name].output[0]

    def constant(name, value):
        data = helper.make_tensor(name, TensorProto.INT32, [], [value])
        return helper.make_node('Constant', [], [name], name=name, value=data)

    def op(kind, result, *inputs, **attrs):
        return helper.make_node(kind, inputs, [result], name=result, **attrs)

    for stage, layer, scale, window in layers:
        prefix = f'/decoder.{stage}/transformer/layers.{layer}/self_attn/'
        tag = f'chunk_{stage}_{layer}_'
        past_k, past_v = tag+'past_k', tag+'past_v'
        next_k, next_v = tag+'next_k', tag+'next_v'
        for name, shape in ((past_k, [1, 4, 64, tag+'past']), (past_v, [1, 4, tag+'past', 64])):
            graph.input.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
        for name, shape in ((next_k, [1, 4, 64, tag+'total']), (next_v, [1, 4, tag+'total', 64])):
            graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))

        # RoPE must use absolute positions at this stage's upsampling rate.
        rope = original[prefix+'rope/Add']
        rope.input[0] = tag+'offset_float'
        replacements[rope.name] = [constant(tag+'scale', scale),
                                   op('Mul', tag+'offset', 'frame_offset', tag+'scale'),
                                   op('Cast', tag+'offset_float', tag+'offset', to=TensorProto.FLOAT), rope]

        # Cache the already rotated and scaled keys, and the projected values.
        # Retain the entire history; keep the original layer-specific mask.
        score = original[prefix+'MatMul']
        key = score.input[1]
        score.input[1] = next_k
        replacements[score.name] = [op('Concat', next_k, past_k, key, axis=3), score]
        context = original[prefix+'MatMul_1']
        value = context.input[1]
        context.input[1] = next_v
        replacements[context.name] = [op('Concat', next_v, past_v, value, axis=2), context]

        mask = original[prefix+'Where']
        mask_input = producers[mask.input[0]]
        assert mask_input.op_type == 'Unsqueeze'
        within_window = original[prefix+'Less_1']
        assert numpy_helper.to_array(producers[within_window.input[1]].attribute[0].t).item() == window
        # Preserve the original query-padding mask downstream. The stream
        # always submits a complete batch of one with no padding on keys.
        replacements[mask.name] = [constant(tag+'zero', 0), constant(tag+'one', 1), constant(tag+'window', window),
                                   op('Cast', tag+'length', output(prefix+'Gather_1'), to=TensorProto.INT32),
                                   op('Add', tag+'end', tag+'length', tag+'offset'),
                                   op('Range', tag+'query', tag+'offset', tag+'end', tag+'one'),
                                   op('Range', tag+'key', tag+'zero', tag+'end', tag+'one'),
                                   op('Unsqueeze', tag+'query_column', tag+'query', mask_input.input[1]),
                                   op('Sub', tag+'distance', tag+'query_column', tag+'key'),
                                   op('GreaterOrEqual', tag+'causal', tag+'distance', tag+'zero'),
                                   op('Less', tag+'in_window', tag+'distance', tag+'window'),
                                   op('And', tag+'allowed', tag+'causal', tag+'in_window'),
                                   op('Where', mask.output[0], tag+'allowed', *mask.input[1:])]

    # Keep the subgraph of live nodes in original order, including the ONNX
    # If branch's captures (the original tail contains one shape-dependent If).
    nodes = [item for node in graph.node for item in replacements.get(node.name, [node])]
    needed = {out.name for out in graph.output}
    live = []
    for node in reversed(nodes):
        if not needed.intersection(node.output):
            continue
        live.append(node)
        needed.update(node.input)
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                needed.update(value for step in attr.g.node for value in step.input)
    graph.ClearField('node')
    graph.node.extend(reversed(live))
    onnx.checker.check_model(model)
    return model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--onnx', action='store_true')
    args = parser.parse_args()
    model = make_stream(onnx.load(args.source))
    if args.onnx:
        onnx.save(model, args.output)
    else:
        model.graph.ClearField('initializer')
        graph = base64.b64encode(gzip.compress(model.SerializeToString(), mtime=0)).decode('ascii')
        args.output.write_text("// Generated by build-stream-decoder.py.\nconst streamGraph72='"+graph+"';\n", encoding='utf-8')
