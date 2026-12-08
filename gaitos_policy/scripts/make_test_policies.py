#!/usr/bin/env python3
# Copyright 2026 Juan S. Cely G.
# Licensed under the Apache License, Version 2.0 (see LICENSE)
"""Write the ONNX models of the tests of gaitos_policy (needs numpy and onnx; onnxruntime to
write the expected output):

    make_test_policies.py <output folder>

 - go2_zero.onnx: 48 observations -> 12 actions, always zero (the Go2 holds its default pose).
   Input [1, 48].
 - go2_mlp.onnx: 48 -> 32 (tanh) -> 12 with fixed random weights (seed 0), dynamic batch
   ([batch, 48]); go2_mlp_expected.txt has an input and its output by onnxruntime, to check the
   C++ inference.

48 = base_lin_vel 3 + base_ang_vel 3 + projected_gravity 3 + velocity_command 3 + joint_pos 12
+ joint_vel 12 + last_action 12, the observation of the Isaac Lab Go2 velocity task.
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

OBS, ACT, HIDDEN = 48, 12, 32


def save(graph, path):
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)],
                              producer_name='gaitos_policy make_test_policies.py')
    model.ir_version = 9   # readable by onnxruntime >= 1.16
    onnx.checker.check_model(model)
    onnx.save(model, path)


def zero_policy(path):
    w = numpy_helper.from_array(np.zeros((OBS, ACT), np.float32), 'w')
    b = numpy_helper.from_array(np.zeros(ACT, np.float32), 'b')
    graph = helper.make_graph(
        [helper.make_node('Gemm', ['obs', 'w', 'b'], ['actions'])], 'go2_zero',
        [helper.make_tensor_value_info('obs', TensorProto.FLOAT, [1, OBS])],
        [helper.make_tensor_value_info('actions', TensorProto.FLOAT, [1, ACT])], [w, b])
    save(graph, path)


def mlp_policy(path):
    rng = np.random.default_rng(0)
    w1 = (rng.standard_normal((OBS, HIDDEN)) * 0.3).astype(np.float32)
    b1 = (rng.standard_normal(HIDDEN) * 0.1).astype(np.float32)
    w2 = (rng.standard_normal((HIDDEN, ACT)) * 0.3).astype(np.float32)
    b2 = (rng.standard_normal(ACT) * 0.1).astype(np.float32)
    inits = [numpy_helper.from_array(a, n) for a, n in ((w1, 'w1'), (b1, 'b1'), (w2, 'w2'), (b2, 'b2'))]
    graph = helper.make_graph(
        [helper.make_node('Gemm', ['obs', 'w1', 'b1'], ['h']),
         helper.make_node('Tanh', ['h'], ['a']),
         helper.make_node('Gemm', ['a', 'w2', 'b2'], ['actions'])], 'go2_mlp',
        [helper.make_tensor_value_info('obs', TensorProto.FLOAT, ['batch', OBS])],
        [helper.make_tensor_value_info('actions', TensorProto.FLOAT, ['batch', ACT])], inits)
    save(graph, path)
    x = (np.arange(OBS, dtype=np.float32) * 0.02 - 0.5).reshape(1, OBS)
    try:
        import onnxruntime
        y = onnxruntime.InferenceSession(path).run(None, {'obs': x})[0]
    except ImportError:
        y = np.tanh(x @ w1 + b1) @ w2 + b2
    with open(os.path.splitext(path)[0] + '_expected.txt', 'w') as f:
        f.write('# input (48) then output (12) of go2_mlp.onnx\n')
        f.write(' '.join('%.9g' % v for v in x.ravel()) + '\n')
        f.write(' '.join('%.9g' % v for v in y.ravel()) + '\n')


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    os.makedirs(sys.argv[1], exist_ok=True)
    zero_policy(os.path.join(sys.argv[1], 'go2_zero.onnx'))
    mlp_policy(os.path.join(sys.argv[1], 'go2_mlp.onnx'))
    print('test policies written to', sys.argv[1])


if __name__ == '__main__':
    main()
