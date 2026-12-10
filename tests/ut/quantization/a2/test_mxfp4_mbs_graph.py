# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
import torch_npu

from vllm_ascend.quantization.mxfp8_fake_quant import _fake_quantize_mxfp4_tensor


@pytest.mark.skipif(not torch_npu.npu.is_available(), reason="requires an Ascend NPU")
@pytest.mark.parametrize("scale_alg", ["standard", "tfs", "cx"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(3, 96), (2, 3, 96)])
def test_mxfp4_mbs_capture_and_replay(scale_alg, dtype, shape):
    # Both shapes include a partial 128-value macroblock, as can happen in
    # Dense/MoE decode batches. All tensors stay on device during capture.
    values = torch.linspace(-3.8, 4.0, torch.Size(shape).numel(), device="npu")
    static_input = values.to(dtype).reshape(shape)
    updated_input = (static_input * 0.7 + 0.125).to(dtype)

    def qdq(tensor):
        return _fake_quantize_mxfp4_tensor(tensor, "rint", scale_alg, mbs_enable=True)

    for _ in range(3):
        expected = qdq(static_input)
    torch_npu.npu.synchronize()

    graph = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(graph):
        actual = qdq(static_input)
    graph.replay()
    torch_npu.npu.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Corrections must be recalculated on replay for the current activation.
    expected_updated = qdq(updated_input)
    static_input.copy_(updated_input)
    graph.replay()
    torch_npu.npu.synchronize()
    torch.testing.assert_close(actual, expected_updated, rtol=0, atol=0)
