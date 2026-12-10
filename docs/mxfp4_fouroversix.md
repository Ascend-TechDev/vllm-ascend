# MXFP4 FourOverSix rollout fake quantization

Last updated: 2026-11-27.

The feature branch adds a two-candidate FP32 fake-QDQ scale algorithm.
Existing standard/tfs/cx behavior is preserved. No packed FP4 kernel is added.

## Settings

| Environment variable | Value |
| --- | --- |
| VLLM_ASCEND_QAT_FAKE_QUANT | 1 |
| VLLM_ASCEND_QAT_FAKE_QUANT_MODE | w4a8_mxfp4 |
| VLLM_ASCEND_QAT_MXFP8_QUANT_BACKEND | torch |
| VLLM_ASCEND_QAT_MXFP8_ROUNDING_MODE | rint |
| VLLM_ASCEND_QAT_MXFP8_GROUP_SIZE | 32 |
| VLLM_ASCEND_QAT_MXFP4_SCALE_ALG | fouroversix |
| VLLM_ASCEND_QAT_MXFP4_SCALE_METRIC | mse (default) or mae |
| VLLM_ASCEND_QAT_MXFP4_MBS_ENABLE | false |
| VLLM_ASCEND_QAT_MXFP8_ROTATION_ENABLE | false |
| VLLM_ASCEND_QAT_MXFP8_FALLBACK_LAYERS | empty |

The new metric environment variable is non-sensitive, centrally declared in
vllm_ascend/envs.py, and parsed once at worker initialization. Metric selection
has no numerical effect on legacy algorithms. Unknown metric values fail.
C01 requires W4A8/torch/rint/block32 without MBS, rotation or fallback ranges.

When used through verl, set mxfp4_scale_alg=fouroversix and
mxfp4_scale_metric=mse or mae in actor QAT and inherit the same rollout QAT config.
The paired verl bridge rejects mismatches before workers start.
Create a new process when switching algorithm or metric.

## Contract and cache

For each block, amax/6 and amax/4 are projected to E8M0 power-of-two scales using
the fixed Ascend nearest-exponent rule, including its special midpoint behavior.
Both real E2M1 reconstructions are scored in the original FP32 domain.
Exact score ties choose /6. Zero blocks use exponent 0 and restore to zero.

The pure numerical core and independent golden fixture mirror the paired verl
branch; tests compare file hashes and actual payload/scale/QDQ values.
The native finite exponent range is -127..127; non-finite data or unsupported
candidate arithmetic fails instead of clamping.

Dense and canonical transposed-MoE paths carry the same metric.
The existing in-place weight cache remains authoritative. Each weight load must
supply fresh master values before invalidation/refresh; repeated forwards on
the same version must not quantize the already-quantized cache again.

## Validation

With the actual installed vLLM and NPU environment:

~~~bash
python -m pytest tests/ut/quantization/test_mxfp8_fake_quant.py \
  tests/ut/quantization/test_mxfp4_fouroversix.py -q
~~~

The paired verl repository also provides a CPU-only logger-isolated runner,
cross-repository parity checks, offline experiments and a GRPO entry point.
See examples/mxfp4_fouroversix/README.md in iceyzhao1/verl's
feat/mxfp4-fouroversix branch.

Numerical guards use torch._assert_async; target torch-npu native support and
performance must be verified on hardware. A failed native assertion is fatal
to its run. CPU golden/compile-front-end tests and mocked engine dependencies
do not establish NPU worker, graph-capture or model-quality acceptance.
