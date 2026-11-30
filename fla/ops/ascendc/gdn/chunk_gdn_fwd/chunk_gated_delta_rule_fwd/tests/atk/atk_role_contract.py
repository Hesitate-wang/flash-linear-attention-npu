#!/usr/bin/env python3
"""ATK ``cv_fused_double_benchmark`` 的三路角色合同。

dut       = 融合算子（NPU 命名节点 ``phase6``/``npu_dut``）
golden    = FP64 基准实现（``is_benchmark_task=True``）
benchmark = FP32 同精度 CPU 实现（``is_benchmark_task=False``）

golden 与 benchmark 都由 ATK 在 CPU node 上调用，靠 is_benchmark_task 区分。
"""

from __future__ import annotations


RUNTIME_ROLE_ORDER = ("dut", "benchmark", "golden")
DUT_NODE_NAME = "phase6"
DUT_NODE_NAMES = (DUT_NODE_NAME, "npu_dut")
METRIC_TENSOR_PAIRS = {
    "Actual": ("dut", "golden"),
    "Benchmark": ("benchmark", "golden"),
}


def role_for_atk_task(
    device: str,
    node_name: str,
    is_benchmark_task: bool,
) -> str:
    """ATK 双标杆：CPU 上同时承载 FP64 benchmark 与同精度 golden，NPU 只跑 dut。

    ATK 会对同一个 CPU node 调用两次：
    ``is_benchmark_task=True``  -> golden，FP64 基准；
    ``is_benchmark_task=False`` -> benchmark，FP32 同精度实现。
    """

    device = str(device).strip().lower()
    node_name = str(node_name).strip()
    if device == "cpu":
        # 与 chunk_kda_fwd_finalize 一致：is_benchmark_task=True 是 FP64 golden，
        # False 是 FP32 benchmark（low_precision）。
        return "golden" if is_benchmark_task else "benchmark"
    if device != "npu" or is_benchmark_task:
        raise RuntimeError(
            "无法识别 ATK 双标杆任务："
            f"device={device!r} name={node_name!r} "
            f"is_benchmark_task={is_benchmark_task}"
        )
    if node_name in DUT_NODE_NAMES:
        return "dut"
    raise RuntimeError(
        "NPU node.name 必须为 "
        f"{DUT_NODE_NAMES!r} 中任一名称，实际为 {node_name!r}"
    )
