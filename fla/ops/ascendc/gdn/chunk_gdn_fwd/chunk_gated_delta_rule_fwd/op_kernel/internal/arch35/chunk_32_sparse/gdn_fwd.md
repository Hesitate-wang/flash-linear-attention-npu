# Chunk32 sparse modules

This directory contains only the `pipeline=1` adjacent-group Producer/Consumer route. The original grid-stride chunk32 path remains in `../chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32.h`; its control flow and method bodies are not split or rewritten.

| File | Review surface |
| --- | --- |
| `sparse_memory.h` | Pipeline generation IDs, Producer UB/L1 storage, Consumer UB/L1/L0 regions, lifetime assertions |
| `sparse_sync.h` | Mode-0 generation credits, mode-2 pair completion, both-AIV mode-4 helpers |
| `sparse_vf.h` | Sparse-owned vector primitives; chunk64-style precomputed VNew decay and panel reuse |
| `sparse_cube.h` | Sparse-owned LoadData2D, Mmad and Fixpipe primitives, without caller synchronization |
| `sparse_producer.h` | Parity-owned K/Q normalization, gate ratios, 32x32 inverse, T/APrime publication, Producer AIC/AIV schedules |
| `sparse_consumer.h` | Half-row operand preparation, VNew/state updates, H/O writeback, Consumer Prepare/QS/AfterWu schedules |
| `sparse_pipeline.h` | Producer/Consumer role dispatch |

`../chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32_layout.h` owns the UB/L1 offsets shared with the legacy route. `_32_common.h` supplies only common buffer/type definitions. Sparse vector and Cube implementations live in `sparse_vf.h` and `sparse_cube.h`; edits to `_32_vf.h` and `_32_matmul.h` do not alter the sparse implementation. Shared `Kernel` data, GM setup and state/export helpers remain in the original header so this refactor does not alter the legacy execution path.

Include `../chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32.h` as the umbrella. It declares all sparse members in `Kernel`, then includes `sparse_pipeline.h` after the class definition; the role headers provide out-of-class template definitions without changing object layout or public interfaces.
