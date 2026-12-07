/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * CANN Open Software License Agreement Version 2.0.
 */

// Sparse role dispatch; included after the legacy Kernel class declaration.
#ifndef GDN_CHUNK32_SPARSE_PIPELINE_H
#define GDN_CHUNK32_SPARSE_PIPELINE_H

#include "sparse_vf.h"
#include "sparse_cube.h"
#include "sparse_producer.h"
#include "sparse_consumer.h"

namespace GdnFwd32 {
using namespace AscendC;

// Implementation fragment: include through ../chunk_gated_delta_rule_fwd_chunk32/chunk_gated_delta_rule_fwd_32.h.

template <bool kFastInfer>
__aicore__ inline void Kernel<kFastInfer>::ProcessPipeline()
{
    if (!hasWork_) {
        return;
    }
    if (isProducer_) {
        if ASCEND_IS_AIV {
            RunPipelineProducerAiv();
        }
        if ASCEND_IS_AIC {
            RunPipelineProducerAic();
        }
    } else {
        if ASCEND_IS_AIV {
            RunPipelineConsumerAiv();
        }
        if ASCEND_IS_AIC {
            RunPipelineConsumerAic();
        }
    }
}

}  // namespace GdnFwd32

#endif  // GDN_CHUNK32_SPARSE_PIPELINE_H
