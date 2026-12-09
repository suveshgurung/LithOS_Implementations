#ifndef CONSTANTS_H
#define CONSTANTS_H

#include <string>
#include <utility>
#include <map>

#define ATOM_DURATION 300		// Atom duration in microseconds.
#define TOTAL_SMS 48			// SMs of the RTX 4000 Ada.
#define MAX_INFLIGHT 1			// Atoms a task keeps submitted to the GPU at once (--inflight overrides).

typedef std::pair<std::string, std::string> kernel_pair;
typedef std::pair<int, int> sm_pair;

const std::map<kernel_pair, sm_pair> best_sm_split = {
	{{"decode_gemm_fp16_tc", "conv3x3_fp16_tc"}, {22, 26}},
    {{"gelu", "conv3x3_fp16_tc"}, {8, 40}},
    {{"residual_add_relu", "mriq"}, {6, 42}},
    {{"silu", "nbody"}, {8, 40}},
    {{"silu", "sha256"}, {8, 40}},
    {{"gelu", "nbody"}, {8, 40}},
    {{"gelu", "sha256"}, {8, 40}},
    {{"residual_add_relu", "sha256"}, {6, 42}},
    {{"silu", "mriq"}, {8, 40}},
    {{"residual_add_relu", "nbody"}, {6, 42}},
    {{"layernorm", "nbody"}, {8, 40}},
    {{"gelu", "mriq"}, {8, 40}},
    {{"layernorm", "mriq"}, {8, 40}},
    {{"silu", "conv3x3_fp16_tc"}, {8, 40}},
    {{"embedding_gather", "nbody"}, {12, 36}},
    {{"residual_add_relu", "conv3x3_fp16_tc"}, {6, 42}},
    {{"layernorm", "sha256"}, {4, 44}},
    {{"decode_gemm_fp16_tc", "sha256"}, {22, 26}},
    {{"decode_gemm_fp16_tc", "nbody"}, {22, 26}},
    {{"embedding_gather", "conv3x3_fp16_tc"}, {12, 36}},
    {{"decode_gemm_fp16_tc", "mriq"}, {22, 26}},
    {{"roll", "nbody"}, {26, 22}},
    {{"roll", "sha256"}, {26, 22}},
    {{"embedding_gather", "sha256"}, {4, 44}},
    {{"roll", "conv3x3_fp16_tc"}, {26, 22}},
    {{"layernorm", "conv3x3_fp16_tc"}, {8, 40}},
    {{"roll", "mriq"}, {26, 22}},
    {{"decode_gemm_fp16_tc", "gemm_fp16_tc"}, {22, 26}},
    {{"embedding_gather", "mriq"}, {4, 44}},
    {{"roll", "gemm_fp16_tc"}, {26, 22}},
    {{"embedding_gather", "gemm_fp16_tc"}, {4, 44}},
    {{"gelu", "gemm_fp16_tc"}, {8, 40}},
    {{"silu", "gemm_fp16_tc"}, {8, 40}},
    {{"residual_add_relu", "gemm_fp16_tc"}, {6, 42}},
    {{"layernorm", "gemm_fp16_tc"}, {8, 40}},
    {{"decode_gemm_fp16_tc", "roll"}, {22, 26}},
    {{"decode_gemm_fp16_tc", "gelu"}, {22, 8}},
    {{"decode_gemm_fp16_tc", "silu"}, {22, 8}},
    {{"gelu", "roll"}, {8, 26}},
    {{"decode_gemm_fp16_tc", "residual_add_relu"}, {22, 6}},
    {{"roll", "silu"}, {26, 8}},
    {{"residual_add_relu", "roll"}, {6, 26}},
    {{"decode_gemm_fp16_tc", "layernorm"}, {22, 8}},
    {{"gelu", "layernorm"}, {8, 8}},
    {{"layernorm", "roll"}, {8, 26}},
    {{"layernorm", "silu"}, {8, 8}},
    {{"layernorm", "residual_add_relu"}, {8, 6}},
    {{"residual_add_relu", "silu"}, {6, 8}},
    {{"gelu", "silu"}, {8, 8}},
    {{"gelu", "residual_add_relu"}, {8, 6}},
    {{"embedding_gather", "roll"}, {12, 26}},
    {{"embedding_gather", "layernorm"}, {12, 8}},
    {{"decode_gemm_fp16_tc", "embedding_gather"}, {22, 12}},
    {{"embedding_gather", "gelu"}, {12, 8}},
    {{"embedding_gather", "silu"}, {12, 8}},
    {{"embedding_gather", "residual_add_relu"}, {12, 6}},
    {{"conv3x3_fp16_tc", "nbody"}, {26, 22}},
    {{"conv3x3_fp16_tc", "sha256"}, {26, 22}},
    {{"conv3x3_fp16_tc", "mriq"}, {26, 22}},
    {{"mriq", "sha256"}, {36, 12}},
    {{"gemm_fp16_tc", "mriq"}, {12, 36}},
    {{"nbody", "sha256"}, {36, 12}},
    {{"mriq", "nbody"}, {36, 12}},
    {{"conv3x3_fp16_tc", "gemm_fp16_tc"}, {8, 40}},
    {{"gemm_fp16_tc", "sha256"}, {36, 12}},
    {{"gemm_fp16_tc", "nbody"}, {36, 12}},
};

#endif		// CONSTANTS_H
