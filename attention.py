import math

import torch


def scaled_dot_product_attention(q, k, v, mask=None):
    # q: (..., seq_q, d_k)   k: (..., seq_k, d_k)   v: (..., seq_k, d_v)
    d_k = q.size(-1)

    # 1. Compare every query with every key, then scale
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)  # (..., seq_q, seq_k)

    # 2. Block positions we're not allowed to look at
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    # 3. Turn scores into percentages (each row sums to 1)
    weights = torch.softmax(scores, dim=-1)  # (..., seq_q, seq_k)

    # 4. Weighted average of the values
    output = weights @ v  # (..., seq_q, d_v)

    return output, weights
