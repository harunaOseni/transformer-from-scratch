import math
import torch

def scaled_dot_product_attention(q, k, v, mask=None):
    # Number of values in each query/key vector
    d_k = q.size(-1)

    # Score every query against every key, scaled down by sqrt(d_k)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)

    # Set blocked positions to -inf so they get 0% after softmax
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    # Turn each row of scores into percentages that sum to 1
    weights = torch.softmax(scores, dim=-1)

    # Blend the values using those percentages
    output = weights @ v

    return output, weights
