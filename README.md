# GPT-OSS-20B Transformer Architecture — From-Scratch Implementation

A full implementation of a modern decoder-only transformer, following the GPT-OSS-20B architecture with Grouped Query Attention, Mixture of Experts, RoPE, and Sliding Window Attention.

## What's Implemented

Every core component was built from scratch in PyTorch (no `nn.MultiheadAttention` or similar shortcuts):

- **SwiGLU Feed-Forward** — Gated activation with three linear projections (W1, W2, V), replacing standard ReLU FFN.
- **Rotary Positional Embeddings (RoPE)** — Precomputed rotation matrices encoding relative position directly into Q/K vectors, enabling unbounded sequence lengths.
- **Grouped Query Attention (GQA)** — Key/value heads shared across multiple query heads for memory-efficient attention.
- **Sliding Window Attention** — Restricts each token to attend only to a fixed window (128 tokens), reducing complexity from O(n²) to O(n·w).
- **Mixture of Experts (MoE)** — Router selects top-k experts (out of 8) per token; each expert is a SwiGLU FFN. Based on the Mixtral architecture.
- **RMSNorm** — Replaces LayerNorm; normalizes by root mean square without mean centering.
- **Full Transformer Block & Model** — Residual connections, stacked blocks, token embedding, and language modeling head.

## Training & Generation

The model was trained on synthetic recurrent sequences (vocab size 7, sequence length 64) using cross-entropy loss, achieving **>80% next-token accuracy**.

Generation was implemented with two decoding strategies:

- **Greedy decoding** — Deterministic, picks the highest-probability token.
- **Nucleus (top-p) sampling with temperature** — Filters the token distribution to a cumulative probability threshold, then samples. Temperature controls randomness.

## Key Findings

- Per-token accuracy starts low (little context) and improves as the sequence grows, confirming the model learns sequential dependencies.
- Nucleus sampling produces more coherent and diverse output than pure greedy (repetitive) or random sampling (incoherent).
- Temperature >1 increases creativity but risks nonsense; temperature <1 sharpens predictions toward greedy behavior.

## Tech Stack

Python, PyTorch

## Files

- `gpt_oss_transformer.ipynb` — Full implementation, training, evaluation, and generation experiments
