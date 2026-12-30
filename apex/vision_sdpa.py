"""Opt-in SDPA variants for Cosmos3 Edge. The text variant is benchmark-only."""

from functools import partial
from itertools import groupby

import torch
from torch.nn.functional import scaled_dot_product_attention


def _frame_groups(cu_seqlens):
    """Batch adjacent frames of equal length without reordering packed tokens."""
    lengths = cu_seqlens.diff().tolist()
    return [(length, sum(1 for _ in frames)) for length, frames in groupby(lengths)]


def _batched_attention(layer, sizes, hidden_states, cu_seqlens, max_seqlen=None, **kwargs):
    if layer.training or kwargs.get("attention_mask") is not None:
        raise ValueError("Vision batching requires unmasked evaluation")
    # All vision layers share the cumulative lengths for a single forward pass.
    if sizes["last"] is not cu_seqlens:
        groups = _frame_groups(cu_seqlens)
        sizes.update(
            last=cu_seqlens, groups=groups, tokens=sum(length * batch for length, batch in groups)
        )
    if hidden_states.ndim != 2 or hidden_states.shape[0] != sizes["tokens"]:
        raise ValueError("Invalid packed image lengths")
    projections = [op(hidden_states) for op in (layer.q_proj, layer.k_proj, layer.v_proj)]
    start = 0
    results = []
    for length, batch in sizes["groups"]:
        stop = start + length * batch
        q, k, v = (
            x[start:stop].view(batch, length, layer.num_heads, layer.head_dim).transpose(1, 2)
            for x in projections
        )
        out = scaled_dot_product_attention(q, k, v, is_causal=False, scale=layer.scale)
        results.append(out.transpose(1, 2).reshape(length * batch, -1))
        start = stop
    return layer.out_proj(torch.cat(results))


def batch_vision(model):
    """Batch this model's vision layers and return a function to restore them."""
    from transformers.models.cosmos3_edge.modeling_cosmos3_edge import Cosmos3EdgeVisionAttention

    layers = [m for m in model.vlm.model.visual.modules() if type(m) is Cosmos3EdgeVisionAttention]
    if not layers or any(m.config._attn_implementation != "sdpa" for m in layers):
        raise RuntimeError("Cosmos3 Edge vision SDPA required")
    sizes = {"last": None}
    original = [layer.forward for layer in layers]
    for layer in layers:
        layer.forward = partial(_batched_attention, layer, sizes)

    def restore():
        for layer, forward in zip(layers, original, strict=True):
            layer.forward = forward

    return restore


def _expanded_prefill(
    layer, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs
):
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

    prefill = query.shape[2] > 1 and query.shape[2] == key.shape[2]
    if (
        not prefill
        or attention_mask is not None
        or kwargs.get("position_bias") is not None
        or layer.training
    ):
        return sdpa_attention_forward(
            layer, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
        )
    groups = layer.num_key_value_groups
    causal = kwargs.get("is_causal")
    result = scaled_dot_product_attention(
        query,
        repeat_kv(key, groups),
        repeat_kv(value, groups),
        is_causal=layer.is_causal if causal is None else causal,
        scale=scaling,
        dropout_p=dropout,
    )
    return result.transpose(1, 2).contiguous(), None


def expand_prefill(model):
    """Only expand GQA in the VLM text prefill. The KV cache retains its native layout."""
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask

    name = "apex_expanded_prefill"
    AttentionInterface.register(name, _expanded_prefill)
    AttentionMaskInterface.register(name, sdpa_mask)
    model.vlm.model.language_model.config._attn_implementation = name
