# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import torch
import torch.cuda.amp as amp
from xfuser.core.distributed import (get_sequence_parallel_rank,
                                     get_sequence_parallel_world_size,
                                     get_sp_group)
from xfuser.core.long_ctx_attention import xFuserLongContextAttention

from ..modules.model import sinusoidal_embedding_1d


def pad_freqs(original_tensor, target_len):
    seq_len, s1, s2 = original_tensor.shape
    pad_size = target_len - seq_len
    padding_tensor = torch.ones(
        pad_size,
        s1,
        s2,
        dtype=original_tensor.dtype,
        device=original_tensor.device)
    padded_tensor = torch.cat([original_tensor, padding_tensor], dim=0)
    return padded_tensor


@amp.autocast(enabled=False)
def rope_apply(x, grid_sizes, freqs):
    """
    x:          [B, L, N, C].
    grid_sizes: [B, 3].
    freqs:      [L, 1, C // 2] (pre-computed).
    """
    s, n, c = x.size(1), x.size(2), x.size(3) // 2

    # loop over samples
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :s].to(torch.float32).reshape(
            s, n, -1, 2))

        # apply rotary embedding
        sp_size = get_sequence_parallel_world_size()
        sp_rank = get_sequence_parallel_rank()
        freqs_i = pad_freqs(freqs, s * sp_size)
        s_per_rank = s
        freqs_i_rank = freqs_i[(sp_rank * s_per_rank):((sp_rank + 1) *
                                                       s_per_rank), :, :]
        x_i = torch.view_as_real(x_i * freqs_i_rank).flatten(2)
        x_i = torch.cat([x_i, x[i, s:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).float()


def usp_dit_forward(
    self,
    x,
    t,
    context,
    seq_len,
    y=None,
    tpe=None,
    hpe=None,
    wpe=None,
):
    """
    x:              Video tensor with shape [C, T, H, W].
    t:              [B].
    context:        Text embedding with shape [L, C].
    tpe, hpe, wpe:  RoPE position indices.
    """
    # embeddings
    x = self.patch_embedding(x.unsqueeze(0))
    grid_sizes = torch.tensor([x.shape[2:]], dtype=torch.long)
    x = x.flatten(2).transpose(1, 2)
    seq_lens = torch.tensor([x.size(1)], dtype=torch.long)
    assert seq_lens.max() <= seq_len
    x = torch.cat([x, x.new_zeros(1, seq_len - x.size(1), x.size(2))], dim=1)

    f, h, w = grid_sizes[0]
    device = self.patch_embedding.weight.device

    # Construct RoPE frequencies from position indices
    tpe, hpe, wpe = tpe.cpu(), hpe.cpu(), wpe.cpu()
    hpe = hpe.unsqueeze(1) + torch.arange(h)
    wpe = wpe.unsqueeze(1) + torch.arange(w)
    freqs_f = self.freqs[0][tpe].view(f, 1, 1, -1).expand(f, h, w, -1)
    freqs_h = self.freqs[1][hpe].view(f, h, 1, -1).expand(f, h, w, -1)
    freqs_w = self.freqs[2][wpe].view(f, 1, w, -1).expand(f, h, w, -1)
    freqs = torch.cat([freqs_f, freqs_h, freqs_w], dim=-1).reshape(f * h * w, 1, -1).to(device)

    # time embeddings
    with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t).float())
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))
        assert e.dtype == torch.float32 and e0.dtype == torch.float32

    # context
    context_lens = None
    context = self.text_embedding(
        torch.cat([context, context.new_zeros(self.text_len - context.size(0), context.size(1))]).unsqueeze(0)
    )

    # arguments
    kwargs = dict(
        e=e0,
        seq_lens=seq_lens,
        grid_sizes=grid_sizes,
        freqs=freqs,
        context=context,
        context_lens=context_lens)

    # Context Parallel
    x = torch.chunk(
        x, get_sequence_parallel_world_size(),
        dim=1)[get_sequence_parallel_rank()]

    for block in self.blocks:
        x = block(x, **kwargs)

    # head
    x = self.head(x, e)

    # Context Parallel
    x = get_sp_group().all_gather(x, dim=1)

    # unpatchify
    x = self.unpatchify(x, grid_sizes)
    return x[0].float()


def usp_attn_forward(self,
                     x,
                     seq_lens,
                     grid_sizes,
                     freqs,
                     dtype=torch.bfloat16):
    b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
    half_dtypes = (torch.float16, torch.bfloat16)

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    # query, key, value function
    def qkv_fn(x):
        q = self.norm_q(self.q(x)).view(b, s, n, d)
        k = self.norm_k(self.k(x)).view(b, s, n, d)
        v = self.v(x).view(b, s, n, d)
        return q, k, v

    q, k, v = qkv_fn(x)
    q = rope_apply(q, grid_sizes, freqs)
    k = rope_apply(k, grid_sizes, freqs)

    x = xFuserLongContextAttention()(
        None,
        query=half(q),
        key=half(k),
        value=half(v),
        window_size=self.window_size)

    # output
    x = x.flatten(2)
    x = self.o(x)
    return x
