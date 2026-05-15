"""
TransformerV15 Architecture — copied & modified from Transformer_v15.ipynb
Modification: MHA.forward() hỗ trợ return_attn=True để extract cross-attention weights.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── RoPE Helpers ────────────────────────────────────────────────────────────

def build_rope_cache(seq_len, head_dim, device, base=10000):
    assert head_dim % 2 == 0
    half = head_dim // 2
    theta = 1.0 / (base ** (torch.arange(0, half, device=device).float() / half))
    freqs = torch.outer(torch.arange(seq_len, device=device).float(), theta)
    return torch.cos(freqs), torch.sin(freqs)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_rope(q, k, cos_q, sin_q, cos_k=None, sin_k=None):
    if cos_k is None:
        cos_k, sin_k = cos_q, sin_q

    def rot(t, c, s):
        c_ = torch.cat([c, c], dim=-1)[None, None]
        s_ = torch.cat([s, s], dim=-1)[None, None]
        return t * c_ + rotate_half(t) * s_

    return rot(q, cos_q, sin_q), rot(k, cos_k, sin_k)


# ── Multi-Head Attention ─────────────────────────────────────────────────────

class MHA(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.H = n_heads
        self.D = d_model // n_heads
        self.dropout_p = dropout
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def _split(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.H, self.D).transpose(1, 2)

    def forward(self, q, k, v,
                attn_mask=None, key_padding_mask=None,
                rope_q=None, rope_k=None,
                return_attn=False):
        B, Tq, _ = q.shape
        _, Tk, _ = k.shape
        Q = self._split(self.q_proj(q))
        K = self._split(self.k_proj(k))
        V = self._split(self.v_proj(v))

        if rope_q is not None:
            Q, K = apply_rope(Q, K, rope_q[0], rope_q[1],
                              rope_k[0] if rope_k else None,
                              rope_k[1] if rope_k else None)

        if return_attn:
            # Manual softmax để lấy attention weights
            scale = math.sqrt(self.D)
            scores = torch.matmul(Q, K.transpose(-2, -1)) / scale  # [B,H,Tq,Tk]
            if attn_mask is not None:
                scores = scores + attn_mask
            if key_padding_mask is not None:
                scores = scores.masked_fill(
                    key_padding_mask[:, None, None, :], float('-inf'))
            attn_weights = torch.softmax(scores, dim=-1)  # [B,H,Tq,Tk]
            ctx = torch.matmul(attn_weights, V)
            ctx = ctx.transpose(1, 2).contiguous().view(B, Tq, -1)
            return self.o_proj(ctx), attn_weights
        else:
            sdpa_mask = None
            if attn_mask is not None or key_padding_mask is not None:
                sdpa_mask = torch.zeros(B, self.H, Tq, Tk,
                                        device=Q.device, dtype=Q.dtype)
                if attn_mask is not None:
                    sdpa_mask = sdpa_mask + attn_mask
                if key_padding_mask is not None:
                    sdpa_mask = sdpa_mask.masked_fill(
                        key_padding_mask[:, None, None, :], float('-inf'))
            dp = self.dropout_p if self.training else 0.0
            ctx = F.scaled_dot_product_attention(Q, K, V,
                                                  attn_mask=sdpa_mask,
                                                  dropout_p=dp)
            ctx = ctx.transpose(1, 2).contiguous().view(B, Tq, -1)
            return self.o_proj(ctx)


# ── FFN ──────────────────────────────────────────────────────────────────────

class ReLUFFN(nn.Module):
    def __init__(self, d_model, d_hidden, dropout=0.0):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_hidden, bias=False)
        self.w2 = nn.Linear(d_hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.drop(F.relu(self.w1(x))))


# ── Encoder / Decoder Layers ─────────────────────────────────────────────────

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, layer_drop=0.0):
        super().__init__()
        self.attn = MHA(d_model, n_heads, dropout)
        self.ffn = ReLUFFN(d_model, d_ff, dropout)
        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.layer_drop = layer_drop

    def forward(self, x, src_mask=None, src_key_padding_mask=None, rope=None):
        if self.training and self.layer_drop > 0:
            if torch.rand([], device=x.device) < self.layer_drop:
                return x
        n = self.norm1(x)
        x = x + self.drop(self.attn(n, n, n,
                                     attn_mask=src_mask,
                                     key_padding_mask=src_key_padding_mask,
                                     rope_q=rope, rope_k=rope))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, layer_drop=0.0):
        super().__init__()
        self.self_attn = MHA(d_model, n_heads, dropout)
        self.cross_attn = MHA(d_model, n_heads, dropout)
        self.ffn = ReLUFFN(d_model, d_ff, dropout)
        self.norm1 = nn.RMSNorm(d_model)
        self.norm2 = nn.RMSNorm(d_model)
        self.norm3 = nn.RMSNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.layer_drop = layer_drop

    def forward(self, tgt, mem,
                tgt_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None, rope=None,
                return_cross_attn=False):
        if self.training and self.layer_drop > 0:
            if torch.rand([], device=tgt.device) < self.layer_drop:
                return (tgt, None) if return_cross_attn else tgt

        n = self.norm1(tgt)
        tgt = tgt + self.drop(self.self_attn(n, n, n,
                                              attn_mask=tgt_mask,
                                              key_padding_mask=tgt_key_padding_mask,
                                              rope_q=rope, rope_k=rope))
        n = self.norm2(tgt)
        if return_cross_attn:
            cross_out, cross_weights = self.cross_attn(
                n, mem, mem,
                key_padding_mask=memory_key_padding_mask,
                return_attn=True)
            tgt = tgt + self.drop(cross_out)
            tgt = tgt + self.drop(self.ffn(self.norm3(tgt)))
            return tgt, cross_weights
        else:
            tgt = tgt + self.drop(self.cross_attn(n, mem, mem,
                                                    key_padding_mask=memory_key_padding_mask))
            tgt = tgt + self.drop(self.ffn(self.norm3(tgt)))
            return tgt


# ── TransformerV15 ────────────────────────────────────────────────────────────

class TransformerV15(nn.Module):
    """v15: ~48M params, weight tying, RoPE, RMSNorm, LayerDrop."""

    def __init__(self, n_layers, d_model, n_heads, d_ff,
                 vocab_size, dropout, layer_drop=0.0, pad_id=0):
        super().__init__()
        self.d_model = d_model
        self.head_dim = d_model // n_heads
        self.pad_id = pad_id

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.emb_drop = nn.Dropout(dropout)

        self.enc_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout, layer_drop)
            for _ in range(n_layers)])
        self.dec_layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout, layer_drop)
            for _ in range(n_layers)])

        self.enc_norm = nn.RMSNorm(d_model)
        self.dec_norm = nn.RMSNorm(d_model)

        # Weight tying
        self.generator = nn.Linear(d_model, vocab_size, bias=False)
        self.generator.weight = self.tok_emb.weight

    def _rope(self, seq_len, device):
        return build_rope_cache(seq_len, self.head_dim, device)

    def encode(self, src, src_mask, src_pad_mask):
        x = self.emb_drop(self.tok_emb(src) * math.sqrt(self.d_model))
        rope = self._rope(src.size(1), src.device)
        for layer in self.enc_layers:
            x = layer(x, src_mask, src_pad_mask, rope=rope)
        return self.enc_norm(x)

    def decode(self, tgt, mem, tgt_mask, tgt_pad_mask, mem_pad_mask,
               return_cross_attn=False):
        x = self.emb_drop(self.tok_emb(tgt) * math.sqrt(self.d_model))
        rope = self._rope(tgt.size(1), tgt.device)
        cross_attns = []
        for layer in self.dec_layers:
            if return_cross_attn:
                x, attn = layer(x, mem, tgt_mask, tgt_pad_mask, mem_pad_mask,
                                rope=rope, return_cross_attn=True)
                cross_attns.append(attn)  # [B, H, Tq, Tk]
            else:
                x = layer(x, mem, tgt_mask, tgt_pad_mask, mem_pad_mask,
                          rope=rope)
        x = self.dec_norm(x)
        if return_cross_attn:
            return x, cross_attns
        return x

    def forward(self, src, tgt, src_mask, tgt_mask, src_pad, tgt_pad):
        mem = self.encode(src, src_mask, src_pad)
        out = self.decode(tgt, mem, tgt_mask, tgt_pad, src_pad)
        return self.generator(out)


# ── Mask Helpers ─────────────────────────────────────────────────────────────

def generate_square_subsequent_mask(sz, device):
    return torch.triu(
        torch.full((sz, sz), float('-inf'), device=device), diagonal=1)


def load_v15_model(ckpt_path, device='cpu'):
    """Load TransformerV15 từ checkpoint file."""
    VOCAB_SIZE = 8000
    D_MODEL = 512
    N_HEADS = 8
    N_LAYERS = 6
    D_FF = 2048
    DROPOUT = 0.1
    LAYER_DROP = 0.05
    PAD_ID = 0  # sẽ cập nhật sau khi load SPM

    model = TransformerV15(
        n_layers=N_LAYERS, d_model=D_MODEL, n_heads=N_HEADS,
        d_ff=D_FF, vocab_size=VOCAB_SIZE, dropout=DROPOUT,
        layer_drop=LAYER_DROP, pad_id=PAD_ID
    )

    ckpt = torch.load(ckpt_path, map_location=device)
    # Checkpoint có thể là state_dict trực tiếp hoặc có key 'model'
    state = ckpt.get('model', ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=False)
    model.eval()
    model.to(device)
    print(f"✅ Loaded model from {ckpt_path}")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Parameters: {n_params:,} (~{n_params/1e6:.1f}M)")
    return model
