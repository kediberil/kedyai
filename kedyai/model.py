"""Sıfırdan yazılmış modern Decoder-only Transformer (Mini-LLM) mimarisi.

Kullanılan modern bileşenler (Llama / Qwen / Gemma tarzı):
- RMSNorm (LayerNorm'dan daha basit ve hızlı normalizasyon)
- RoPE (Rotary Positional Embedding - dönel konum kodlaması)
- Causal Multi-Head Self-Attention (PyTorch SDPA / Flash Attention uyumlu)
- SwiGLU Feed-Forward Network
- Weight Tying (Giriş embedding ve çıkış lm_head ağırlık paylaşımı)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class KedyConfig:
    """KedyAI model hiperparametreleri."""

    vocab_size: int = 1024
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    d_ff: int = 512
    max_seq_len: int = 256
    dropout: float = 0.1
    rope_theta: float = 10000.0
    pad_id: int = 0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model değeri n_heads değerine tam bölünmelidir.")
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError("RoPE için head_dim (d_model // n_heads) çift sayı olmalıdır.")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_preset(cls, name: str, vocab_size: int = 1024, **overrides) -> KedyConfig:
        """Hazır model boyutları: 'nano', 'micro', 'small'."""
        presets = {
            "nano": dict(d_model=192, n_layers=4, n_heads=6, d_ff=512, max_seq_len=256),
            "micro": dict(d_model=384, n_layers=6, n_heads=6, d_ff=1024, max_seq_len=512),
            "small": dict(d_model=512, n_layers=10, n_heads=8, d_ff=1408, max_seq_len=512),
        }
        key = name.lower()
        if key not in presets:
            raise ValueError(f"Bilinmeyen preset '{name}'. Seçenekler: {list(presets.keys())}")
        params = dict(vocab_size=vocab_size, **presets[key])
        params.update(overrides)
        return cls(**params)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (sıfırdan)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE için kosinüs ve sinüs frekans tablolarını önceden hesaplar."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim / 2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (max_seq_len, head_dim)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Son boyutun iki yarısını (-x2, x1) şeklinde döndürür."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Query veya Key tensörüne dönel konum kodlamasını (RoPE) uygular."""
    # x: (batch, n_heads, seq_len, head_dim)
    # cos/sin: (seq_len, head_dim) -> (1, 1, seq_len, head_dim)
    seq_len = x.shape[2]
    c = cos[:seq_len].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype, device=x.device)
    s = sin[:seq_len].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype, device=x.device)
    return (x * c) + (_rotate_half(x) * s)


class CausalSelfAttention(nn.Module):
    """Nedensel (Causal) Çok Başlı Öz-Dikkat (Multi-Head Self-Attention) katmanı."""

    def __init__(self, config: KedyConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.resid_drop = nn.Dropout(config.dropout)

    def forward(
        self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, rope_cos, rope_sin)
        k = apply_rope(k, rope_cos, rope_sin)

        # is_causal=True sayesinde her token yalnızca kendisini ve önceki tokenları görür.
        attn_drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=attn_drop, is_causal=True
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_drop(self.o_proj(out))


class SwiGLU(nn.Module):
    """Kapılı Feed-Forward ağı: SwiGLU aktivasyonu."""

    def __init__(self, config: KedyConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm kullanan tek bir Transformer Decoder bloğu."""

    def __init__(self, config: KedyConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.ffn = SwiGLU(config)

    def forward(
        self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope_cos, rope_sin)
        x = x + self.ffn(self.norm2(x))
        return x


class KedyLLM(nn.Module):
    """KedyAI: Sıfırdan Decoder-only Transformer dil modeli."""

    def __init__(self, config: KedyConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_id)
        self.emb_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        head_dim = config.d_model // config.n_heads
        rope_cos, rope_sin = precompute_rope_freqs(head_dim, config.max_seq_len, config.rope_theta)
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        # Ağırlık başlangıcı
        self.apply(self._init_weights)
        # Artık (residual) çıkış projeksiyonlarını derinliğe göre ölçekle (kararlı eğitim için)
        resid_scale = 1.0 / math.sqrt(2.0 * config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=0.02 * resid_scale)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=0.02 * resid_scale)

        # Weight tying: başlangıçtan sonra bağla ki iki katman aynı matrisi paylaşsın.
        self.lm_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def num_parameters(self) -> int:
        """Paylaşılan ağırlıkları çift saymadan toplam parametre sayısını döndürür."""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = idx.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Dizi uzunluğu ({seq_len}) max_seq_len ({self.config.max_seq_len}) değerini aşıyor."
            )

        x = self.emb_drop(self.tok_emb(idx))
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int | None = 40,
        top_p: float | None = 0.9,
        repetition_penalty: float = 1.1,
        eos_id: int | None = 2,
    ) -> torch.Tensor:
        """Verilen başlangıç tokenlarından itibaren otoregresif metin üretir."""
        was_training = self.training
        self.eval()
        try:
            out = idx
            for _ in range(max_new_tokens):
                cond = out[:, -self.config.max_seq_len :]
                logits, _ = self(cond)
                next_logits = logits[:, -1, :].float()

                # Tekrar cezası (repetition penalty)
                if repetition_penalty is not None and repetition_penalty != 1.0:
                    for b in range(out.size(0)):
                        seen = torch.unique(out[b])
                        scores = next_logits[b, seen]
                        next_logits[b, seen] = torch.where(
                            scores > 0,
                            scores / repetition_penalty,
                            scores * repetition_penalty,
                        )

                # temperature <= 0 ise en olası tokenı seç (greedy decoding)
                if temperature <= 0.0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    next_logits = next_logits / temperature

                    # Top-K filtreleme
                    if top_k is not None and 0 < top_k < next_logits.size(-1):
                        top_vals, _ = torch.topk(next_logits, top_k, dim=-1)
                        threshold = top_vals[:, -1].unsqueeze(-1)
                        next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))

                    # Top-P (Nucleus) filtreleme
                    if top_p is not None and 0.0 < top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(next_logits, descending=True, dim=-1)
                        sorted_probs = F.softmax(sorted_logits, dim=-1)
                        cum_probs = torch.cumsum(sorted_probs, dim=-1)
                        # Eşiği aşan ilk token tutulur, sonrakiler elenir.
                        remove_mask = (cum_probs - sorted_probs) > top_p
                        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                        next_logits = torch.full_like(next_logits, float("-inf"))
                        next_logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)

                    probs = F.softmax(next_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                out = torch.cat([out, next_token], dim=1)

                # Batch içindeki tüm diziler eos_id ürettiyse erken dur
                if eos_id is not None and torch.all(next_token.squeeze(-1) == eos_id):
                    break

            return out
        finally:
            if was_training:
                self.train()
