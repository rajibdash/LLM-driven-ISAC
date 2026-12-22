# Author: Rajib Dash
"""LLM-ISAC: DDS encoder + prompt fusion + frozen LLM with LoRA + task heads (paper Fig. 2)."""

from __future__ import annotations

import zlib

import torch
from torch import nn

from ..data import GridSpec
from .cross_modal_fusion import CrossModalFusion
from .dds_transformer import DDSTransformer
from .heads import apply_heads, build_heads
from .lora import add_lora


class _TinyLayer(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        h = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(h.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.norm2(x))


class TinyLLM(nn.Module):
    """Small causal transformer with random weights: an offline stand-in for tests and CI.

    It has no language knowledge, so results obtained with it say nothing about LLMs. The
    weights come from a fixed seed: like a downloaded model, every instance is identical, so
    checkpoints do not need to store them.
    """

    def __init__(self, hidden_size: int = 64, layers: int = 2, vocab: int = 4096):
        super().__init__()
        self.hidden_size, self.vocab = hidden_size, vocab
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.embedding = nn.Embedding(vocab, hidden_size)
            nn.init.normal_(self.embedding.weight, std=0.1)
            self.layers = nn.ModuleList(_TinyLayer(hidden_size, 4) for _ in range(layers))

    def embed_text(self, text: str) -> torch.Tensor:
        ids = [zlib.crc32(word.encode()) % self.vocab for word in text.split()]
        return self.embedding(torch.tensor(ids, device=self.embedding.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class HuggingFaceLLM(nn.Module):
    """Any pre-trained Hugging Face causal LM, used through its input embeddings."""

    def __init__(self, name: str):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModel.from_pretrained(name, torch_dtype=dtype)
        self.model.config.use_cache = False
        self.hidden_size = self.model.config.hidden_size

    def embed_text(self, text: str) -> torch.Tensor:
        table = self.model.get_input_embeddings()
        ids = self.tokenizer(text, return_tensors="pt").input_ids[0].to(table.weight.device)
        return table(ids).float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = self.model.get_input_embeddings().weight.dtype
        return self.model(inputs_embeds=x.to(dtype)).last_hidden_state.float()


class LLMISAC(nn.Module):
    """The full model. Only LoRA matrices are trainable inside the LLM."""

    sensing = comm = True

    def __init__(self, spec: GridSpec, llm: str = "tiny", d_model: int = 128, n_heads: int = 4,
                 n_blocks: int = 2, patch=(8, 8), lora_rank: int = 8, lora_alpha: float = 16):
        super().__init__()
        self.encoder = DDSTransformer(spec, d_model, n_heads, n_blocks, tuple(patch))
        self.pool = nn.Linear(spec.n_rx * d_model, d_model)
        self.llm = TinyLLM() if llm == "tiny" else HuggingFaceLLM(llm)
        self.lora_layers = add_lora(self.llm, lora_rank, lora_alpha)
        d_llm = self.llm.hidden_size
        self.fusion = CrossModalFusion(d_model, d_llm, d_model)
        self.projector = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_llm),
                                       nn.LayerNorm(d_llm))
        self.heads = build_heads(d_llm, self.encoder.grid, self.encoder.patch, spec)
        # Injected tokens get the scale of real word embeddings.
        with torch.no_grad():
            words = self.llm.embed_text("integrated sensing and communication system")
            self.register_buffer("token_scale", words.square().mean().sqrt(), persistent=False)
        self._prompt_cache: tuple[str, torch.Tensor] | None = None

    def train(self, mode: bool = True):
        super().train(mode)
        self.llm.eval()  # no dropout in the frozen backbone
        return self

    def embed_prompt(self, prompt: str) -> torch.Tensor:
        if self._prompt_cache is None or self._prompt_cache[0] != prompt:
            with torch.no_grad():
                self._prompt_cache = (prompt, self.llm.embed_text(prompt))
        return self._prompt_cache[1].to(self.token_scale.device)

    def forward(self, cube: torch.Tensor, equalized: torch.Tensor, snr_db: torch.Tensor,
                prompt: str, task_weights: tuple[float, float] = (0.5, 0.5)):
        """One scenario-level prompt is shared by the batch. Returns predictions by task."""
        encoded = self.encoder(cube)  # [B, Nr, T, d]
        signal = self.pool(encoded.transpose(1, 2).flatten(2))
        b = signal.shape[0]
        embedded = self.embed_prompt(prompt)[None].expand(b, -1, -1)
        weights = signal.new_tensor(task_weights).expand(b, 2)
        fused = self.fusion(signal, embedded, snr_db, weights)
        hidden = self.llm(self.projector(fused) * self.token_scale)  # H_L
        return apply_heads(self.heads, hidden, equalized, snr_db)
