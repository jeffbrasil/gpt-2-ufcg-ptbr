import torch
import torch.nn as nn
from llms_from_scratch.ch04 import GPTModel


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, emb_dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Calcula o RMS em float32 para estabilidade numérica em fp16
        rms = torch.sqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + self.eps)
        x_norm = (x.float() / rms).to(x.dtype)
        return x_norm * self.weight


def criar_gpt2_com_rmsnorm(cfg: dict) -> GPTModel:
    """Instancia o GPTModel substituindo todas as camadas LayerNorm por RMSNorm."""
    modelo = GPTModel(cfg)
    for bloco in modelo.trf_blocks:
        bloco.norm1 = RMSNorm(cfg["emb_dim"])
        bloco.norm2 = RMSNorm(cfg["emb_dim"])
    modelo.final_norm = RMSNorm(cfg["emb_dim"])
    return modelo


def criar_modelo(variant: str, cfg: dict) -> GPTModel:
    """Fábrica de modelos suportados pelo experimento ('vanilla' ou 'rmsnorm')."""
    variant = variant.lower().strip()
    if variant == "vanilla":
        return GPTModel(cfg)
    if variant == "rmsnorm":
        return criar_gpt2_com_rmsnorm(cfg)
    raise ValueError(f"Variante desconhecida: '{variant}'. Use 'vanilla' ou 'rmsnorm'.")


def contar_parametros(model: nn.Module) -> dict:
    """Retorna o total de parâmetros treináveis e os parâmetros sem a cabeça de saída."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    cabeca = model.out_head.weight.numel() if hasattr(model, "out_head") else 0
    return {
        "total": total,
        "sem_out_head": total - cabeca,
    }