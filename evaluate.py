import argparse
import json
import math
import torch
import torch.nn.functional as F

from src.checkpoint_utils import CHECKPOINTS_REMOTOS, calcular_sha256, garantir_checkpoint
from src.dataset import criar_dataloader, tokenizar_arquivo_txt
from src.model import criar_modelo
from src.tokenizer_utils import TokenizadorUFCG, obter_bytes_por_token


@torch.no_grad()
def avaliar_bpb(model, loader, bytes_por_token: torch.Tensor, device: torch.device) -> tuple[float, float, float]:
    model.eval()
    soma_loss = 0.0
    soma_tokens = 0
    soma_bytes = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb_dev = yb.to(device)
        logits = model(xb)
        loss_lote = F.cross_entropy(logits.flatten(0, 1), yb_dev.flatten(), reduction="sum").item()

        soma_loss += loss_lote
        soma_tokens += yb.numel()
        soma_bytes += bytes_por_token[yb].sum().item()

    loss_media = soma_loss / max(1, soma_tokens)
    perplexidade = math.exp(loss_media)
    bpb = soma_loss / (math.log(2) * max(1, soma_bytes))
    return loss_media, perplexidade, bpb


def main():
    parser = argparse.ArgumentParser(description="Avaliação de BPB e Perplexidade em arquivo de texto.")
    parser.add_argument("--model_type", type=str, required=True, choices=["vanilla", "rmsnorm"], help="Arquitetura do modelo.")
    parser.add_argument("--test_file", type=str, required=True, help="Caminho para o arquivo .txt de avaliação.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Caminho local do checkpoint (.pt). Se omitido, baixa do Drive.")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json", help="Caminho para o tokenizer.json.")
    parser.add_argument("--config", type=str, default="configs/base_11m.json", help="Caminho para o JSON de configuração.")
    parser.add_argument("--batch_size", type=int, default=32, help="Tamanho do lote na avaliação.")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)["model"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = garantir_checkpoint(args.model_type, args.checkpoint)
    sha256_ckpt = calcular_sha256(ckpt_path)
    sha256_esperado = CHECKPOINTS_REMOTOS[args.model_type]["sha256"]

    tokenizer = TokenizadorUFCG(args.tokenizer)
    bytes_por_token = obter_bytes_por_token(tokenizer)

    model = criar_modelo(args.model_type, cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)

    test_ids = tokenizar_arquivo_txt(args.test_file, tokenizer)
    test_loader = criar_dataloader(
        token_ids=test_ids,
        batch_size=args.batch_size,
        max_length=cfg["context_length"],
        stride=cfg["context_length"],
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    loss_media, ppl, bpb = avaliar_bpb(model, test_loader, bytes_por_token, device)

    print(f"Checkpoint : {ckpt_path}")
    print(f"SHA-256    : {sha256_ckpt} ({'OK' if sha256_ckpt == sha256_esperado else 'DIVERGENTE'})")
    print(f"Modelo     : {args.model_type}")
    print(f"Arquivo    : {args.test_file} ({len(test_ids):,} tokens)")
    print(f"Loss Média : {loss_media:.4f}")
    print(f"Perplexid. : {ppl:.2f}")
    print(f"BPB        : {bpb:.4f}")


if __name__ == "__main__":
    main()