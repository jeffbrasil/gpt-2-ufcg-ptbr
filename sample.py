import argparse
import json
import torch

from src.checkpoint_utils import garantir_checkpoint
from src.generate import PROMPTS_FIXOS, gerar_texto
from src.model import criar_modelo
from src.tokenizer_utils import TokenizadorUFCG


def main():
    parser = argparse.ArgumentParser(description="Geração de amostras nos 3 prompts fixos da disciplina.")
    parser.add_argument("--model_type", type=str, required=True, choices=["vanilla", "rmsnorm"], help="Arquitetura do modelo.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Caminho local do checkpoint (.pt). Se omitido, baixa do Drive.")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json", help="Caminho do tokenizador.")
    parser.add_argument("--config", type=str, default="configs/base_11m.json", help="Caminho do JSON de configuração.")
    parser.add_argument("--max_new_tokens", type=int, default=50, help="Quantidade de tokens a gerar.")
    parser.add_argument("--seed", type=int, default=123, help="Semente para amostragem.")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)["model"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = garantir_checkpoint(args.model_type, args.checkpoint)
    tokenizer = TokenizadorUFCG(args.tokenizer)

    model = criar_modelo(args.model_type, cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)

    estrategias = [
        ("Greedy (temp=0.0)", {"temperature": 0.0, "top_k": None, "top_p": None}),
        ("Top-K (temp=0.8, k=40)", {"temperature": 0.8, "top_k": 40, "top_p": None}),
        ("Top-P / Nucleus (temp=0.8, p=0.9)", {"temperature": 0.8, "top_k": None, "top_p": 0.9}),
    ]

    for prompt in PROMPTS_FIXOS:
        print("=" * 80)
        print(f'PROMPT: "{prompt}"')
        for nome, params in estrategias:
            torch.manual_seed(args.seed)
            texto = gerar_texto(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                device=device,
                context_size=cfg["context_length"],
                max_new_tokens=args.max_new_tokens,
                **params,
            )
            print(f"  [{nome}]: {texto.replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()