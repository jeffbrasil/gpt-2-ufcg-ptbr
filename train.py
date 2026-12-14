import argparse
import csv
import hashlib
import json
import math
import os
import time
import torch
import torch.nn.functional as F

from src.dataset import criar_dataloader, lotes_da_epoca, tokenizar_arquivo_txt
from src.model import contar_parametros, criar_modelo
from src.tokenizer_utils import TokenizadorUFCG, obter_bytes_por_token, treinar_tokenizador_bpe
from evaluate import avaliar_bpb, calcular_sha256


def obter_lr_agendada(passo: int, total_passos: int, lr_maxima: float, passos_warmup: int, lr_minima: float = 1e-6) -> float:
    if passo < passos_warmup:
        return lr_maxima * ((passo + 1) / max(1, passos_warmup))
    if passo >= total_passos:
        return lr_minima
    progresso = (passo - passos_warmup) / max(1, total_passos - passos_warmup)
    fator_cosseno = 0.5 * (1.0 + math.cos(math.pi * progresso))
    return lr_minima + (lr_maxima - lr_minima) * fator_cosseno


def criar_otimizador_adamw(model: torch.nn.Module, lr: float, weight_decay: float = 0.1) -> torch.optim.AdamW:
    params_com_decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    params_sem_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    grupos = [
        {"params": params_com_decay, "weight_decay": weight_decay},
        {"params": params_sem_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(grupos, lr=lr, betas=(0.9, 0.95))


def salvar_checkpoint_seguro(caminho: str, model, optimizer, passo: int, epoca: int, lote_na_epoca: int, extra: dict | None = None):
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    tmp_caminho = caminho + ".tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "passo": passo,
            "epoca": epoca,
            "lote_na_epoca": lote_na_epoca,
            "extra": extra or {},
        },
        tmp_caminho,
    )
    os.replace(tmp_caminho, caminho)


@torch.no_grad()
def calc_loss_loader(data_loader, model, device: torch.device, num_batches: int | None = None) -> float:
    if len(data_loader) == 0:
        return float("nan")
    limite = len(data_loader) if num_batches is None else min(num_batches, len(data_loader))
    total_loss = 0.0
    for i, (xb, yb) in enumerate(data_loader):
        if i >= limite:
            break
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total_loss += F.cross_entropy(logits.flatten(0, 1), yb.flatten()).item()
    return total_loss / limite


def main():
    parser = argparse.ArgumentParser(description="Treinamento do GPT-2 em Português (Vanilla ou RMSNorm).")
    parser.add_argument("--variant", type=str, required=True, choices=["vanilla", "rmsnorm"], help="Variante do modelo.")
    parser.add_argument("--data_dir", type=str, default="corpus", help="Diretório contendo train.txt e val.txt.")
    parser.add_argument("--tokenizer", type=str, default="tokenizer/tokenizer.json", help="Caminho do tokenizador BPE.")
    parser.add_argument("--config", type=str, default="configs/base_11m.json", help="Arquivo JSON de hiperparâmetros.")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints", help="Diretório de saída dos checkpoints.")
    parser.add_argument("--log_dir", type=str, default="logs", help="Diretório de saída dos logs CSV.")
    parser.add_argument("--epochs", type=int, default=None, help="Sobrescreve o número de épocas do config.")
    parser.add_argument("--seed", type=int, default=None, help="Sobrescreve a semente do config.")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        full_cfg = json.load(f)
    model_cfg = full_cfg["model"]
    train_cfg = full_cfg["training"]

    seed = args.seed if args.seed is not None else train_cfg["seed"]
    num_epochs = args.epochs if args.epochs is not None else train_cfg["num_epochs"]
    batch_size = train_cfg["batch_size"]
    context_length = model_cfg["context_length"]

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_txt = os.path.join(args.data_dir, "train.txt")
    val_txt = os.path.join(args.data_dir, "val.txt")

    if not os.path.exists(args.tokenizer):
        print(f"Tokenizador não encontrado em {args.tokenizer}. Treinando BPE 16k...")
        tokenizer = treinar_tokenizador_bpe(train_txt, args.tokenizer, vocab_size=model_cfg["vocab_size"])
    else:
        tokenizer = TokenizadorUFCG(args.tokenizer)

    cache_dir = os.path.join(args.data_dir, ".cache_tokens")
    train_ids = tokenizar_arquivo_txt(train_txt, tokenizer, cache_npy_path=os.path.join(cache_dir, "train_ids.npy"))
    val_ids = tokenizar_arquivo_txt(val_txt, tokenizer, cache_npy_path=os.path.join(cache_dir, "val_ids.npy"))

    pin_mem = device.type == "cuda"
    train_loader = criar_dataloader(train_ids, batch_size, context_length, context_length, shuffle=True, drop_last=True, seed=seed, pin_memory=pin_mem)
    val_loader = criar_dataloader(val_ids, batch_size, context_length, context_length, shuffle=False, drop_last=False, seed=seed, pin_memory=pin_mem)

    model = criar_modelo(args.variant, model_cfg).to(device)
    params_info = contar_parametros(model)
    print(f"Variante: {args.variant} | Dispositivo: {device} | Parâmetros: {params_info['total']:,}")

    optimizer = criar_otimizador_adamw(model, lr=train_cfg["lr_max"], weight_decay=train_cfg["weight_decay"])

    ckpt_path = os.path.join(args.ckpt_dir, f"gpt2_{args.variant}_final.pt")
    log_csv_path = os.path.join(args.log_dir, f"log_{args.variant}.csv")
    os.makedirs(args.log_dir, exist_ok=True)

    passos_por_epoca = len(train_loader)
    total_passos = num_epochs * passos_por_epoca
    passos_warmup = int(train_cfg["warmup_frac"] * total_passos)
    eval_freq = max(1, passos_por_epoca // 10)
    save_freq = train_cfg["save_freq"]

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    global_step = 0
    epoca_inicial = 0
    lote_inicial = 0
    tokens_seen = 0
    train_losses, val_losses, track_tokens_seen = [], [], []

    if os.path.exists(ckpt_path):
        print(f"Retomando checkpoint: {ckpt_path}")
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        global_step = ck["passo"]
        epoca_inicial = ck["epoca"]
        lote_inicial = ck["lote_na_epoca"]
        extra = ck.get("extra", {})
        tokens_seen = extra.get("tokens_seen", 0)
        train_losses = extra.get("train_losses", [])
        val_losses = extra.get("val_losses", [])
        track_tokens_seen = extra.get("track_tokens_seen", [])
    else:
        with open(log_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["step", "tokens_seen", "lr", "train_loss", "val_loss", "perplexity_val", "tokens_per_sec", "peak_vram_mb"])

    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    t_inicio = time.time()
    tokens_sessao = 0

    for epoch in range(epoca_inicial, num_epochs):
        model.train()
        pular = lote_inicial if epoch == epoca_inicial else 0
        iterador_lotes = lotes_da_epoca(train_ids, epoch, batch_size, context_length, seed_base=seed, pular=pular, pin_memory=pin_mem)

        for offset, (xb, yb) in enumerate(iterador_lotes):
            lote_atual = pular + offset + 1

            lr_atual = obter_lr_agendada(global_step, total_passos, train_cfg["lr_max"], passos_warmup, train_cfg["lr_min"])
            for pg in optimizer.param_groups:
                pg["lr"] = lr_atual

            optimizer.zero_grad(set_to_none=True)
            xb, yb = xb.to(device), yb.to(device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits.flatten(0, 1), yb.flatten())

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=train_cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()

            n_tokens = xb.numel()
            tokens_seen += n_tokens
            tokens_sessao += n_tokens
            global_step += 1

            if global_step % eval_freq == 0 or global_step == total_passos:
                model.eval()
                tr_loss = calc_loss_loader(train_loader, model, device, num_batches=train_cfg["eval_iter"])
                va_loss = calc_loss_loader(val_loader, model, device, num_batches=train_cfg["eval_iter"])
                model.train()

                ppl_val = math.exp(va_loss)
                train_losses.append(tr_loss)
                val_losses.append(va_loss)
                track_tokens_seen.append(tokens_seen)

                tok_s = tokens_sessao / max(1e-6, time.time() - t_inicio)
                mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if use_amp else 0.0

                print(f"Step {global_step:04d}/{total_passos} | LR {lr_atual:.2e} | Train: {tr_loss:.4f} | Val: {va_loss:.4f} (PPL {ppl_val:.2f}) | {tok_s:,.0f} tok/s | VRAM: {mem_mb:.0f} MB")

                with open(log_csv_path, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([global_step, tokens_seen, f"{lr_atual:.6e}", f"{tr_loss:.4f}", f"{va_loss:.4f}", f"{ppl_val:.2f}", f"{tok_s:.1f}", f"{mem_mb:.1f}"])

            if global_step % save_freq == 0:
                salvar_checkpoint_seguro(
                    ckpt_path, model, optimizer, global_step, epoch, lote_atual,
                    extra={"tokens_seen": tokens_seen, "train_losses": train_losses, "val_losses": val_losses, "track_tokens_seen": track_tokens_seen},
                )

        salvar_checkpoint_seguro(
            ckpt_path, model, optimizer, global_step, epoch + 1, 0,
            extra={"tokens_seen": tokens_seen, "train_losses": train_losses, "val_losses": val_losses, "track_tokens_seen": track_tokens_seen},
        )

    bytes_por_token = obter_bytes_por_token(tokenizer)
    val_loss_full, ppl_full, bpb_full = avaliar_bpb(model, val_loader, bytes_por_token, device)
    print(f"\nConcluído ({args.variant}) -> Val Loss: {val_loss_full:.4f} | PPL: {ppl_full:.2f} | BPB: {bpb_full:.4f}")
    print(f"SHA-256 ({ckpt_path}): {calcular_sha256(ckpt_path)}")


if __name__ == "__main__":
    main()