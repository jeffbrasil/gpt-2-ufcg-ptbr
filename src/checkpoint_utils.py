import hashlib
import os
import gdown

CHECKPOINTS_REMOTOS = {
    "vanilla": {
        "drive_id": "1AnGRwPtvYETuuIyNxLjivGk_HTC_WSfF",
        "filename": "gpt2_vanilla_final.pt",
        "sha256": "86839e3c6a407e556e265aa0d1a8c0b4e6455c788380d391fb655cc5f85619ca",
    },
    "rmsnorm": {
        "drive_id": "1XrqmZgi8bl7jqfC6oxEibiOMO3ADXGw9",
        "filename": "gpt2_rmsnorm_final.pt",
        "sha256": "c52a551a217f60d33f000950a3eb6f528ccc68d2e5e1cd7075f3c5d44ffb5b47",
    },
}


def calcular_sha256(caminho: str) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def garantir_checkpoint(model_type: str, checkpoint_path: str | None = None, ckpt_dir: str = "checkpoints") -> str:
    """Garante a existência local do checkpoint, baixando do Google Drive se necessário."""
    info = CHECKPOINTS_REMOTOS[model_type]
    destino = checkpoint_path or os.path.join(ckpt_dir, info["filename"])

    if not os.path.exists(destino):
        os.makedirs(os.path.dirname(destino) or ".", exist_ok=True)
        print(f"Checkpoint '{destino}' não encontrado localmente. Baixando do Google Drive...")
        gdown.download(id=info["drive_id"], output=destino, quiet=False)

    if not os.path.exists(destino):
        raise FileNotFoundError(f"Falha ao obter o checkpoint em '{destino}'. Verifique a permissão do link no Drive.")

    return destino