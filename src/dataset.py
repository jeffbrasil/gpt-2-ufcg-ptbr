import os
from itertools import islice
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SEP = "\n<|endoftext|>\n"


def tokenizar_arquivo_txt(txt_path: str, tokenizer, tamanho_lote: int = 1000, cache_npy_path: str | None = None) -> np.ndarray:
    """Codifica um arquivo .txt separado por <|endoftext|> em um array 1D uint16."""
    if cache_npy_path and os.path.exists(cache_npy_path):
        return np.load(cache_npy_path)

    with open(txt_path, encoding="utf-8") as f:
        docs = [d for d in f.read().split(SEP) if d.strip()]

    pedacos = []
    for i in range(0, len(docs), tamanho_lote):
        for ids in tokenizer.encode_batch(docs[i : i + tamanho_lote]):
            pedacos.append(np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16))

    tokens = np.concatenate(pedacos)
    if cache_npy_path:
        os.makedirs(os.path.dirname(cache_npy_path), exist_ok=True)
        np.save(cache_npy_path, tokens)
    return tokens


class GPTDatasetTokens(Dataset):
    """Recorta janelas deslizantes sob demanda a partir de um array pré-tokenizado."""

    def __init__(self, token_ids: np.ndarray, max_length: int, stride: int):
        self.ids = torch.from_numpy(token_ids.astype(np.int64))
        self.max_length = max_length
        self.stride = stride
        self.n = len(range(0, len(token_ids) - max_length, stride))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        i = idx * self.stride
        x = self.ids[i : i + self.max_length]
        y = self.ids[i + 1 : i + self.max_length + 1]
        return x, y


def criar_dataloader(
    token_ids: np.ndarray,
    batch_size: int = 32,
    max_length: int = 256,
    stride: int = 256,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 2,
    seed: int = 123,
    pin_memory: bool = False,
) -> DataLoader:
    dataset = GPTDatasetTokens(token_ids, max_length, stride)
    gerador = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=gerador,
    )


def lotes_da_epoca(
    train_ids: np.ndarray,
    epoca: int,
    batch_size: int = 32,
    context_length: int = 256,
    seed_base: int = 123,
    pular: int = 0,
    pin_memory: bool = False,
):
    """Recria o DataLoader da época com semente determinística e avança até o lote salvo."""
    loader = criar_dataloader(
        token_ids=train_ids,
        batch_size=batch_size,
        max_length=context_length,
        stride=context_length,
        shuffle=True,
        drop_last=True,
        seed=seed_base + epoca,
        pin_memory=pin_memory,
    )
    return islice(iter(loader), pular, None)