import gc
import os
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


class TokenizadorUFCG:
    """Envolve o tokenizador da Hugging Face com a interface do tiktoken usada no livro."""

    def __init__(self, caminho: str):
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        self.n_vocab = self.tok.get_vocab_size()

    def encode(self, texto: str, allowed_special=None) -> list[int]:
        return self.tok.encode(texto).ids

    def encode_batch(self, textos: list[str]) -> list[list[int]]:
        return [e.ids for e in self.tok.encode_batch(textos)]

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False)


def treinar_tokenizador_bpe(train_txt_path: str, output_json_path: str, vocab_size: int = 16000) -> TokenizadorUFCG:
    """Treina um BPE em nível de byte via streaming para evitar consumo excessivo de RAM."""
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)

    bpe_model = Tokenizer(models.BPE())
    bpe_model.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    bpe_model.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    def iterador_linhas(caminho: str, tamanho_bloco: int = 1000):
        bloco = []
        with open(caminho, encoding="utf-8") as f:
            for linha in f:
                if linha.strip() and linha.strip() != "<|endoftext|>":
                    bloco.append(linha)
                    if len(bloco) >= tamanho_bloco:
                        yield bloco
                        bloco = []
            if bloco:
                yield bloco

    bpe_model.train_from_iterator(iterador_linhas(train_txt_path), trainer=trainer)
    bpe_model.save(output_json_path)
    del bpe_model, trainer
    gc.collect()

    return TokenizadorUFCG(output_json_path)


def obter_bytes_por_token(tokenizer: TokenizadorUFCG) -> torch.Tensor:
    """Calcula o tamanho em bytes UTF-8 de cada token do vocabulário para o cálculo de BPB."""
    bytes_por_token = torch.tensor(
        [len(tokenizer.decode([i]).encode("utf-8")) for i in range(tokenizer.n_vocab)],
        dtype=torch.long,
    )
    bytes_por_token[tokenizer.eot_id] = 1
    return bytes_por_token