
# Atividade 1 — GPT-2 do Zero em Português: Vanilla vs. RMSNorm

Implementação e comparação experimental de um modelo decoder-only Transformer (baseado na arquitetura GPT-2 de *Build a Large Language Model (From Scratch)*, de Sebastian Raschka) treinado do zero sobre o corpus de introduções de trabalhos acadêmicos da UFCG (Trilha Graduação)[cite: 1, 2].

O experimento isola o efeito da substituição da normalização padrão **LayerNorm** pela **RMSNorm** (Zhang & Sennrich, 2019), mantendo idênticos o tokenizador BPE próprio de 16k, a semente (`123`), o cronograma de taxa de aprendizado e o orçamento de 1 época (~27,45M tokens)[cite: 1, 2, 7].

---

## Estrutura do Repositório

```text
├── configs/
│   └── base_11m.json         # Hiperparâmetros fixos da arquitetura e do treinamento
├── logs/
│   ├── log_vanilla.csv       # Histórico versionado de treino e validação (Vanilla)
│   └── log_rmsnorm.csv       # Histórico versionado de treino e validação (RMSNorm)
├── notebooks/
│   └── experimento_colab.ipynb
├── src/
│   ├── __init__.py
│   ├── dataset.py            # Pré-tokenização (uint16), Dataset sob demanda e DataLoaders
│   ├── generate.py           # Decodificação autoregressiva (greedy, temperature, top-k, top-p)
│   ├── model.py              # GPTModel (Vanilla), RMSNorm e contagem de parâmetros
│   └── tokenizer_utils.py    # Wrapper TokenizadorUFCG, treino BPE 16k e cálculo de bytes/token
├── tokenizer/
│   └── tokenizer.json        # Tokenizador BPE (16k) treinado exclusivamente em train.txt
├── evaluate.py               # Script de avaliação de BPB e Perplexidade no conjunto de teste
├── requirements.txt          # Dependências do projeto
├── sample.py                 # Geração de amostras nos 3 prompts fixos da disciplina
└── train.py                  # Script unificado de treinamento com checkpoint e retomada

```

---

## Instalação e Preparação do Corpus

1. **Instale as dependências:**
```bash
pip install -r requirements.txt

```


2. **Posicione os arquivos do corpus:**
Extraia o pacote `corpus_ufcg_introducoes_alunos.zip` no diretório `corpus/` na raiz do projeto (contendo `train.txt` e `val.txt`).
3. **Checkpoints treinados:**
Os checkpoints congelados (`gpt2_vanilla_final.pt` e `gpt2_rmsnorm_final.pt`) devem estar localizados no diretório `checkpoints/` (disponíveis via Git LFS / `[inserir link direto do Google Drive]`).

---

## Reprodução dos Experimentos (Um Comando)

Todos os hiperparâmetros arquiteturais e de otimização estão fixados em `configs/base_11m.json` (`vocab_size=16000`, `context_length=256`, `emb_dim=256`, `n_heads=4`, `n_layers=4`, `batch_size=32`, `lr_max=4e-4`, `lr_min=1e-6`, `warmup_frac=0.1`, `weight_decay=0.1`, `seed=123`).

### 1. Treinamento do Modelo Vanilla (Baseline)

```bash
python train.py --variant vanilla --data_dir corpus --epochs 1 --seed 123

```

### 2. Treinamento do Modelo Modificado (RMSNorm)

```bash
python train.py --variant rmsnorm --data_dir corpus --epochs 1 --seed 123

```

### 3. Geração de Texto nos 3 Prompts Fixos (Greedy, Top-K e Top-P)

```bash
python sample.py --model_type vanilla
python sample.py --model_type rmsnorm

```

### 4. Avaliação Final (Cálculo de BPB no Conjunto de Teste)

Para avaliar o arquivo `test.txt` liberado após o prazo e conferir a integridade do checkpoint via SHA-256:

```bash
python evaluate.py --model_type vanilla --test_file corpus/test.txt
python evaluate.py --model_type rmsnorm --test_file corpus/test.txt

```

---

## Checkpoints Registrados e Hashes SHA-256

Conforme exigido pelo protocolo de avaliação, seguem os hashes SHA-256 dos checkpoints finais congelados antes da liberação do conjunto de teste:

| Modelo | Arquivo | Hash SHA-256 |
| --- | --- | --- |
| **GPT-2 Vanilla** | `checkpoints/gpt2_vanilla_final.pt` | `86839e3c6a407e556e265aa0d1a8c0b4e6455c788380d391fb655cc5f85619ca` |
| **GPT-2 RMSNorm** | `checkpoints/gpt2_rmsnorm_final.pt` | `c52a551a217f60d33f000950a3eb6f528ccc68d2e5e1cd7075f3c5d44ffb5b47` |

---

## Resultados Experimentais

### Tokenizador BPE (16k) — Fertilidade no Treino

| Tokenizador | Tamanho do Vocabulário | Fertilidade (tokens/palavra) |
| --- | --- | --- |
| **BPE Próprio (UFCG)** | 16.000 | **1,3731** |
| **Referência (UFCG)** | 16.000 | 1,3731 |
| **tiktoken (`gpt2`)** | 50.257 | 2,4257 |

### Comparação Vanilla vs. RMSNorm (1 Época / 27.451.392 tokens)

| Métrica | GPT-2 Vanilla | GPT-2 RMSNorm | Diferença |
| --- | --- | --- | --- |
| **Parâmetros Totais** | 11.414.016 | 11.411.712 | -2.304 |
| **Parâmetros Ativos por Token** | 11.414.016 | 11.411.712 | -2.304 |
| **Loss Final (Validação Completa)** | **5,2264** | 5,2322 | +0,0058 |
| **Perplexidade (Validação Completa)** | **186,12** | 187,21 | +1,09 |
| **Bits per Byte — BPB (Validação)** | **1,4753** | 1,4771 | +0,0018 |
| **Throughput Médio (tokens/s)** | `[preencher via log_vanilla.csv]` | `[preencher via log_rmsnorm.csv]` | — |
| **Memória de Pico VRAM (MB)** | `[preencher via log_vanilla.csv]` | `[preencher via log_rmsnorm.csv]` | — |
| **Tempo Total de Parede** | `[preencher via log_vanilla.csv]` | `[preencher via log_rmsnorm.csv]` | — |
| **Bits per Byte — BPB (Teste Final)** | *A calcular pós-prazo* | *A calcular pós-prazo* | — |

---

## Amostras Geradas nos 3 Prompts Fixos (`temp=0.8`, `top_p=0.9`, `seed=123`)

* **Prompt 1:** `"Nos últimos anos,"`
* **Vanilla:** Nos últimos anos, a Paraíba e o que se encontrarem no Brasil. Assim, se coloca uma identidade de pessoas, mas também que se reproduzê-se nesse trabalho por sua história em grande maioria. Isso está relacionada ao mesmo problema, é, pois as demandas,
* **RMSNorm:** Nos últimos anos, a Paraíba e o que se encontrarem no Brasil é importante para se coloca para o tempo de pesquisa, como objeto de trabalho se faz necessário conhecer o desenvolvimento humano e em relação aos professores, a representação do solo, quando se buscar, pois, a


* **Prompt 2:** `"Este trabalho tem como objetivo"`
* **Vanilla:** Este trabalho tem como objetivo a interação entre o desenvolvimento do assunto. Na escolha das considerações finais, segundo capítulo é apresentada a gestão de rede, o controle da maioria das dificuldades em três capítulos. E, a partir das condições de problema, é a disposição da análise,
* **RMSNorm:** Este trabalho tem como objetivo a interação entre o desenvolvimento do assunto. Na escolha das considerações finais, segundo capítulo é apresentada a gestão de rede, o controle da maioria dos direitos em três capítulos. E, a partir das condições de problema, é a disposição da análise,


* **Prompt 3:** `"No contexto brasileiro,"`
* **Vanilla:** No contexto brasileiro, a interação da Educação Infantil, e dos alunos com a escolha das mulheres no âmbito escolar e a pesquisa, como objeto de trabalho se faz da Educação Básica, em três capítulos. A EVA, a leitura é uma pesquisa, que, a
* **RMSNorm:** No contexto brasileiro, a interação da Educação Infantil, e dos alunos com a escolha das mulheres no setor de escrita. ADanidam-se o que o trabalho é realizada e em grande estudo. Por fim, por apresentar uma abordagem qualitativa e análise,



```

```