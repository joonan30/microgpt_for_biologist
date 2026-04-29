# microGPT 한글 튜토리얼

## 이름, DNA 서열, 오믹스 문자열로 이해하는 작은 GPT

이 노트북의 목표는 대학생 수준에서 GPT의 핵심 흐름을 직접 만져보는 것입니다. 이미 ChatGPT, Claude, Codex 같은 강력한 모델을 쓰고 있다면 microGPT는 실용 도구라기보다 투명한 학습 모형에 가깝습니다.

오늘 볼 핵심 문장:

> GPT는 주어진 문맥을 보고 다음 토큰의 확률분포를 예측하도록 학습한다.

이 노트북에서는 세 가지 데이터를 사용합니다.

1. 이름 데이터: `emma`, `olivia` 같은 이름을 보고 새 이름을 생성합니다.
2. 생물학 데이터: A/C/G/T DNA 문자열을 보고 DNA처럼 보이는 문자열을 생성합니다.
3. 오믹스 데이터: 세포 타입과 marker gene signature 문자열을 보고 비슷한 형식의 문자열을 생성합니다.

주의: 생물학/오믹스 예시는 교육용 장난감 데이터입니다. 실제 유전자 기능 예측, 질병 해석, differential expression 분석, pathway 분석을 대체하지 않습니다.

## 0. Colab 런타임 준비

아래 셀은 PyTorch를 사용합니다. Karpathy의 원본 microGPT는 순수 Python으로 autograd까지 직접 구현하지만, 수업 실습에서는 너무 느릴 수 있습니다. 여기서는 같은 개념을 더 빠르게 실험하기 위해 작은 PyTorch GPT를 사용합니다.

원본 microGPT와 같은 점:

1. 문자 단위 토큰화
2. 다음 토큰 예측
3. embedding, attention, MLP, residual 구조
4. loss를 줄이는 방향으로 학습
5. temperature로 생성 다양성 조절

원본 microGPT와 다른 점:

1. autograd는 PyTorch가 담당합니다.
2. 여러 위치를 한 번에 계산해서 더 빠릅니다.
3. 교육용으로 prompt 기반 생성 함수를 추가했습니다.

```python
import math
import random
import urllib.request
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(42)
torch.manual_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
```

## 1. 데이터는 문서들의 목록입니다

LLM 학습의 시작은 텍스트입니다. 아주 큰 모델은 웹 문서, 책, 코드, 논문 등 엄청난 양의 문서를 봅니다. 여기서는 훨씬 작은 문서 목록을 사용합니다.

이름 예시에서 한 문서는 이름 하나입니다.

```text
emma
olivia
ava
```

DNA 예시에서 한 문서는 DNA 서열 하나입니다.

```text
ATGCGT...
```

오믹스 예시에서 한 문서는 세포 타입과 marker gene을 적은 짧은 signature 문자열입니다.

```text
B_CELL: markers=MS4A1 CD79A CD74; pathway=BCR_SIGNALING; condition=stimulated
```

```python
def load_name_docs(limit=8000):
    # Download Karpathy makemore names, with a small offline fallback.
    url = "https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt"
    fallback = '''
emma
olivia
ava
isabella
sophia
charlotte
mia
amelia
harper
evelyn
abigail
emily
ella
elizabeth
camila
luna
sofia
avery
mila
aria
scarlett
penelope
layla
chloe
victoria
madison
eleanor
grace
nora
riley
zoey
hannah
hazel
lily
ellie
violet
lillian
zoe
stella
aurora
natalie
emilia
everly
leah
aubrey
willow
addison
lucy
audrey
bella
nova
brooklyn
paisley
savannah
claire
skylar
isla
genesis
naomi
elena
caroline
eliana
anna
maya
valentina
ruby
kennedy
ivy
ariana
aaliyah
cora
madelyn
alice
kinsley
hailey
gabriella
allison
gianna
serenity
samantha
sarah
autumn
quinn
eva
piper
sophie
sadie
delilah
josephine
nevaeh
adeline
arya
emery
lydia
clara
vivian
madeline
peyton
julia
rylee
'''.strip().splitlines()
    try:
        text = urllib.request.urlopen(url, timeout=10).read().decode("utf-8")
        docs = [line.strip() for line in text.splitlines() if line.strip()]
    except Exception as e:
        print("download failed; using fallback names:", repr(e))
        docs = fallback
    random.shuffle(docs)
    return docs[:limit]


def make_dna_docs(n=4000, length=80):
    # Synthetic DNA-like sequences with a few recurring motifs.
    bases = "ACGT"
    motifs = ["TATAAA", "ATG", "CGCG", "AATAAA", "GATTACA", "TTGACA", "TGGCCA"]
    docs = []
    for _ in range(n):
        seq = [random.choice(bases) for _ in range(length)]
        for motif in random.sample(motifs, k=random.randint(1, 3)):
            pos = random.randrange(0, length - len(motif) + 1)
            seq[pos:pos + len(motif)] = list(motif)
        docs.append("".join(seq))
    return docs


def make_omics_docs(n=2500):
    # Toy single-cell style gene signature strings.
    profiles = {
        "B_CELL": ["MS4A1", "CD79A", "CD74", "HLA-DRA", "BANK1", "CD37", "CD19"],
        "T_CELL": ["CD3D", "CD3E", "IL7R", "TRAC", "CCR7", "LTB", "CD2"],
        "NK_CELL": ["NKG7", "GNLY", "PRF1", "GZMB", "KLRD1", "FCGR3A", "KLRF1"],
        "MONOCYTE": ["LYZ", "S100A8", "S100A9", "FCN1", "LGALS3", "CTSS", "LST1"],
        "MACROPHAGE": ["C1QA", "C1QB", "APOE", "MRC1", "CD68", "MSR1", "MARCO"],
        "EPITHELIAL": ["EPCAM", "KRT8", "KRT18", "KRT19", "MUC1", "CLDN4", "KRT7"],
        "ENDOTHELIAL": ["PECAM1", "VWF", "KDR", "FLT1", "ENG", "ESAM", "CDH5"],
        "FIBROBLAST": ["COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA", "COL3A1", "THY1"],
    }
    pathways = {
        "B_CELL": ["BCR_SIGNALING", "ANTIGEN_PRESENTATION", "INTERFERON_RESPONSE"],
        "T_CELL": ["TCR_SIGNALING", "CYTOKINE_RESPONSE", "MEMORY_DIFFERENTIATION"],
        "NK_CELL": ["CYTOTOXICITY", "INTERFERON_RESPONSE", "STRESS_RESPONSE"],
        "MONOCYTE": ["INNATE_IMMUNITY", "INFLAMMATION", "PHAGOCYTOSIS"],
        "MACROPHAGE": ["PHAGOCYTOSIS", "COMPLEMENT", "TISSUE_REMODELING"],
        "EPITHELIAL": ["BARRIER_FUNCTION", "SECRETORY_PROGRAM", "STRESS_RESPONSE"],
        "ENDOTHELIAL": ["ANGIOGENESIS", "VESSEL_STABILITY", "HYPOXIA_RESPONSE"],
        "FIBROBLAST": ["ECM_REMODELING", "WOUND_HEALING", "TGF_BETA_SIGNALING"],
    }
    conditions = ["healthy", "stimulated", "inflammatory", "tumor_microenvironment"]
    docs = []
    for _ in range(n):
        cell = random.choice(list(profiles))
        markers = random.sample(profiles[cell], k=random.randint(3, 5))
        pathway = random.choice(pathways[cell])
        condition = random.choice(conditions)
        doc = f"{cell}: markers={' '.join(markers)}; pathway={pathway}; condition={condition}"
        docs.append(doc)
    return docs


def preview(docs, n=5):
    for doc in docs[:n]:
        print(doc)
```

## 2. 토큰화: 글자를 숫자로 바꾸기

신경망은 문자를 직접 이해하지 않습니다. 문자를 숫자 id로 바꾼 뒤 그 숫자를 embedding vector로 바꿔서 계산합니다.

이 노트북에서는 가장 단순한 문자 단위 tokenizer를 씁니다.

```text
emma
e -> 5
m -> 13
a -> 1
```

실제 ChatGPT류 모델은 보통 문자 하나가 아니라 subword token을 사용합니다. 예를 들어 `biology`가 `bio`, `logy` 같은 조각으로 나뉠 수 있습니다.

```python
class CharTokenizer:
    def __init__(self, docs):
        self.text = "\n".join(docs) + "\n"
        self.chars = sorted(set(self.text))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(self.chars)

    def encode(self, s):
        return [self.stoi[ch] for ch in s if ch in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[int(i)] for i in ids)


name_docs = load_name_docs(limit=3000)
tok = CharTokenizer(name_docs)

print("문서 수:", len(name_docs))
print("vocab size:", tok.vocab_size)
print("vocab:", "".join(tok.chars).replace("\n", "\\n"))
print("예시:", name_docs[0], "->", tok.encode(name_docs[0]))
```

## 3. 학습 목표: 다음 글자 맞히기

모델은 문자열 일부를 보고 다음 글자를 맞히는 훈련을 합니다.

예를 들어 이름 `emma`는 다음과 같은 문제들로 바뀝니다.

```text
입력 e      -> 정답 m
입력 em     -> 정답 m
입력 emm    -> 정답 a
입력 emma   -> 정답 줄바꿈, 즉 문서 끝
```

이 훈련을 수천 번 반복하면 모델은 "이름처럼 보이는 문자열"의 통계적 패턴을 배웁니다.

```python
def get_batch(data, block_size, batch_size):
    starts = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)
```

## 4. 아주 작은 GPT 만들기

아래 모델은 transformer decoder의 핵심 부품만 담고 있습니다.

1. token embedding: 글자 id를 vector로 바꿉니다.
2. position embedding: 글자가 몇 번째 위치에 있는지 알려줍니다.
3. causal self-attention: 현재 위치가 과거 위치들을 참고합니다.
4. MLP: 각 위치에서 정보를 가공합니다.
5. residual connection: 학습이 안정적으로 되도록 입력을 더해줍니다.
6. language modeling head: 다음 글자 후보마다 점수(logit)를 냅니다.

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, block_size=64, n_embd=64, n_head=4, n_layer=2, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_embedding(idx)
        pos = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss
```

## 5. 학습과 생성 함수

`train_on_docs`는 문서 목록을 받아 작은 GPT를 학습합니다.

`sample`은 prompt를 넣고 다음 글자를 하나씩 샘플링합니다. 여기서 `temperature`가 중요합니다.

1. 낮은 temperature: 흔하고 안전한 선택을 더 자주 합니다.
2. 높은 temperature: 드문 선택도 더 자주 해서 다양하지만 이상해질 수 있습니다.

```python
def train_on_docs(
    docs,
    steps=500,
    block_size=64,
    batch_size=64,
    n_embd=64,
    n_head=4,
    n_layer=2,
    lr=3e-3,
    dropout=0.1,
):
    tok = CharTokenizer(docs)
    data = torch.tensor(tok.encode(tok.text), dtype=torch.long)
    split = int(0.9 * len(data))
    train_data = data[:split]
    val_data = data[split:]

    model = TinyGPT(
        vocab_size=tok.vocab_size,
        block_size=block_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for step in range(1, steps + 1):
        model.train()
        xb, yb = get_batch(train_data, block_size, batch_size)
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % max(1, steps // 5) == 0:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch(val_data, block_size, batch_size)
                _, val_loss = model(vx, vy)
            print(f"step {step:4d}/{steps} | train loss {loss.item():.3f} | val loss {val_loss.item():.3f}")

    return model, tok


@torch.no_grad()
def sample(model, tok, prompt="", max_new_tokens=120, temperature=0.8):
    model.eval()
    seed = prompt if prompt else "\n"
    idx = torch.tensor([tok.encode(seed)], dtype=torch.long, device=device)
    if idx.numel() == 0:
        idx = torch.tensor([[tok.stoi["\n"]]], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
        if tok.itos[int(next_id.item())] == "\n":
            break
    return tok.decode(idx[0].tolist()).strip()
```

## 6. 실험 A: 이름 생성

먼저 가장 직관적인 이름 데이터로 시작합니다.

관찰할 점:

1. 학습 전에는 이름처럼 보이는 문자열을 만들 수 없습니다.
2. 학습 후에는 모음과 자음의 배치, 이름의 길이, 끝나는 패턴을 어느 정도 배웁니다.
3. 생성된 이름은 데이터베이스에서 복사한 것이 아니라 확률적으로 새로 샘플링한 결과입니다.

```python
name_docs = load_name_docs(limit=8000)
preview(name_docs)

name_model, name_tok = train_on_docs(
    name_docs,
    steps=500,
    block_size=32,
    batch_size=64,
    n_embd=64,
    n_head=4,
    n_layer=2,
)

print("\n생성된 이름:")
for temp in [0.4, 0.8, 1.2]:
    print(f"\ntemperature={temp}")
    for _ in range(8):
        print(" ", sample(name_model, name_tok, temperature=temp, max_new_tokens=24))
```

### 토의 질문

1. temperature가 낮을 때와 높을 때 생성 결과는 어떻게 달라지나요?
2. 이름처럼 보인다는 것은 모델이 무엇을 배웠다는 뜻일까요?
3. 모델이 실제 사람 이름의 의미를 이해했다고 말할 수 있을까요?

## 7. 실험 B: 생물학 예시, DNA 서열

이번에는 A/C/G/T 네 글자로 된 DNA-like sequence를 사용합니다. 일부 motif를 인위적으로 섞어 넣었기 때문에 모델은 특정 짧은 패턴이 자주 나온다는 사실을 배울 수 있습니다.

중요한 제한:

1. 이 데이터는 합성 데이터입니다.
2. 생성된 서열은 실제 promoter, enhancer, coding sequence라는 보장이 없습니다.
3. 이 실험의 목적은 생물학적 결론이 아니라 "토큰 예측"의 구조를 보여주는 것입니다.

```python
dna_docs = make_dna_docs(n=4000, length=80)
preview(dna_docs)

dna_model, dna_tok = train_on_docs(
    dna_docs,
    steps=500,
    block_size=64,
    batch_size=64,
    n_embd=64,
    n_head=4,
    n_layer=2,
)

print("\nDNA-like 생성:")
for prompt in ["ATG", "TATAAA", "CG"]:
    print(f"\nprompt={prompt!r}")
    for _ in range(5):
        print(" ", sample(dna_model, dna_tok, prompt=prompt, temperature=0.8, max_new_tokens=90))
```

### 생물학 수업에서 강조할 포인트

DNA 서열도 텍스트처럼 볼 수 있습니다. 문자들이 순서를 갖고 있고, 위치에 따라 패턴이 생기기 때문입니다. 하지만 생물학적 의미는 훨씬 더 복잡합니다.

실제 연구에서는 다음 정보가 추가로 필요합니다.

1. 종과 genome build
2. 유전자 위치와 annotation
3. coding/non-coding 여부
4. 보존성, chromatin accessibility, TF binding evidence
5. 실험적 검증

따라서 이 모델은 "DNA처럼 보이는 문자열"을 만들 뿐, "기능성 DNA"를 설계한 것은 아닙니다.

## 8. 실험 C: 오믹스 예시, gene signature 문자열

오믹스 데이터는 보통 행렬입니다.

```text
cell x gene expression matrix
sample x protein abundance matrix
sample x metabolite abundance matrix
```

하지만 교육용으로는 먼저 해석된 문자열을 만들어볼 수 있습니다. 예를 들어 single-cell RNA-seq에서 cell type별 marker gene과 pathway label을 짧은 문서로 적습니다.

```text
B_CELL: markers=MS4A1 CD79A CD74; pathway=BCR_SIGNALING; condition=stimulated
```

모델은 이 문자열의 형식을 학습합니다. 세포 타입 다음에는 어떤 marker가 자주 나오고, pathway와 condition은 어떤 문법으로 이어지는지 배웁니다.

```python
omics_docs = make_omics_docs(n=2500)
preview(omics_docs)

omics_model, omics_tok = train_on_docs(
    omics_docs,
    steps=600,
    block_size=96,
    batch_size=64,
    n_embd=80,
    n_head=4,
    n_layer=2,
)

print("\n오믹스 signature 생성:")
for prompt in ["B_CELL: ", "T_CELL: ", "MACROPHAGE: ", "EPITHELIAL: "]:
    print(f"\nprompt={prompt!r}")
    for _ in range(4):
        print(" ", sample(omics_model, omics_tok, prompt=prompt, temperature=0.7, max_new_tokens=120))
```

### 오믹스 수업에서 강조할 포인트

이 실험은 "오믹스 원자료 분석"이 아닙니다. 실제 오믹스 분석에서는 숫자 행렬과 통계 모델이 중요합니다.

하지만 이 장난감 예시는 다음 개념을 설명하기 좋습니다.

1. 모델은 데이터의 표현 형식에 크게 의존합니다.
2. gene symbol도 토큰의 일부가 될 수 있습니다.
3. 세포 타입, marker, pathway 사이의 공출현 패턴을 문자열 수준에서 흉내낼 수 있습니다.
4. 생성 결과가 그럴듯해 보여도 검증된 생물학적 지식은 아닙니다.

학생들에게 꼭 물어볼 질문:

1. `B_CELL` prompt 뒤에 B cell marker가 더 자주 나오나요?
2. 없는 gene symbol이나 깨진 token이 나오나요?
3. 이것을 실제 분석에 쓰려면 어떤 검증이 필요할까요?

## 9. 실험 과제

아래 과제를 하나씩 바꿔보세요.

### 과제 1. 학습 step 바꾸기

`steps=100`, `steps=500`, `steps=1500`으로 바꾸고 결과를 비교합니다.

예상:

1. step이 너무 작으면 무작위에 가깝습니다.
2. step이 늘면 데이터 형식을 더 잘 따라갑니다.
3. 너무 오래 학습하면 작은 데이터에서는 외워버릴 수 있습니다.

### 과제 2. temperature 바꾸기

`temperature=0.2`, `0.8`, `1.5`를 비교합니다.

예상:

1. 낮으면 반복적이고 안전합니다.
2. 높으면 다양하지만 깨질 수 있습니다.

### 과제 3. 데이터 표현 바꾸기

오믹스 문서를 아래처럼 바꿔보세요.

```text
CELL=B_CELL | GENE=MS4A1 | GENE=CD79A | PATHWAY=BCR_SIGNALING
```

표현 형식이 바뀌면 모델이 배우는 패턴도 바뀝니다.

### 과제 4. 단백질 서열로 바꾸기

아미노산 alphabet을 사용해 synthetic protein-like sequence를 만들 수 있습니다.

```text
MKTLLILAV...
```

이 경우 vocabulary가 A/C/G/T보다 커지고, 더 많은 데이터가 필요해질 수 있습니다.

## 10. ChatGPT와 무엇이 같고 무엇이 다른가

같은 점:

1. 다음 토큰을 예측하도록 학습합니다.
2. token embedding과 position 정보를 사용합니다.
3. attention으로 앞 문맥을 참고합니다.
4. loss를 줄이는 방향으로 파라미터를 업데이트합니다.
5. 생성할 때 확률분포에서 샘플링합니다.

다른 점:

1. 이 모델은 문자 단위이고 vocabulary가 작습니다.
2. 데이터가 매우 작습니다.
3. 모델 크기가 작습니다.
4. instruction following, RLHF, tool use, retrieval, safety system이 없습니다.
5. 실제 지식이나 추론 능력을 기대하면 안 됩니다.

그래도 이 작은 모델을 만져보면 큰 모델도 결국 "데이터, 토큰, 예측, loss, 업데이트, 샘플링"이라는 흐름 위에 있다는 감각을 얻을 수 있습니다.

## 11. 강의 마무리용 한 문장

microGPT는 작은 챗봇이 아닙니다. GPT의 내부 원리를 손으로 만질 수 있게 만든 투명한 모형입니다. 이름, DNA, 오믹스 문자열을 바꿔가며 실험하면 학생들은 "모델이 의미를 안다"보다 먼저 "모델이 데이터의 패턴을 확률적으로 배운다"는 사실을 체감할 수 있습니다.
