![AI Foundations](https://raw.githubusercontent.com/NataliaDeLimaBatista/ai-foundations/main/signal.svg)

# ⚡ Understanding Attention and Transformers
# Compreendendo Atenção e Transformers

[🏠 Home](https://github.com/NataliaDeLimaBatista/ai-foundations/wiki) · [💻 Repository](https://github.com/NataliaDeLimaBatista/ai-foundations)

> How does an AI model decide which information matters?
>
> Como um modelo de IA determina quais informações são relevantes?

<div align="center">

| Information | Details |
|---|---|
| 🎯 Level | Beginner – Intermediate |
| ⏱️ Estimated time | 20–30 minutes |
| 🐍 Language | Python |
| 📚 Prerequisites | Basic algebra and weighted averages |
| 🌎 Languages | English and Portuguese |

</div>

---

## 01. Intuition | Intuição

### 🇺🇸 English

Consider the following sentence:

> The animal didn't cross the street because it was too tired.

What does "it" refer to?

Humans can infer that the animal was tired. A language model needs to represent relationships between tokens to process this kind of contextual information.

Attention allows a model to combine information from different positions in a sequence, assigning different weights according to their learned representations.

### 🇧🇷 Português

Considere a seguinte frase:

> O animal não atravessou a rua porque ele estava muito cansado.

A quem se refere a palavra "ele"?

Nós conseguimos inferir que o animal estava cansado. Um modelo de linguagem precisa representar relações entre os tokens para processar esse tipo de informação contextual.

O mecanismo de atenção permite que o modelo combine informações de diferentes posições de uma sequência, atribuindo pesos de acordo com suas representações aprendidas.

---

## 02. Query, Key and Value | Consulta, Chave e Valor

Imagine searching for a book in a library.

Imagine procurar um livro em uma biblioteca.

<div align="center">

| Component | English | Português |
|---|---|---|
| 🔍 Query (Q) | What am I looking for? | O que estou procurando? |
| 🔑 Key (K) | What information can I match? | Com quais informações posso comparar? |
| 📖 Value (V) | What information can I retrieve? | Que informação posso recuperar? |

</div>

In self-attention, these components are generally learned linear projections of the same sequence of token representations.

Na autoatenção, esses componentes são geralmente projeções lineares aprendidas da mesma sequência de representações dos tokens.

$$
Q = XW_Q
$$

$$
K = XW_K
$$

$$
V = XW_V
$$

Where:

- $X$ represents the input representations.
- $W_Q$, $W_K$ and $W_V$ are trainable weight matrices.

Onde:

- $X$ representa as representações de entrada.
- $W_Q$, $W_K$ e $W_V$ são matrizes de pesos treináveis.

---

## 03. Mathematical Foundations | Fundamentos Matemáticos

### Scaled Dot-Product Attention

The scaled dot-product attention mechanism is defined as:

O mecanismo de atenção por produto escalar escalonado é definido como:

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

<div align="center">

| Symbol | Meaning | Significado |
|---|---|---|
| $Q$ | Queries | Consultas |
| $K$ | Keys | Chaves |
| $V$ | Values | Valores |
| $K^T$ | Transposed key matrix | Matriz de chaves transposta |
| $d_k$ | Key dimension | Dimensão das chaves |
| Softmax | Normalization into weights | Normalização em pesos |

</div>

### 🇺🇸 How does it work?

1. Compare queries and keys using dot products.
2. Scale the resulting scores.
3. Apply any required attention mask.
4. Normalize the scores using softmax.
5. Compute a weighted combination of values.

### 🇧🇷 Como funciona?

1. Compare consultas e chaves utilizando produtos escalares.
2. Escalone os escores resultantes.
3. Aplique a máscara de atenção quando necessária.
4. Normalize os escores utilizando softmax.
5. Calcule uma combinação ponderada dos valores.

### Why do we divide by the square root?

### Por que dividimos pela raiz quadrada?

As the dimensionality of keys and queries increases, dot products can become large in magnitude. Scaling helps prevent softmax saturation and supports more stable gradients during training.

Conforme a dimensionalidade das chaves e consultas aumenta, os produtos escalares podem atingir magnitudes elevadas. O escalonamento ajuda a evitar a saturação da softmax e favorece gradientes mais estáveis durante o treinamento.

### The Softmax Function | A função Softmax

$$
\mathrm{softmax}(z_i)=\frac{e^{z_i}}{\sum_{j=1}^{n}e^{z_j}}
$$

Softmax transforms a vector of scores into nonnegative weights that sum to one.

A softmax transforma um vetor de escores em pesos não negativos cuja soma é igual a um.

$$
\sum_{i=1}^{n}\mathrm{softmax}(z_i)=1
$$

---

## 04. Causal Attention | Atenção Causal

### 🇺🇸 English

During autoregressive language model training, the model must not access future tokens when predicting the next token.

A causal mask prevents this information leakage within the attention mechanism.

### 🇧🇷 Português

Durante o treinamento de um modelo de linguagem autorregressivo, o modelo não deve acessar tokens futuros ao prever o próximo token.

Uma máscara causal impede esse vazamento de informação dentro do mecanismo de atenção.

<div align="center">

### Causal mask · Máscara causal

**A**　 ▸　 **bolsa**　 ▸　 **caiu**  
*The stock market fell*

| Query ↓ / Key → | A | bolsa | caiu |
|:---|:---:|:---:|:---:|
| A | 🟦 ✓ | ⬛ × | ⬛ × |
| **bolsa** | 🟦 ✓ | 🟦 ✓ | ⬛ × |
| caiu | 🟦 ✓ | 🟦 ✓ | 🟦 ✓ |

🟦 ✓ Allowed · Permitido　 ⬛ × Masked · Bloqueado

**Focus on row 2 · Observe a linha 2**

At **bolsa**, attention can use **A** and **bolsa**. The weight of **caiu** is zero.  
Na posição **bolsa**, a atenção pode usar **A** e **bolsa**. O peso de **caiu** é zero.

</div>

The mathematical formulation becomes:

A formulação matemática passa a ser:

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V
$$

The mask $M$ contains zero for permitted positions and negative infinity for blocked positions.

A máscara $M$ contém zero para posições permitidas e infinito negativo para posições bloqueadas.

$$
M=
\begin{bmatrix}
0 & -\infty & -\infty \\
0 & 0 & -\infty \\
0 & 0 & 0
\end{bmatrix}
$$

Because:

$$
e^{-\infty}=0
$$

Blocked positions receive zero attention weight after softmax.

As posições bloqueadas recebem peso de atenção igual a zero após a aplicação da softmax.

---

## 05. Numerical Example | Exemplo Numérico

Consider the following illustrative values at the position of "bolsa".

Considere os seguintes valores didáticos na posição de "bolsa".

<div align="center">

| Token | Score | Exponential | Value |
|---|---:|---:|---:|
| A | 0 | 1 | 2 |
| bolsa | ln(2) | 2 | 8 |
| caiu | 0 | 1 | 26 |

</div>

### Step 1 — Full Attention
### Etapa 1 — Atenção completa

Calculate the attention weights.

Calcule os pesos de atenção.

$$
\alpha_1=\frac{1}{4}=0.25
$$

$$
\alpha_2=\frac{2}{4}=0.50
$$

$$
\alpha_3=\frac{1}{4}=0.25
$$

Now calculate the weighted sum.

Agora calcule a soma ponderada.

$$
y=(0.25)(2)+(0.50)(8)+(0.25)(26)
$$

$$
y=11
$$

### Step 2 — Causal Attention
### Etapa 2 — Atenção causal

The future position is excluded before normalization.

A posição futura é excluída antes da normalização.

$$
\alpha_1=\frac{1}{3}
$$

$$
\alpha_2=\frac{2}{3}
$$

$$
\alpha_3=0
$$

The resulting output is:

A saída resultante é:

$$
y=\frac{1(2)+2(8)}{1+2}=6
$$

### Step 3 — What happens if we change the future?
### Etapa 3 — O que acontece se alterarmos o futuro?

<div align="center">

| Future value | Full Attention | Causal Attention |
|---:|---:|---:|
| 26 | 11 | 6 |
| -30 | -3 | 6 |

</div>

**The causal output remains unchanged.**

**A saída causal permanece inalterada.**

This example uses synthetic scalar values for educational purposes. The scores are held fixed to isolate the effect of changing the future value.

Este exemplo utiliza valores escalares sintéticos para fins educacionais. Os escores são mantidos constantes para isolar o efeito da alteração do valor futuro.

---

## 06. Python Implementation | Implementação em Python

The following example requires only the Python standard library.

O exemplo abaixo requer apenas a biblioteca padrão do Python.

```python
from math import exp, log


def attention(scores, values):
    if not scores or len(scores) != len(values):
        raise ValueError("Expected one value per score")

    peak = max(scores)

    weights = [
        exp(score - peak)
        for score in scores
    ]

    return sum(
        w * v for w, v in zip(weights, values)
    ) / sum(weights)


scores = [0, log(2), 0]

for last in (26, -30):

    values = [2, 8, last]

    full = attention(scores, values)

    causal = attention(
        scores[:2],
        values[:2]
    )

    print("Full:", full)
    print("Causal:", causal)
```

### Expected output | Resultado esperado

```text
Full: 11.0
Causal: 6.0
Full: -3.0
Causal: 6.0
```

### Implementation notes | Observações

🇺🇸 Subtracting the maximum score before exponentiation improves numerical stability without changing the mathematical softmax result.

🇧🇷 Subtrair o maior escore antes da exponenciação melhora a estabilidade numérica sem alterar o resultado matemático da softmax.

🇺🇸 Slicing the arrays in this simplified example reproduces causal masking for the second position.

🇧🇷 O recorte dos vetores neste exemplo simplificado reproduz a máscara causal para a segunda posição.

---

## 07. From Attention to Transformers | Da Atenção aos Transformers

### 🇺🇸 English

Attention is one of the fundamental components of the Transformer architecture introduced by Vaswani et al. in 2017.

A Transformer combines multiple computational components to process sequences and learn contextual representations.

### 🇧🇷 Português

A atenção é um dos componentes fundamentais da arquitetura Transformer apresentada por Vaswani e colaboradores em 2017.

Um Transformer combina diferentes componentes computacionais para processar sequências e aprender representações contextuais.

### Architecture Components | Componentes da Arquitetura

<div align="center">

| Component | Function | Função |
|---|---|---|
| Tokenization | Divides text into units | Divide o texto em unidades |
| Embeddings | Represents tokens as vectors | Representa tokens como vetores |
| Positional Information | Represents sequence order | Representa a ordem da sequência |
| Multi-Head Attention | Learns multiple attention patterns | Aprende diferentes padrões de atenção |
| Feed-Forward Network | Transforms representations | Transforma representações |
| Residual Connections | Preserves information flow | Favorece o fluxo de informação |
| Layer Normalization | Normalizes activations | Normaliza ativações |

</div>

<h3 align="center">Decoder · Arquitetura simplificada</h3>

<div align="center">

```mermaid
flowchart TB
    A(["Input tokens · Tokens de entrada"]) --> B["Token embeddings + position<br/>Vetores dos tokens + posição"]
    subgraph D["01　/　Decoder block · Bloco decodificador"]
      C["Masked self-attention<br/>Autoatenção causal com múltiplas cabeças"] --> E["Add + LayerNorm<br/>Soma + normalização"]
      E --> F["Feed-forward network<br/>Rede feed-forward"]
      F --> G["Add + LayerNorm<br/>Soma + normalização"]
      E -. residual .-> G
    end
    B --> C
    B -. residual .-> E
    G --> H["Output projection<br/>Projeção de saída"]
    H --> I["Softmax"]
    I --> J(["Next-token probabilities<br/>Probabilidades do próximo token"])
    classDef io fill:#102939,stroke:#60eaff,color:#dbfbff,stroke-width:2px
    classDef main fill:#311932,stroke:#ff78bd,color:#fff0fa,stroke-width:2px
    classDef norm fill:#241e40,stroke:#ae9bf8,color:#f5efff
    style D fill:#100e22,stroke:#8072b5,color:#f6f3ff
    class A,B,H,I,J io
    class C,F main
    class E,G norm
```

**Dotted arrows · Setas pontilhadas**  
Each shortcut adds the input back before normalization.  
Cada atalho soma a entrada à saída da operação antes da normalização.

</div>

This diagram illustrates a simplified decoder-only architecture with one post-normalization block. Modern architectures may use different normalization strategies and multiple stacked layers.

Este diagrama ilustra uma arquitetura simplificada do tipo decoder-only com um bloco de pós-normalização. Arquiteturas modernas podem utilizar diferentes estratégias de normalização e múltiplas camadas empilhadas.

---

## 08. Interactive Laboratory | Laboratório Interativo

Try changing the values yourself.

Experimente modificar os valores.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NataliaDeLimaBatista/ai-foundations/blob/main/notebooks/attention.ipynb)

- [🐍 Python Source Code](https://github.com/NataliaDeLimaBatista/ai-foundations/blob/main/examples/attention.py)
- [📓 Interactive Notebook](https://github.com/NataliaDeLimaBatista/ai-foundations/blob/main/notebooks/attention.ipynb)
- [🇺🇸 Exercise and Solution](https://github.com/NataliaDeLimaBatista/ai-foundations/blob/main/exercise.md)
- [🇧🇷 Exercício e Solução](https://github.com/NataliaDeLimaBatista/ai-foundations/blob/main/exercise.pt-BR.md)

### 🧪 Challenge | Desafio

Change the scores to:

Altere os escores para:

```python
scores = [0, 0, 0]
values = [2, 8, 26]
```

Before running the code, calculate both outputs manually.

Antes de executar o código, calcule manualmente as duas saídas.

<details>
<summary>🔍 Show solution | Mostrar solução</summary>

### Full Attention

All three positions receive equal weights.

As três posições recebem pesos iguais.

$$
y=\frac{2+8+26}{3}=12
$$

### Causal Attention

Only the first two positions are accessible.

Apenas as duas primeiras posições estão acessíveis.

$$
y=\frac{2+8}{2}=5
$$

</details>

---

## 09. Critical Thinking | Pensamento Crítico

### 🇺🇸 Questions

- Does a higher attention weight always mean greater importance?
- Why do we divide by the square root of the key dimension?
- What would happen without a causal mask?
- Can attention weights fully explain a model's decisions?
- How could information leakage affect a financial forecasting model?

### 🇧🇷 Perguntas

- Um peso de atenção maior significa sempre maior importância?
- Por que dividimos pela raiz quadrada da dimensão das chaves?
- O que aconteceria sem uma máscara causal?
- Os pesos de atenção explicam completamente as decisões de um modelo?
- Como o vazamento de informações poderia afetar um modelo de previsão financeira?

### Research perspective | Perspectiva científica

Attention weights alone should not automatically be interpreted as causal explanations of model behavior.

Their interpretation depends on the architecture, the task, the value representations and the evaluation methodology.

Os pesos de atenção, isoladamente, não devem ser interpretados automaticamente como explicações causais do comportamento de um modelo.

Sua interpretação depende da arquitetura, da tarefa, das representações dos valores e da metodologia de avaliação.

---

## 10. Real-World Applications | Aplicações Práticas

<div align="center">

| Domain | Application | Aplicação |
|---|---|---|
| 💬 NLP | Language modeling | Modelagem de linguagem |
| 🌎 Translation | Machine translation | Tradução automática |
| 📈 Finance | Financial text analysis | Análise de textos financeiros |
| 🖼️ Computer Vision | Image classification | Classificação de imagens |
| 🎵 Audio | Speech recognition | Reconhecimento de fala |
| 💻 Programming | Code generation | Geração de código |

</div>

Different applications may use different attention mechanisms. Causal masking is particularly relevant when future information must remain inaccessible.

Diferentes aplicações podem utilizar diferentes mecanismos de atenção. A máscara causal é especialmente relevante quando informações futuras devem permanecer inacessíveis.

---

## 11. Scientific References | Referências Científicas

### 📄 Research Papers

**01. Attention Is All You Need**

Vaswani et al. (2017).

The original Transformer architecture.

Artigo original da arquitetura Transformer.

[Read paper](https://arxiv.org/abs/1706.03762)

---

**02. Attention is not Explanation**

Jain & Wallace (2019).

A critical investigation of attention as an explanation mechanism.

Uma investigação crítica sobre a atenção como mecanismo de explicação.

[Read paper](https://aclanthology.org/N19-1357/)

---

**03. Attention is not not Explanation**

Wiegreffe & Pinter (2019).

A complementary perspective on the interpretability debate.

Uma perspectiva complementar sobre o debate da interpretabilidade.

[Read paper](https://aclanthology.org/D19-1002/)

### 🎬 Visual Learning

- [3Blue1Brown — Transformers](https://www.youtube.com/watch?v=wjZofJX0v4M)
- [3Blue1Brown — Attention in Transformers](https://www.youtube.com/watch?v=eMlx5fFNoYc)

### 📚 Additional Reading

- [Dive into Deep Learning](https://d2l.ai/)
- [The Illustrated Transformer — Jay Alammar](https://jalammar.github.io/illustrated-transformer/)
- [Deep Learning — Goodfellow, Bengio & Courville](https://www.deeplearningbook.org/)

---

## 12. Learning Checklist | Checklist de Aprendizagem

After completing this module, you should be able to:

Após concluir este módulo, você deverá ser capaz de:

- [ ] Explain attention intuitively.
- [ ] Explain Query, Key and Value.
- [ ] Calculate softmax manually.
- [ ] Understand scaled dot-product attention.
- [ ] Explain causal masking.
- [ ] Identify potential information leakage.
- [ ] Implement a simplified attention mechanism in Python.
- [ ] Recognize the limitations of attention-based explanations.

---

## 💭 Final Reflection | Reflexão Final

> Understanding an algorithm also means understanding its assumptions, limitations and the information it is allowed to access.
>
> Compreender um algoritmo também significa compreender suas premissas, limitações e as informações às quais ele pode ter acesso.

---

## 🤝 Questions and Contributions

Found an error? Have a suggestion? Would you like to discuss a concept?

Encontrou um erro? Tem uma sugestão? Gostaria de discutir algum conceito?

[💡 Open an Issue](https://github.com/NataliaDeLimaBatista/ai-foundations/issues/new)

---

[🏠 Return to Home](https://github.com/NataliaDeLimaBatista/ai-foundations/wiki) · [💻 Repository](https://github.com/NataliaDeLimaBatista/ai-foundations)

<div align="center">

**🌸 Natália De Lima Batista**

Artificial Intelligence · Fudan University · Shanghai

`LEARN` · `QUESTION` · `EXPERIMENT` · `SHARE`

</div>
