# Detector de SMS Spam com Rede Neural MLP

Classificador automático de mensagens SMS em português que identifica se uma mensagem é **NORMAL** (legítima) ou **SPAM** (indesejada, publicidade agressiva ou tentativa de golpe).

O sistema recebe o texto de uma mensagem, converte em um vetor numérico de 384 dimensões usando um modelo pré-treinado de *sentence embeddings*, e classifica esse vetor com uma rede neural do tipo MLP (Perceptron de Múltiplas Camadas). A saída é o rótulo previsto acompanhado da probabilidade estimada de a mensagem ser spam.

Trabalho final da disciplina de **Redes Neurais Artificiais**.

**Notebook no Google Colab:** https://colab.research.google.com/drive/1YRI1b72Jc3CGx6H2zeMNBnHplnraXlMM

---

## Integrantes

| Aluno | Matrícula | GitHub |
| --- | --- | --- |
| João Manoel da Silva Santos | 01695227 | [@NegativoPai](https://github.com/NegativoPai) |
| William Ângelo Ribeiro Santos | 01689685 | [@williamalcai](https://github.com/williamalcai) |
| Ivan Pedro Batista dos Santos | 01754726 | [@IvanDev404](https://github.com/IvanDev404) |
| Thallys Deryck Azevedo da Silva | 01717160 | [@Thallys013](https://github.com/Thallys013) |
| Edison Campos Cavalcante | 01704611 | [@EdisonC-Dev](https://github.com/EdisonC-Dev) |
| José Gustavo Tenório Guimarães | 01698878 | [@Gustavo9291](https://github.com/Gustavo9291) |

**Turma:** Sexto período, noturno

---

## Dados

**Conjunto:** [`bhoomee/SMS_Spam_Multilingual_Collection_Dataset`](https://huggingface.co/datasets/bhoomee/SMS_Spam_Multilingual_Collection_Dataset), disponível no Hugging Face.

É a versão multilíngue do **SMS Spam Collection**, conjunto clássico publicado no repositório UCI Machine Learning. Utilizamos a coluna `text_pt` (texto em português) e a coluna `labels` (rótulo).

| Característica | Valor |
| --- | --- |
| Mensagens no conjunto original | 5.572 |
| Mensagens após a limpeza | 5.147 |
| Duplicatas removidas | 425 |
| Classes | `ham` (normal) e `spam` |
| Distribuição original | 4.825 normais (86,59%) e 747 spam (13,41%) |
| Distribuição após limpeza | 4.507 normais e 640 spam |
| Comprimento das mensagens | de 2 a 743 caracteres, mediana de 65 |
| Divisão | 3.602 treino / 772 validação / 773 teste, estratificada |

### Problemas encontrados nos dados

- **425 mensagens duplicadas**, removidas antes da divisão em treino, validação e teste
- **Classes fortemente desbalanceadas**, com apenas 13% de spam, o que torna a acurácia uma métrica enganosa
- **Tradução automática**: as mensagens em português são traduções de textos originalmente em inglês, coletados no Reino Unido entre 2011 e 2012

Não foram encontrados valores ausentes, mensagens vazias nem mensagens idênticas com rótulos conflitantes.

---

## Ferramentas

| Ferramenta | Uso |
| --- | --- |
| Python 3 | linguagem do projeto |
| Google Colab | ambiente de execução |
| TensorFlow / Keras 2.21 | construção e treinamento da MLP |
| sentence-transformers | extração dos embeddings |
| scikit-learn | baselines, divisão dos dados e métricas |
| pandas e NumPy | manipulação dos dados |
| Hugging Face `datasets` | carregamento do conjunto |
| matplotlib e seaborn | gráficos e matriz de confusão |

**Modelo de embeddings:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, pré-treinado, multilíngue e usado como extrator congelado (não é retreinado).

---

## Etapas do projeto

1. **Carregamento do conjunto** a partir do Hugging Face
2. **Análise exploratória**: contagem por classe, valores ausentes, duplicatas e distribuição de comprimento
3. **Verificação de rótulos conflitantes** antes de remover duplicatas
4. **Limpeza e codificação**: remoção de duplicatas e vazios, padronização dos rótulos e codificação (`ham` = 0, `spam` = 1)
5. **Divisão estratificada** em 70% treino, 15% validação e 15% teste
6. **Extração de embeddings**, com normalização por amostra
7. **Treinamento de duas baselines**: Dummy (classe mais frequente) e Regressão Logística
8. **Construção da MLP** com pesos de classe balanceados
9. **Treinamento** com parada antecipada sobre a perda de validação
10. **Ajuste do limiar de decisão** no conjunto de validação
11. **Avaliação final** no conjunto de teste, usado uma única vez
12. **Comparação com as baselines** e análise de acertos, erros e limitações

### Arquitetura da rede

| Camada | Saída | Ativação | Parâmetros |
| --- | --- | --- | --- |
| Entrada | 384 | — | 0 |
| Densa 1 | 128 | ReLU | 49.280 |
| Dropout (30%) | 128 | — | 0 |
| Densa 2 | 64 | ReLU | 8.256 |
| Dropout (20%) | 64 | — | 0 |
| Saída | 1 | Sigmoide | 65 |

**Total:** 57.601 parâmetros treináveis.

**Configuração do treinamento:** função de perda Binary Cross-Entropy, otimizador Adam, lotes de 32, até 50 épocas com parada antecipada (paciência de 5) e pesos de classe balanceados (0,571 para NORMAL e 4,020 para SPAM).

### Como o vazamento de dados foi evitado

1. As duplicatas são removidas **antes** da divisão, para que a mesma mensagem nunca caia no treino e no teste
2. O modelo de embeddings é pré-treinado e permanece congelado, portanto não aprende nada do conjunto de teste
3. A normalização é feita por amostra, não a partir de estatísticas calculadas sobre o conjunto
4. O limiar de decisão é escolhido no conjunto de **validação**, nunca no de teste

---

## Resultados

Avaliação no conjunto de teste (773 mensagens, das quais 96 são spam). A métrica principal é o **F1-score da classe SPAM**, adequada a conjuntos desbalanceados.

| Modelo | F1 (SPAM) | Precisão | Recall | Acurácia | Spam que passou | Normal bloqueada |
| --- | --- | --- | --- | --- | --- | --- |
| **MLP (limiar 0,91)** | **0,9412** | 0,9670 | 0,9167 | 0,9858 | 8 | 3 |
| Regressão Logística | 0,9282 | 0,9882 | 0,8750 | 0,9832 | 12 | 1 |
| MLP (limiar 0,50) | 0,9200 | 0,8846 | 0,9583 | 0,9793 | 4 | 12 |
| Dummy (classe mais frequente) | 0,0000 | 0,0000 | 0,0000 | 0,8758 | 96 | 0 |

### Matriz de confusão da MLP final

|  | Previu NORMAL | Previu SPAM |
| --- | --- | --- |
| **Era NORMAL** | 674 | 3 |
| **Era SPAM** | 8 | 88 |

Foram 11 erros em 773 mensagens.

### Análise

A MLP superou a melhor baseline em **1,30 ponto percentual de F1**. O ponto importante, porém, é que **o ajuste do limiar foi decisivo, não a arquitetura**: com o limiar padrão de 0,50 a rede obtinha 0,9200 e perdia para a regressão logística. Os pesos de classe fizeram a rede acusar spam em excesso, bloqueando 12 mensagens legítimas; o limiar de 0,91, escolhido na validação, reduziu isso para 3.

Vale registrar a ressalva: a regressão logística bloqueia apenas 1 mensagem legítima contra 3 da MLP. Em um filtro de SMS real, o falso positivo costuma ser o erro mais grave, já que pode significar um código de autenticação ou um alerta bancário que não chega. Portanto a baseline continua sendo uma alternativa defensável apesar do F1 menor.

### Limitações

- Os dados são de 2011 e 2012, do Reino Unido, e traduzidos automaticamente; golpes brasileiros atuais não estão representados
- O extrator de embeddings não foi ajustado para a tarefa, o que limita o teto de desempenho
- O modelo usa apenas o texto, ignorando remetente, horário e presença de links
- A avaliação vem de um único particionamento, sem validação cruzada

Este é um **protótipo acadêmico**. Não é uma solução pronta para uso comercial e não deve decidir automaticamente o descarte de mensagens de pessoas reais.

---

## Instruções de execução

### No Google Colab (recomendado)

1. Abra o notebook pelo link no topo deste README, ou faça upload de `MLPcolabCorBoys_corrigido.ipynb` em **Arquivo > Fazer upload de notebook**
2. Opcional, mas recomendado: em **Ambiente de execução > Alterar o tipo de ambiente de execução**, selecione **GPU T4**. A extração dos embeddings cai de cerca de 4 minutos para menos de 1
3. Execute com **Ambiente de execução > Executar tudo**
4. A primeira célula instala as dependências e o modelo de embeddings é baixado em seguida. Isso leva alguns minutos na primeira execução
5. A última célula aguarda uma mensagem digitada: é a demonstração interativa. Digite qualquer texto e pressione Enter

> **Atenção:** por conter uma chamada a `input()`, a última célula fica aguardando digitação quando se usa "Executar tudo". Isso é esperado e não é erro.

### Localmente

```bash
git clone <url-deste-repositorio>
cd <pasta-do-repositorio>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install datasets pandas sentence-transformers scikit-learn tensorflow matplotlib seaborn jupyter

jupyter notebook
```

Abra o arquivo `.ipynb` e execute as células na ordem.

### Reprodutibilidade

As sementes aleatórias de `random`, `numpy` e `tensorflow` estão fixadas em **42**. Executando o notebook do início ao fim, os resultados reproduzem os números apresentados acima.

---

## Estrutura do repositório

```
.
├── MLPcolabCorBoys_corrigido.ipynb   # notebook principal
└── README.md
```

---

## Declaração de uso de inteligência artificial

Conforme exigido no enunciado da disciplina, declaramos o uso de IA como apoio neste trabalho.

- **Ferramenta utilizada:** assistente de IA conversacional
- **Em que foi usada:** estruturação do notebook, revisão do código, redação das explicações teóricas e sugestão de melhorias metodológicas (ajuste do limiar de decisão, balanceamento de classes e fixação das sementes aleatórias)
- **O que não foi delegado:** a escolha do problema, a escolha do conjunto de dados, a execução do notebook e a interpretação dos resultados
