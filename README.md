# 🚢 PROBABILIDADE E ESTATÍSTICA EXPERIMENTAL — Dataset Titanic

Projeto desenvolvido para a disciplina de probabilidade e estatística experimental(CESUPA — Engenharia da Computação), integrando limpeza e tratamento de dados, análise exploratória (EDA), cálculo probabilístico via **Teorema de Bayes**, implementação de algoritmos de classificação supervisionada e comunicação visual por meio de um **dashboard interativo em Streamlit**.

---

## 👥 Integrantes da Equipe
* **Francinetti Pessoa** 
* **Alycia Brasil ** 
* **Paulo Amaral ** 

---

## 📊 Fonte e Descrição do Dataset
* **Nome:** Titanic - Machine Learning from Disaster (`Titanic-Dataset.csv`)
* **Fonte Oficial:** [Kaggle — Titanic Dataset](https://www.kaggle.com/c/titanic/data)
* **Dimensão:** 891 registros (passageiros) e 12 variáveis originais.
* **Variável Alvo (`Survived`):** Variável categórica binária que indica se o passageiro sobreviveu (`1`) ou não sobreviveu (`0`) ao naufrágio.

---

## 🧹 Tratamento, Limpeza e Engenharia de Atributos
Para garantir a integridade estatística e evitar vazamento de dados (*data leakage*), o conjunto foi dividido em **80% treino** e **20% teste** (estratificado pela variável alvo) antes da imputação de valores ausentes:

| Etapa / Variável | Problema Identificado | Tratamento Aplicado | Justificativa Técnica |
| :--- | :--- | :--- | :--- |
| **Duplicatas** | Verificação de registros repetidos | `drop_duplicates()` | Garante que nenhum passageiro tenha peso duplicado nas probabilidades. |
| **Idade (`Age`)** | 177 valores ausentes (~19,9%) | Imputação pela **mediana** do conjunto de treino | A mediana é robusta a valores extremos (*outliers*), preservando a tendência central sem distorcer a distribuição. |
| **Embarque (`Embarked`)** | 2 valores ausentes (~0,2%) | Imputação pela **moda** do conjunto de treino (`S`) | Por ser variável categórica nominal com pouquíssimas ausências, a moda mantém a distribuição original. |
| **Cabine (`Cabin`)** | Mais de 77% de valores nulos | Descartada da modelagem | Alta proporção de ausência inviabiliza imputação confiável sem introduzir ruído artificial. |
| **Outliers (`Age` e `Fare`)** | Valores extremos detectados via critério IQR | **Mantidos** na base | Tarifas elevadas (1ª classe) e idades avançadas são registros históricos reais e plausíveis, relevantes para explicar a sobrevivência. |
| **Engenharia de Atributos** | Variáveis contínuas e contagens discretas | Criação de **`Faixa etária`** (`0-17`, `18-59`, `60+`) e **`Família`** (`Com família`, `Sozinho` via `SibSp + Parch`) | Discretiza atributos para viabilizar o cálculo tabular das verossimilhanças no Teorema de Bayes e captura o efeito de viajar acompanhado. |

---

## 📐 Modelagem Probabilística e Classificação

### 1. Teorema de Bayes (Classificador Naive Bayes Categórico)
Implementado de forma explícita (sem caixa-preta) para calcular a probabilidade *a posteriori* de sobrevivência dado o perfil $X = (\text{Sexo}, \text{Classe}, \text{Faixa etária}, \text{Família}, \text{Embarque})$:

$$P(C \mid X) = \frac{P(C) \cdot \prod_{i=1}^{n} P(X_i \mid C)}{P(X)}$$

* **Probabilidade *a priori* $P(C)$:** Proporção de sobreviventes (`1`) e não sobreviventes (`0`) no conjunto de treino.
* **Verossimilhança $P(X_i \mid C)$ com Suavização de Laplace:** Calculada por $\frac{\text{contagem}(X_i, C) + 1}{N_C + k_i}$, onde $k_i$ é o número de categorias do atributo $i$. A suavização evita que combinações raras zerem o produto das probabilidades.
* **Evidência $P(X)$:** Soma dos numeradores das duas classes, normalizando a saída para que $P(C=1 \mid X) + P(C=0 \mid X) = 100\%$.

### 2. Algoritmos de Classificação Supervisionada
Os atributos categóricos foram transformados via `OneHotEncoder(handle_unknown='ignore')` e avaliados no conjunto de teste (20%) usando **Acurácia, Precisão, Recall, F1-Score e Matriz de Confusão**:
* **Regressão Logística (`LogisticRegression`):** Modela a probabilidade log-linear de sobrevivência ajustando pesos para cada categoria.
* **Árvore de Decisão (`DecisionTreeClassifier`, `max_depth=4`):** Cria regras hierárquicas interpretáveis de decisão, limitando a profundidade para evitar *overfitting*.

---

## 🖥️ Funcionalidades do Dashboard Interativo
1. **Aba 1 — Análise dos Dados (EDA):**
   * Filtros dinâmicos na barra lateral por **Sexo** e **Classe Socioeconômica**.
   * Painel expansível com diagnóstico de qualidade, valores ausentes, *outliers* (IQR) e justificativas técnicas.
   * Cartões de KPIs (Total de passageiros, Sobreviventes e Taxa de sobrevivência).
   * Gráficos de barras comparativos com rótulos percentuais e objetivos analíticos explícitos.
   * Histogramas sobrepostos de distribuição (`Idade` e `Fare`) por desfecho.
   * Mapa de calor (*Heatmap*) da matriz de correlação linear e tabela interativa dos dados tratados.
2. **Aba 2 — Classificação Probabilística e Modelos:**
   * Simulador interativo de perfil de passageiro (5 atributos).
   * Exibição das probabilidades *a posteriori* do Teorema de Bayes e tabela passo a passo de *a priori*, verossimilhanças individuais, evidência e *a posteriori*.
   * Gráfico comparativo lado a lado entre **Teorema de Bayes**, **Regressão Logística** e **Árvore de Decisão**.
   * Tabela de métricas de desempenho no conjunto de teste (20%) e **Matriz de Confusão** visual selecionável por modelo.

---

## 📂 Estrutura do Repositório
```text
projeto-titanic-estatistica/
├── titanic.py              # Código principal do pipeline de dados, modelos e dashboard Streamlit
├── Titanic-Dataset.csv     # Base de dados original (Kaggle)
├── requirements.txt        # Dependências do projeto
├── .gitignore              # Arquivos e ambientes virtuais ignorados no versionamento
└── README.md               # Documentação técnica do projeto

