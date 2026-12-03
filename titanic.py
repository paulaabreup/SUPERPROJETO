# ============================================================
# 01. IMPORTAÇÃO DAS BIBLIOTECAS
# ============================================================
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

# ============================================================
# 02. CONFIGURAÇÃO DA PÁGINA
# ============================================================
st.set_page_config(page_title='Titanic — Análise e Classificação', layout='wide')

# ============================================================
# 03. CARREGAMENTO DO DATASET
# ============================================================
arquivo = Path(__file__).with_name('Titanic-Dataset.csv')
dados_brutos = pd.read_csv(arquivo)

# ============================================================
# 04. QUALIDADE DOS DADOS
# ============================================================
valores_ausentes = dados_brutos.isna().sum()
quantidade_duplicatas = dados_brutos.duplicated().sum()
dados_brutos = dados_brutos.drop_duplicates()

resumo_outliers = []
for coluna in ['Age', 'Fare']:
    primeiro_quartil = dados_brutos[coluna].quantile(0.25)
    terceiro_quartil = dados_brutos[coluna].quantile(0.75)
    iqr = terceiro_quartil - primeiro_quartil
    limite_inferior = primeiro_quartil - 1.5 * iqr
    limite_superior = terceiro_quartil + 1.5 * iqr
    extremos = dados_brutos[coluna][
        (dados_brutos[coluna] < limite_inferior) |
        (dados_brutos[coluna] > limite_superior)
    ]
    resumo_outliers.append({
        'Variável': coluna,
        'Limite inferior': round(limite_inferior, 2),
        'Limite superior': round(limite_superior, 2),
        'Outliers detectados': len(extremos)
    })

# ============================================================
# 05. SEPARAÇÃO DOS DADOS: 80% TREINO E 20% TESTE
# ============================================================
treino_bruto, teste_bruto = train_test_split(
    dados_brutos,
    test_size=0.2,
    random_state=42,
    stratify=dados_brutos['Survived']
)
mediana_idade = treino_bruto['Age'].median()
moda_embarque = treino_bruto['Embarked'].mode()[0]

# ============================================================
# 06. TRATAMENTO E ENGENHARIA DE ATRIBUTOS
# ============================================================
def tratar_dados(tabela):
    tabela = tabela.copy()
    tabela['Idade'] = tabela['Age'].fillna(mediana_idade)
    tabela['Sexo'] = tabela['Sex'].map({
        'female': 'Feminino', 'male': 'Masculino'
    })
    tabela['Classe'] = tabela['Pclass'].astype(str)
    tabela['Faixa etária'] = pd.cut(
        tabela['Idade'],
        bins=[0, 18, 60, float('inf')],
        labels=['0-17', '18-59', '60+'],
        right=False
    ).astype(str)
    quantidade_familiares = tabela['SibSp'] + tabela['Parch']
    tabela['Família'] = (quantidade_familiares > 0).map({
        True: 'Com família', False: 'Sozinho'
    })
    tabela['Embarque'] = tabela['Embarked'].fillna(moda_embarque)
    tabela['Sobrevivência'] = tabela['Survived'].map({
        0: 'Não sobreviveu', 1: 'Sobreviveu'
    })
    return tabela


dados = tratar_dados(dados_brutos)
treino = tratar_dados(treino_bruto)
teste = tratar_dados(teste_bruto)

# ============================================================
# 07. VARIÁVEIS PREDITORAS E ALVO
# ============================================================
atributos = ['Sexo', 'Classe', 'Faixa etária', 'Família', 'Embarque']
opcoes = {atributo: sorted(treino[atributo].unique()) for atributo in atributos}

y_treino = treino['Survived']
y_teste = teste['Survived']

# ============================================================
# 08. TEOREMA DE BAYES (NAIVE BAYES COM SUAVIZAÇÃO DE LAPLACE)
# ============================================================
def calcular_bayes(passageiro):
    resultados = []
    etapas = []

    for classe_alvo in [0, 1]:
        grupo = treino[treino['Survived'] == classe_alvo]

        # Etapa 1: probabilidade a priori P(C)
        priori = len(grupo) / len(treino)
        verossimilhanca = 1.0
        linha = {'Classe alvo': 'Sobreviveu (1)' if classe_alvo == 1 else 'Não sobreviveu (0)', 'A priori P(C)': priori}

        # Etapa 2: verossimilhanças condicionais P(Xi|C) com suavização de Laplace (+1)
        for atributo in atributos:
            quantidade = (grupo[atributo] == passageiro[atributo]).sum()
            numero_categorias = len(opcoes[atributo])
            chance = (quantidade + 1) / (len(grupo) + numero_categorias)
            linha[atributo] = chance
            verossimilhanca *= chance

        produto = priori * verossimilhanca
        linha['Verossimilhança P(X|C)'] = verossimilhanca
        linha['Numerador P(C)·P(X|C)'] = produto
        resultados.append(produto)
        etapas.append(linha)

    # Etapa 3: normalização pela evidência P(X) para obter P(C|X)
    evidencia = sum(resultados)
    probabilidades = [produto / evidencia for produto in resultados]

    tabela = pd.DataFrame(etapas)
    tabela['Evidência P(X)'] = evidencia
    tabela['A posteriori P(C|X)'] = probabilidades
    return probabilidades, tabela

# ============================================================
# 09. CODIFICAÇÃO E TREINAMENTO DOS ALGORITMOS
# ============================================================
codificador = OneHotEncoder(handle_unknown='ignore')
x_treino = codificador.fit_transform(treino[atributos])
x_teste = codificador.transform(teste[atributos])

regressao = LogisticRegression(max_iter=1000)
regressao.fit(x_treino, y_treino)
previsao_regressao = regressao.predict(x_teste)

arvore = DecisionTreeClassifier(max_depth=4, random_state=42)
arvore.fit(x_treino, y_treino)
previsao_arvore = arvore.predict(x_teste)

# ============================================================
# 10. AVALIAÇÃO DOS TRÊS MÉTODOS NO CONJUNTO DE TESTE
# ============================================================
previsao_bayes = [
    1 if calcular_bayes(passageiro_teste)[0][1] > 0.5 else 0
    for _, passageiro_teste in teste.iterrows()
]

predicoes = {
    'Teorema de Bayes': previsao_bayes,
    'Regressão Logística': previsao_regressao,
    'Árvore de Decisão': previsao_arvore
}

metricas = []
for nome, previsao in predicoes.items():
    metricas.append({
        'Método': nome,
        'Acurácia': accuracy_score(y_teste, previsao),
        'Precisão': precision_score(y_teste, previsao, zero_division=0),
        'Recall': recall_score(y_teste, previsao, zero_division=0),
        'F1-Score': f1_score(y_teste, previsao, zero_division=0)
    })

# ============================================================
# 11. INTERFACE E FILTROS LATERAIS
# ============================================================
st.title('Titanic — Análise Exploratória e Classificação Probabilística')
st.sidebar.header('Filtros da Análise Exploratória')
sexo = st.sidebar.multiselect('Sexo', opcoes['Sexo'])
classe = st.sidebar.multiselect('Classe Socioeconômica', opcoes['Classe'])

filtrados = dados.copy()
if sexo:
    filtrados = filtrados[filtrados['Sexo'].isin(sexo)]
if classe:
    filtrados = filtrados[filtrados['Classe'].isin(classe)]

aba_analise, aba_classificacao = st.tabs([
    'Análise dos Dados (EDA)', 'Classificação Probabilística e Modelos'
])

# ============================================================
# 12. ABA 1: ANÁLISE EXPLORATÓRIA
# ============================================================
with aba_analise:
    with st.expander('Qualidade e Tratamento dos Dados Originais (Justificativas Técnicas)'):
        col_q1, col_q2 = st.columns(2)
        with col_q1:
            st.markdown('**Valores Ausentes Identificados**')
            st.dataframe(valores_ausentes[valores_ausentes > 0].rename('Qtd. Ausentes'), use_container_width=True)
            st.markdown(f'**Duplicatas removidas:** {int(quantidade_duplicatas)}')
        with col_q2:
            st.markdown('**Detecção de Outliers (Critério IQR)**')
            st.dataframe(pd.DataFrame(resumo_outliers), use_container_width=True)
        st.info(
            '**Decisões de Limpeza e Engenharia de Atributos:**\n'
            f'- **Idade (`Age`):** 177 valores nulos imputados pela mediana do treino ({mediana_idade:.1f} anos) para evitar distorção por idades extremas e vazamento de dados (*data leakage*).\n'
            f'- **Embarque (`Embarked`):** 2 valores nulos preenchidos pela moda (`{moda_embarque}`).\n'
            '- **Cabine (`Cabin`):** descartada da modelagem devido à alta proporção de ausência (>77%).\n'
            '- **Outliers:** mantidos por representarem tarifas de 1ª classe e idades reais plausíveis.\n'
            '- **Engenharia de atributos:** criação de `Faixa etária` (criança, adulto, idoso) e `Família` (a partir de `SibSp + Parch`) para discretizar variáveis para o Teorema de Bayes.'
        )

    if filtrados.empty:
        st.warning('Nenhum passageiro corresponde aos filtros selecionados.')
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric('Total de Passageiros', len(filtrados))
        col2.metric('Sobreviventes', int(filtrados['Survived'].sum()))
        col3.metric('Taxa de Sobrevivência', f"{filtrados['Survived'].mean():.1%}")

        st.divider()

        objetivos_graficos = {
            'Sexo': 'Objetivo: verificar o impacto da prioridade de resgate ("mulheres e crianças primeiro") na sobrevivência.',
            'Classe': 'Objetivo: avaliar a desigualdade na taxa de sobrevivência entre as classes socioeconômicas (1ª, 2ª e 3ª).',
            'Faixa etária': 'Objetivo: comparar a sobrevivência entre crianças (0-17), adultos (18-59) e idosos (60+).',
            'Família': 'Objetivo: investigar se viajar acompanhado por familiares aumentou ou reduziu a chance de resgate.',
            'Embarque': 'Objetivo: analisar variações na taxa de sobrevivência conforme o porto de embarque (C, Q, S).'
        }

        cores_categorias = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B']

        # Gráficos categóricos organizados em pares (2 colunas por linha)
        for i in range(0, len(atributos), 2):
            cols = st.columns(2)
            for j in range(2):
                if i + j < len(atributos):
                    atributo = atributos[i + j]
                    with cols[j]:
                        resumo = filtrados.groupby(atributo)['Survived'].mean().mul(100).reset_index(name='Taxa (%)')
                        grafico = px.bar(
                            resumo, x=atributo, y='Taxa (%)',
                            text_auto='.1f',
                            color=atributo,
                            color_discrete_sequence=cores_categorias,
                            title=f'Taxa de Sobrevivência por {atributo} (%)',
                            range_y=[0, 108]
                        )
                        grafico.update_traces(textposition='outside', showlegend=False)
                        st.plotly_chart(grafico, use_container_width=True)
                        st.caption(objetivos_graficos[atributo])

        st.divider()

        # Gráficos numéricos lado a lado
        col_num1, col_num2 = st.columns(2)
        with col_num1:
            fig_idade = px.histogram(
                filtrados, x='Idade', color='Sobrevivência',
                title='Distribuição de Idade por Desfecho',
                barmode='overlay', nbins=25,
                color_discrete_map={'Sobreviveu': '#2E86AB', 'Não sobreviveu': '#E05A47'}
            )
            st.plotly_chart(fig_idade, use_container_width=True)
            st.caption('Objetivo: identificar faixas de idade com maior concentração de sobreviventes e não sobreviventes.')

        with col_num2:
            fig_fare = px.histogram(
                filtrados, x='Fare', color='Sobrevivência',
                title='Distribuição do Valor da Passagem (Fare)',
                barmode='overlay', nbins=30,
                color_discrete_map={'Sobreviveu': '#2E86AB', 'Não sobreviveu': '#E05A47'}
            )
            st.plotly_chart(fig_fare, use_container_width=True)
            st.caption('Objetivo: observar a assimetria das tarifas pagas e a relação entre passagens mais caras e sobrevivência.')

        st.divider()

        # Matriz de correlação visual (Heatmap) + Tabela de dados
        col_corr, col_dados = st.columns([1, 1.3])
        with col_corr:
            st.subheader('Matriz de Correlação (Heatmap)')
            colunas_numericas = ['Idade', 'Fare', 'SibSp', 'Parch', 'Survived']
            corr = filtrados[colunas_numericas].corr().round(2)
            fig_corr = px.imshow(
                corr, text_auto=True, aspect='auto',
                color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                title='Correlação Linear entre Variáveis Numéricas'
            )
            st.plotly_chart(fig_corr, use_container_width=True)
            st.caption('Objetivo: quantificar a força e direção das relações lineares com a variável alvo (Survived).')

        with col_dados:
            st.subheader('Amostra dos Dados Tratados')
            st.dataframe(filtrados[atributos + ['Idade', 'Fare', 'Sobrevivência']], height=420, use_container_width=True)
            st.caption('Base final após imputação de valores ausentes e criação das variáveis categóricas.')

# ============================================================
# 13. ABA 2: CLASSIFICAÇÃO PROBABILÍSTICA E MODELOS
# ============================================================
with aba_classificacao:
    st.info('Simule o perfil de um passageiro abaixo para calcular sua probabilidade de sobrevivência pelo Teorema de Bayes e comparar com os modelos de Machine Learning (treinados em 80% da base).')

    # Seletores organizados em 5 colunas lado a lado
    cols_input = st.columns(5)
    passageiro = {}
    for idx, atributo in enumerate(atributos):
        with cols_input[idx]:
            passageiro[atributo] = st.selectbox(atributo, opcoes[atributo])

    st.divider()

    # Resultados do Teorema de Bayes e Gráfico Comparativo lado a lado
    col_bayes, col_comp = st.columns([1, 1.2])

    with col_bayes:
        st.subheader('Cálculo via Teorema de Bayes')
        probabilidades, etapas = calcular_bayes(passageiro)
        m1, m2 = st.columns(2)
        m1.metric('P(Sobreviveu | X)', f'{probabilidades[1]:.2%}')
        m2.metric('P(Não sobreviveu | X)', f'{probabilidades[0]:.2%}')
        st.caption('Fórmula aplicada: $P(C|X) = \\frac{P(C) \\cdot \\prod P(X_i|C)}{P(X)}$ com suavização de Laplace.')

    with col_comp:
        st.subheader('Comparação entre os 3 Métodos')
        novo_passageiro = pd.DataFrame([passageiro])
        novo_codificado = codificador.transform(novo_passageiro[atributos])
        chance_regressao = regressao.predict_proba(novo_codificado)[0, 1]
        chance_arvore = arvore.predict_proba(novo_codificado)[0, 1]

        resultados = {
            'Teorema de Bayes': probabilidades[1],
            'Regressão Logística': chance_regressao,
            'Árvore de Decisão': chance_arvore
        }
        comparacao = [
            {
                'Método': nome,
                'Probabilidade (%)': round(chance * 100, 2),
                'Predição': 'Sobreviveu' if chance > 0.5 else 'Não sobreviveu'
            }
            for nome, chance in resultados.items()
        ]
        tabela_comparacao = pd.DataFrame(comparacao)
        fig_comp = px.bar(
            tabela_comparacao, x='Método', y='Probabilidade (%)',
            color='Predição', text_auto='.1f', range_y=[0, 108],
            color_discrete_map={'Sobreviveu': '#2E86AB', 'Não sobreviveu': '#E05A47'},
            title='Probabilidade de Sobrevivência Estimada (%)'
        )
        fig_comp.update_traces(textposition='outside')
        st.plotly_chart(fig_comp, use_container_width=True)

    with st.expander('Ver tabela detalhada das verossimilhanças P(Xi|C) do Teorema de Bayes'):
        st.dataframe(etapas, use_container_width=True)

    st.divider()

    # Avaliação de desempenho dos modelos no conjunto de teste (20%)
    st.subheader('Desempenho dos Modelos no Conjunto de Teste (20% dos dados)')
    col_met, col_mat = st.columns([1.2, 1])

    with col_met:
        st.markdown('**Métricas de Classificação**')
        df_metricas = pd.DataFrame(metricas)
        st.dataframe(
            df_metricas.style.format({
                'Acurácia': '{:.2%}',
                'Precisão': '{:.2%}',
                'Recall': '{:.2%}',
                'F1-Score': '{:.2%}'
            }),
            use_container_width=True
        )
        st.caption('Comparação objetiva para fundamentar qual modelo generaliza melhor nos dados de teste.')

    with col_mat:
        metodo = st.selectbox('Selecione o modelo para ver a Matriz de Confusão:', list(predicoes.keys()))
        matriz = confusion_matrix(y_teste, predicoes[metodo], labels=[0, 1])
        fig_matriz = px.imshow(
            matriz, text_auto=True,
            x=['Predito: Não (0)', 'Predito: Sim (1)'],
            y=['Real: Não (0)', 'Real: Sim (1)'],
            color_continuous_scale='Blues',
            title=f'Matriz de Confusão — {metodo}'
        )
        fig_matriz.update_layout(coloraxis_showscale=False, height=300)
        st.plotly_chart(fig_matriz, use_container_width=True)