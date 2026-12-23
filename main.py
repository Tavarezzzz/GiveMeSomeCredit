"""
Previsão de inadimplência de crédito — "Give Me Some Credit" (Kaggle)
=====================================================================

Pergunta de negócio
    Dado o perfil de um cliente, qual a chance de ele ter um atraso grave
    (90 dias ou mais) nos próximos 2 anos?

O que este script faz (na mesma ordem do estudo feito no notebook)
    1. Carrega os dados, faz a exploração inicial e separa X (características)
       do alvo (y).
    2. Separa treino e validação ANTES de qualquer limpeza (evita vazamento).
    3. Baseline: o modelo bobo que diz "ninguém dá calote".
    4. Escolhe a profundidade da árvore por validação cruzada (só no treino).
    5. Escolhe o limiar de decisão com previsões fora da amostra (só no treino).
    6. Avalia UMA vez na validação.
    7. Análise de erros, curva de calibração e importância das variáveis.
    8. Compara com a regressão logística (também por validação cruzada).

AVISOS
    - Os custos (R$ 10.000 por calote perdido, R$ 1.000 por bom cliente
      barrado) são FICTÍCIOS. Servem só para ilustrar a escolha do limiar.
    - Os dados são de 2011. Este é um projeto de estudo, não um sistema real
      de crédito, e o resultado não garante desempenho futuro.

Como rodar
    Baixe os dados do Kaggle, coloque "cs-training.csv" na pasta "data/"
    e execute:  python main.py
"""

from pathlib import Path

import matplotlib

# "Agg" desenha em arquivo, sem abrir janela. Assim o script roda em qualquer
# máquina e a figura vai para a pasta "figuras/".
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------------------------------------------------------------------
# Configurações
# ---------------------------------------------------------------------------

RAIZ = Path(__file__).parent
CAMINHO_TREINO = RAIZ / "data" / "cs-training.csv"
PASTA_FIGURAS = RAIZ / "figuras"

ALVO = "SeriousDlqin2yrs"  # 1 = atraso grave (calote), 0 = não
COLUNA_INDICE = "Unnamed: 0"  # só o número da linha no CSV; NÃO é característica
COLUNAS_ATRASO = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]

SEMENTE = 42  # fixa o sorteio para o resultado ser repetível
FRACAO_VALIDACAO = 0.2
DOBRAS_CV = 5

PROFUNDIDADES = [2, 3, 4, 5, 6, 8, 10]
LIMIARES = [0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5]
VALORES_C = [0.01, 0.1, 1.0, 10.0]

# Custos FICTÍCIOS: perder um calote pesa 10x mais que barrar um bom cliente.
CUSTO_FN = 10_000  # falso negativo: calote que o modelo deixou passar
CUSTO_FP = 1_000  # falso positivo: bom pagador barrado por engano


def titulo(texto):
    """Imprime um cabeçalho para separar as seções da saída."""
    print("\n" + "=" * 70)
    print(texto)
    print("=" * 70)


def custo_ficticio(fn, fp):
    """Custo total fictício = 10.000 x FN + 1.000 x FP."""
    return CUSTO_FN * fn + CUSTO_FP * fp


# ---------------------------------------------------------------------------
# 1. Dados
# ---------------------------------------------------------------------------


def carregar_dados(caminho):
    """Lê o CSV e devolve (X, y).

    X = características do cliente. Fora do X ficam:
      - o alvo (senão o modelo "colaria" a resposta);
      - a coluna de índice (é só o número da linha, vira ruído ou atalho falso).
    """
    if not caminho.is_file():
        caminho_alternativo = RAIZ / "inadimplencia" / "data" / caminho.name
        if caminho_alternativo.is_file():
            caminho = caminho_alternativo
        else:
            raise FileNotFoundError(
                f"Arquivo de dados não encontrado: {caminho}. "
                "Baixe 'cs-training.csv' do Kaggle e coloque-o na pasta 'data/'."
            )

    df = pd.read_csv(caminho)
    X = df.drop(columns=[COLUNA_INDICE, ALVO])
    y = df[ALVO]
    return X, y


def dividir_treino_validacao(X, y):
    """Separa 80% para treino e 20% para validação.

    stratify=y mantém a proporção de calotes igual nos dois pedaços. Sem isso,
    a validação poderia receber poucos caloteiros por azar.

    Esta divisão vem ANTES de qualquer preenchimento ou escala. Se a mediana
    fosse calculada com todos os dados, a validação já teria "vazado" para o
    treino e as métricas ficariam otimistas (vazamento de dados).
    """
    return train_test_split(
        X,
        y,
        test_size=FRACAO_VALIDACAO,
        random_state=SEMENTE,
        stratify=y,
    )


def explorar_dados(X, y):
    """Exploração inicial: desbalanceamento, ausentes, outliers e faixas de uso.

    Feita com os 150.000 clientes, antes da divisão treino/validação. Isso não
    passa estatísticas para o modelo, mas olhar tudo antes de dividir pode
    influenciar decisões de modelagem (por exemplo, criar o indicador de
    ausência). Está registrado como limitação no README.
    """
    contagem = y.value_counts()
    print(
        f"Sem calote (0): {contagem[0]} ({contagem[0] / len(y):.1%}) | "
        f"Com calote (1): {contagem[1]} ({contagem[1] / len(y):.1%})"
    )
    print("Classes MUITO desbalanceadas: a acurácia sozinha engana.")

    # --- valores ausentes ---
    ausentes = X.isnull().sum()
    ausentes = ausentes[ausentes > 0]
    print("\nValores ausentes:")
    for coluna, qtd in ausentes.items():
        print(f"  {coluna}: {qtd} ({qtd / len(X):.2%})")

    # A ausência pode carregar informação? Comparamos as taxas de calote.
    # A média de uma coluna 0/1 é a proporção de 1s, ou seja, a taxa de calote.
    sem_renda = X["MonthlyIncome"].isnull()
    print("\nTaxa de calote conforme a renda:")
    print(f"  Renda ausente:    {y[sem_renda].mean():.2%} ({sem_renda.sum()} clientes)")
    print(f"  Renda preenchida: {y[~sem_renda].mean():.2%} ({(~sem_renda).sum()} clientes)")

    # --- valores extremos ---
    print("\nValores extremos:")
    print(f"  age: mínimo {X['age'].min()} ({(X['age'] == 0).sum()} cliente com idade 0)")
    for coluna in ["DebtRatio", "RevolvingUtilizationOfUnsecuredLines"]:
        print(
            f"  {coluna}: mediana {X[coluna].median():.2f} | "
            f"máximo {X[coluna].max():,.0f}"
        )

    # --- uso do limite de crédito x calote ---
    # Sempre olhe o TAMANHO do grupo junto com a taxa: faixas pequenas oscilam.
    uso = X["RevolvingUtilizationOfUnsecuredLines"]
    faixas = {
        "<= 1": uso <= 1,
        "> 1 e <= 2": (uso > 1) & (uso <= 2),
        "> 2 e <= 5": (uso > 2) & (uso <= 5),
        "> 5": uso > 5,
    }
    print("\nUso do limite de crédito x calote:")
    print(f"  {'Faixa':<12} | {'Clientes':>8} | {'Taxa de calote':>14}")
    for nome, mascara in faixas.items():
        print(f"  {nome:<12} | {mascara.sum():>8} | {y[mascara].mean():>14.2%}")


# ---------------------------------------------------------------------------
# 2. Baseline
# ---------------------------------------------------------------------------


def avaliar_baseline(y_val):
    """Modelo bobo: prevê 0 ("ninguém dá calote") para todo mundo.

    Serve de régua. Qualquer modelo útil precisa ganhar dele em recall e em
    PR-AUC, e não em acurácia.
    """
    previsoes = np.zeros(len(y_val), dtype=int)
    acuracia = accuracy_score(y_val, previsoes)
    recall = recall_score(y_val, previsoes)
    fn = int(y_val.sum())  # todos os caloteiros passam

    print(f"Acurácia: {acuracia:.4f}  <- parece ótima, mas engana")
    print(f"Recall:   {recall:.4f}  <- não pega nenhum caloteiro")
    # Precisão = VP / (VP + FP) = 0 / 0: sem nenhuma previsão positiva ela é
    # indefinida. O scikit-learn mostraria 0.0 por convenção, mas não é uma
    # medição, por isso escrevemos "indefinida".
    print("Precisão: indefinida (0/0, o modelo nunca prevê calote)")
    print(f"Custo fictício do baseline: R$ {custo_ficticio(fn, 0):,.2f}")


# ---------------------------------------------------------------------------
# 3. Modelo (árvore de decisão dentro de um Pipeline)
# ---------------------------------------------------------------------------


def montar_pipeline_arvore(profundidade):
    """Imputador + árvore de decisão.

    Por que Pipeline? O fit de cada etapa usa só os dados de treino. Na
    validação cruzada, isso acontece de novo em cada dobra, sem vazamento.

    - SimpleImputer(mediana, add_indicator=True): preenche os ausentes
      (MonthlyIncome, NumberOfDependents) com a mediana do treino e cria uma
      coluna 0/1 avisando quais linhas estavam vazias.
    - Sem StandardScaler: árvores decidem por cortes de ordem, então mudar a
      escala não altera as divisões.
    - max_depth limita a árvore. Sem limite ela decora o treino (sobreajuste).
    """
    return Pipeline(
        [
            ("imputador", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "modelo",
                DecisionTreeClassifier(max_depth=profundidade, random_state=SEMENTE),
            ),
        ]
    )


def escolher_profundidade(X_treino, y_treino):
    """Escolhe max_depth pela maior média de ROC-AUC na validação cruzada.

    A validação cruzada divide o TREINO em 5 partes: treina com 4 e testa na
    quinta, 5 vezes. A média é mais confiável que uma única nota, e o desvio
    mostra a estabilidade. A validação final fica intocada.

    ROC-AUC = chance de um caloteiro sorteado receber nota de risco maior que
    um bom pagador sorteado (0,5 = sorteio, 1,0 = perfeito).
    """
    print("Profundidade | Média ROC-AUC | Desvio padrão")
    print("-" * 45)
    medias = {}
    for profundidade in PROFUNDIDADES:
        notas = cross_val_score(
            montar_pipeline_arvore(profundidade),
            X_treino,
            y_treino,
            cv=DOBRAS_CV,
            scoring="roc_auc",
            n_jobs=-1,
        )
        medias[profundidade] = notas.mean()
        print(f"{profundidade:<12} | {notas.mean():.4f}        | ± {notas.std():.4f}")

    melhor = max(medias, key=medias.get)
    print(f"\nMaior média: profundidade {melhor}.")
    print(
        "Atenção: profundidades vizinhas ficam a menos de um desvio padrão da "
        "melhor, então a diferença entre elas pode ser só ruído."
    )
    return melhor


def escolher_limiar(pipe, X_treino, y_treino):
    """Escolhe o limiar de decisão de menor custo, SEM olhar a validação.

    O modelo devolve uma probabilidade; o limiar a transforma em 0 ou 1.
    cross_val_predict dá, para cada cliente do treino, uma probabilidade feita
    por um modelo que NÃO viu aquele cliente (previsão fora da amostra).
    Assim o limiar é escolhido só com o treino e a validação continua sendo
    uma prova de verdade.

    Compare custos apenas dentro do mesmo conjunto: o treino tem 120.000
    clientes e a validação 30.000.
    """
    probs = cross_val_predict(
        pipe,
        X_treino,
        y_treino,
        cv=DOBRAS_CV,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    melhor_limiar, menor_custo = None, float("inf")
    for limiar in LIMIARES:
        previsoes = (probs > limiar).astype(int)
        # confusion_matrix no scikit-learn: linhas = real, colunas = previsto
        vn, fp, fn, vp = confusion_matrix(y_treino, previsoes).ravel()
        custo = custo_ficticio(fn, fp)
        print(
            f"Limiar {limiar:<5} | FN: {fn:<5} | FP: {fp:<6} | "
            f"Custo (treino): R$ {custo:,.2f}"
        )
        if custo < menor_custo:
            melhor_limiar, menor_custo = limiar, custo

    print(f"\nLimiar escolhido no treino: {melhor_limiar}")
    print(
        "Teoria (vale se as probabilidades forem bem calibradas): o corte ótimo "
        f"é CUSTO_FP / (CUSTO_FP + CUSTO_FN) = {CUSTO_FP / (CUSTO_FP + CUSTO_FN):.3f}"
    )
    return melhor_limiar


# ---------------------------------------------------------------------------
# 4. Avaliação final (uma vez só)
# ---------------------------------------------------------------------------


def avaliar_na_validacao(pipe, X_treino, y_treino, X_val, y_val, limiar):
    """Treina com todo o treino e mede na validação com o limiar já escolhido."""
    pipe.fit(X_treino, y_treino)
    probs = pipe.predict_proba(X_val)[:, 1]
    previsoes = (probs > limiar).astype(int)

    vn, fp, fn, vp = confusion_matrix(y_val, previsoes).ravel()
    recall = recall_score(y_val, previsoes)
    precisao = precision_score(y_val, previsoes)
    custo = custo_ficticio(fn, fp)
    custo_baseline = custo_ficticio(int(y_val.sum()), 0)

    # Métricas que não dependem do limiar: avaliam a qualidade do ranking.
    # PR-AUC (average precision): referência de chute = proporção de calotes.
    print(f"ROC-AUC: {roc_auc_score(y_val, probs):.4f}  (chute = 0,5)")
    print(
        f"PR-AUC:  {average_precision_score(y_val, probs):.4f}  "
        f"(chute = {y_val.mean():.4f})"
    )
    print(f"\nCom limiar {limiar}:")
    print(f"Recall:   {recall:.4f}  (pega {vp} de {vp + fn} caloteiros)")
    print(f"Precisão: {precisao:.4f}  (de {vp + fp} marcados, {vp} eram caloteiros)")
    print(f"FN: {fn} | FP: {fp}")
    print(f"Custo fictício na validação: R$ {custo:,.2f}")
    print(f"Custo fictício do baseline:  R$ {custo_baseline:,.2f}")
    print(
        "Redução do custo fictício:   "
        f"{(custo_baseline - custo) / custo_baseline:.1%} (custos inventados!)"
    )
    return probs, previsoes


# ---------------------------------------------------------------------------
# 5. Diagnóstico: erros, calibração e importância das variáveis
# ---------------------------------------------------------------------------


def analisar_erros(X_val, y_val, previsoes):
    """Compara os caloteiros que o modelo pegou (VP) com os que deixou passar (FN)."""
    pegos = (y_val == 1) & (previsoes == 1)
    perdidos = (y_val == 1) & (previsoes == 0)
    bons = y_val == 0

    # Mediana (e não média): é pouco afetada pelos valores absurdos (outliers).
    medianas = pd.DataFrame(
        {
            "Pegos (VP)": X_val[pegos].median(),
            "Perdidos (FN)": X_val[perdidos].median(),
        }
    )
    print("Mediana de cada variável:")
    print(medianas)

    # "Mediana 0 em atrasos" só diz que MAIS DA METADE tem zero. Para saber
    # quantos exatamente, medimos a fração sem nenhum atraso em cada grupo.
    sem_atraso = (X_val[COLUNAS_ATRASO] == 0).all(axis=1)
    print("\nFração SEM nenhum atraso registrado:")
    print(f"  Pegos:             {sem_atraso[pegos].mean():.2%}")
    print(f"  Perdidos:          {sem_atraso[perdidos].mean():.2%}")
    print(f"  Bons pagadores:    {sem_atraso[bons].mean():.2%}")
    print(
        "Se perdidos e bons pagadores têm frações parecidas, as colunas de "
        "atraso não separam esses dois grupos: o limite pode estar nos dados, "
        "não só no modelo."
    )


def plotar_calibracao(y_val, probs, caminho_saida):
    """Curva de calibração: quando o modelo diz X%, quantos % realmente dão calote?

    Eixo x = probabilidade média prevista em cada faixa.
    Eixo y = fração real de caloteiros naquela faixa.
    Ponto acima da diagonal = modelo pessimista; abaixo = modelo otimista.
    Faixas com poucos clientes oscilam bastante.
    """
    PASTA_FIGURAS.mkdir(exist_ok=True)
    CalibrationDisplay.from_predictions(
        y_val, probs, n_bins=10, name="Árvore (max_depth=6)"
    )
    plt.title("Curva de calibração (validação)")
    plt.savefig(caminho_saida, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figura salva em: {caminho_saida}")


def mostrar_importancias(pipe):
    """Quanto cada variável foi usada pela árvore para dividir os clientes.

    Cuidado ao interpretar: mede o USO da variável pelo modelo no treino, não
    um efeito causal. get_feature_names_out() é necessário porque o imputador
    acrescenta colunas indicadoras (10 colunas viram 12).
    """
    nomes = pipe.named_steps["imputador"].get_feature_names_out()
    importancias = pipe.named_steps["modelo"].feature_importances_
    serie = pd.Series(importancias, index=nomes).sort_values(ascending=False)
    print(serie)


# ---------------------------------------------------------------------------
# 6. Comparação com a regressão logística
# ---------------------------------------------------------------------------


def comparar_logistica(X_treino, y_treino):
    """Regressão logística com validação cruzada, variando a regularização C.

    Mesmo critério da árvore (ROC-AUC médio na validação cruzada do treino),
    para a comparação ser justa. A logística precisa de StandardScaler: sem
    escala ela converge mal. Hipótese NÃO testada aqui: os outliers e padrões
    não lineares explicam a diferença.
    """
    for c in VALORES_C:
        pipe = Pipeline(
            [
                ("imputador", SimpleImputer(strategy="median", add_indicator=True)),
                ("escala", StandardScaler()),
                ("modelo", LogisticRegression(C=c, max_iter=1000)),
            ]
        )
        notas = cross_val_score(
            pipe,
            X_treino,
            y_treino,
            cv=DOBRAS_CV,
            scoring="roc_auc",
            n_jobs=-1,
        )
        print(f"Logística (C={c:<5}) -> média ROC-AUC: {notas.mean():.4f}")


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------


def main():
    titulo("1. Dados e exploração inicial")
    X, y = carregar_dados(CAMINHO_TREINO)
    print(f"Clientes: {len(X)} | Variáveis: {X.shape[1]}\n")
    explorar_dados(X, y)

    titulo("1b. Divisão treino/validação")
    X_treino, X_val, y_treino, y_val = dividir_treino_validacao(X, y)
    print(
        f"\nTreino: {len(X_treino)} clientes ({y_treino.mean():.2%} calotes) | "
        f"Validação: {len(X_val)} clientes ({y_val.mean():.2%} calotes)"
    )

    titulo("2. Baseline: 'ninguém dá calote' (validação)")
    avaliar_baseline(y_val)

    titulo("3. Profundidade da árvore (validação cruzada no treino)")
    profundidade = escolher_profundidade(X_treino, y_treino)

    titulo("4. Limiar de decisão (previsões fora da amostra no treino)")
    pipe = montar_pipeline_arvore(profundidade)
    limiar = escolher_limiar(pipe, X_treino, y_treino)

    titulo("5. Avaliação final na validação (uma vez só)")
    probs, previsoes = avaliar_na_validacao(
        pipe, X_treino, y_treino, X_val, y_val, limiar
    )

    titulo("6. Análise de erros")
    analisar_erros(X_val, y_val, previsoes)

    titulo("7. Calibração")
    plotar_calibracao(y_val, probs, PASTA_FIGURAS / "curva_calibracao.png")

    titulo("8. Importância das variáveis")
    mostrar_importancias(pipe)

    titulo("9. Comparação com a regressão logística (validação cruzada)")
    comparar_logistica(X_treino, y_treino)


if __name__ == "__main__":
    main()
