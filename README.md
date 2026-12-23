# Previsão de inadimplência de crédito — Give Me Some Credit

Projeto de estudo de Machine Learning: prever se um cliente terá **atraso grave (90+ dias) nos próximos 2 anos**, usando o dataset público *Give Me Some Credit* (Kaggle).

> **Avisos importantes**
> - Os custos usados para escolher o limiar (R$ 10.000 por calote perdido, R$ 1.000 por bom cliente barrado) são **fictícios**.
> - Os dados são de **2011**. Este projeto **não é um sistema de crédito real** e os resultados não garantem desempenho futuro.
> - Todos os números deste README vêm da execução do código. O que é hipótese está marcado como **hipótese**.

## Resultado em uma tela

| Modelo (validação, 30.000 clientes) | ROC-AUC | PR-AUC | Observação |
|---|---|---|---|
| Baseline "ninguém dá calote" | — | — | acurácia 0,9332, **recall 0** |
| Regressão logística (C=1) | 0,7140 | 0,2441 | validação cruzada no treino: ≈ 0,693–0,694 |
| **Árvore de decisão (profundidade 6)** | **0,8456** | **0,3558** | validação cruzada: 0,8445 ± 0,0057 |

Referências de "chute": ROC-AUC = 0,5 e PR-AUC = proporção de calotes (0,0668).

Árvore com limiar **0,1** (escolhido só com o treino):

| Métrica | Valor |
|---|---|
| Recall | 0,6259 (pega 1.255 de 2.005 caloteiros) |
| Precisão | 0,2904 (de 4.321 marcados, 1.255 eram caloteiros) |
| Caloteiros que passam (FN) | 750 |
| Bons clientes barrados (FP) | 3.066 |
| Custo fictício vs. baseline | R$ 10.566.000 vs. R$ 20.050.000 (**−47,3%**, custos inventados) |

Mesmo assim, **uns 37% dos caloteiros ainda passam** e cerca de 7 em cada 10 clientes marcados são bons pagadores.

## O problema e o custo dos erros

- **Falso negativo (FN):** o modelo diz "vai pagar", mas o cliente dá calote. Perde-se o valor emprestado.
- **Falso positivo (FP):** o modelo diz "vai dar calote", mas o cliente pagaria. Perde-se a receita de juros.

Como o FN custa muito mais que o FP, o foco é o **recall** (pegar caloteiros). Mas priorizar só o recall barra bons pagadores. A decisão é um equilíbrio, e a acurácia sozinha não mostra isso.

## Dados

- Fonte: competição *Give Me Some Credit* (Credit Fusion) no Kaggle: <https://www.kaggle.com/c/GiveMeSomeCredit> (confirme o link).
- 150.000 clientes no treino, 10 variáveis, alvo `SeriousDlqin2yrs` (1 = calote).
- `cs-test.csv` tem o alvo **100% vazio** (gabarito escondido da competição), então a avaliação usa só o `cs-training.csv`.
- **Regras e licença:** segundo a página *Rules* da competição, é proibido compartilhar código ou dados **em privado fora de equipes** (compartilhar código é aceito quando disponível a todos os participantes). A competição terminou em 15/12/2011. O texto das regras que consultei **não traz uma licença explícita para os dados**; confira também a aba *Data* da competição. Por isso os dados **não estão neste repositório**: baixe você mesmo no Kaggle, depois de aceitar as regras.

## Estrutura do repositório

```
inadimplencia-credito/
├── main.py              # pipeline completo, comentado
├── README.md
├── requirements.txt     # o necessário para rodar o main.py
├── requirements-dev.txt # + notebook e testes
├── .gitignore           # os dados do Kaggle NÃO são versionados
├── data/                # coloque aqui o cs-training.csv
├── notebooks/           # (opcional) notebook de estudo, com as saídas limpas
└── figuras/
    └── curva_calibracao.png   # gerada pelo main.py
```

## Como rodar

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
# baixe o cs-training.csv do Kaggle e coloque em data/
python main.py
```

O script também reconhece `inadimplencia/data/cs-training.csv` caso o arquivo
esteja nessa pasta.

Para abrir o notebook ou rodar testes, use `pip install -r requirements-dev.txt`.

Desenvolvido com Python 3.12. A execução leva de alguns segundos a poucos minutos, dependendo da máquina.

## O que descobri, etapa por etapa

### 1. Exploração dos dados
- **Desbalanceamento:** 139.974 clientes sem calote (93,3%) e 10.026 com calote (6,7%).
- **Valores ausentes:** `MonthlyIncome` 29.731 (19,82%) e `NumberOfDependents` 3.924 (2,62%).
- **Ausência carrega informação?** Calote de **5,61%** com renda ausente contra **6,95%** com renda preenchida. Por isso o imputador cria uma coluna indicadora de ausência (a árvore de profundidade 6 acabou não usando essa coluna, importância 0).
- **Valores estranhos:** `age` = 0 (1 cliente), `DebtRatio` até 329.664 (mediana ≈ 0,37), `RevolvingUtilizationOfUnsecuredLines` até 50.708. **Hipótese:** com renda ausente, o `DebtRatio` vira a dívida bruta (27.904 dos 29.731 sem renda têm `DebtRatio` diferente de 0 ou 1, com média 1.782,95).
- **Uso do limite de crédito × calote:**

| Faixa de uso | Clientes | Taxa de calote |
|---|---|---|
| ≤ 1 | 146.679 | 5,99% |
| > 1 e ≤ 2 | 2.950 | 40,10% |
| > 2 e ≤ 5 | 117 | 29,06% |
| > 5 | 254 | 7,87% |

  As faixas com poucos clientes oscilam; a de 40% é grande o bastante (2.950) para o sinal ser confiável. **Hipótese:** valores acima de 5 são erro de registro.

### 2. Divisão treino/validação
80/20 com `stratify`: 120.000 e 30.000 clientes, **6,68% de calotes nos dois**. A divisão vem **antes** de qualquer preenchimento, para evitar vazamento de dados.

### 3. Baseline
"Ninguém dá calote": acurácia **0,9332**, recall **0**, precisão **indefinida** (0/0). É a régua: um modelo útil precisa ganhar dele em recall e PR-AUC, não em acurácia.

### 4. Regressão logística (notebook de estudo)
- Sem escalar as variáveis: `ConvergenceWarning`, recall 0,0165 e precisão 0,5238 (corte 0,5).
- Com `StandardScaler`: recall 0,0454 e precisão 0,5833, ROC-AUC 0,7140 e PR-AUC 0,2441.
- Só 156 dos 30.000 clientes passavam de 0,5 de probabilidade (máximo 0,9920). Com 6,7% de calotes, **o corte padrão de 0,5 é alto demais** para essa base.
- Efeito do limiar na validação (custos fictícios):

| Limiar | Recall | Precisão | Custo fictício |
|---|---|---|---|
| 0,5 | 0,0454 | 0,5833 | R$ 19.205.000 |
| 0,2 | 0,1701 | 0,4400 | R$ 17.074.000 |
| 0,1 | 0,4284 | 0,2309 | R$ 14.322.000 |
| 0,05 | 0,7746 | 0,0958 | R$ 19.181.000 |
| 0,025 | 0,9382 | 0,0682 | R$ 26.945.000 |
| 0,01 | 0,9865 | 0,0662 | R$ 28.162.000 |

  Baixar o limiar troca precisão por recall. Em 0,01 a precisão (6,62%) é quase igual à proporção de calotes: o modelo marca praticamente todo mundo. **Limitação desta etapa:** o limiar foi escolhido olhando a validação, o que deixa o custo otimista. Foi refeito na etapa 7.

### 5. Árvore de decisão e sobreajuste
- **Sem limite de profundidade:** ROC-AUC 1,0000 no treino e **0,6096** na validação (decorou o treino).
- **Profundidade 4:** 0,8271 (treino) e 0,8260 (validação).

### 6. Profundidade por validação cruzada (5 partes, só no treino)

| Profundidade | Média ROC-AUC | Desvio |
|---|---|---|
| 2 | 0,7766 | 0,0058 |
| 3 | 0,8017 | 0,0121 |
| 4 | 0,8245 | 0,0097 |
| 5 | 0,8408 | 0,0073 |
| **6** | **0,8445** | 0,0057 |
| 8 | 0,8401 | 0,0073 |
| 10 | 0,8117 | 0,0082 |

Profundidade 6 tem a maior média, mas as profundidades 5 a 8 ficam dentro de um desvio padrão uma da outra: é um platô, não uma vitória clara. Conferida **uma vez** na validação: ROC-AUC **0,8456**.

### 7. Limiar escolhido sem olhar a validação
Usei `cross_val_predict` para obter, para cada cliente do treino, uma probabilidade feita por um modelo que não o viu. Custo fictício no treino (120.000 clientes): menor em **0,1** (R$ 42.940.000), quase empatado com 0,08 (R$ 43.059.000). Isso bate com o corte teórico `1.000 / (1.000 + 10.000) ≈ 0,09`, que vale se as probabilidades forem bem calibradas. Aplicado uma vez na validação, o resultado é o da tabela do início.

### 8. Análise de erros (quem o modelo deixa passar)
- Os 750 caloteiros perdidos têm **zero atrasos** na mediana e uso do limite de ≈ 0,52, contra atrasos de 1 e uso de ≈ 0,95 nos pegos. Idade, renda, `DebtRatio` e dependentes quase não mudam entre os dois grupos.
- Fração **sem nenhum atraso registrado:** pegos **0,80%**, perdidos **84,13%**, bons pagadores **83,24%**.
- **Interpretação:** perdidos e bons pagadores se parecem nas colunas de atraso. Em contas a partir dos números acima (confira no código), cerca de 1 em cada 3 caloteiros da validação não tem atraso algum, e o modelo quase só pega quem tem. **Hipótese:** o limite está nos dados (essas colunas não carregam o sinal), e não só no modelo.

### 9. Calibração
![Curva de calibração](figuras/curva_calibracao.png)

A curva acompanha a diagonal até ≈ 0,65 e perto do limiar de 0,1 os pontos ficam próximos dela, o que é **consistente** com o corte teórico. Acima de ≈ 0,7 a árvore é otimista. **Hipótese:** esses pontos têm poucos clientes e oscilam (o gráfico não mostra o tamanho de cada faixa).

### 10. Importância das variáveis (árvore, profundidade 6)

| Variável | Importância |
|---|---|
| `NumberOfTimes90DaysLate` | 0,5937 |
| `RevolvingUtilizationOfUnsecuredLines` | 0,1717 |
| `NumberOfTime60-89DaysPastDueNotWorse` | 0,1125 |
| `NumberOfTime30-59DaysPastDueNotWorse` | 0,0805 |
| demais variáveis | < 0,02 cada |

Isso mede **quanto a árvore usou** cada variável, não o efeito causal. Os indicadores de ausência tiveram importância 0.

### 11. Comparação justa com a logística
Com validação cruzada e variando a regularização C (0,01 a 10), a logística ficou em ≈ **0,693–0,694** de ROC-AUC, contra **0,8445** da árvore. **Hipótese não testada:** a logística sofre mais com outliers e com padrões não lineares (como a faixa de 40% de calote). Decisão sobre outliers: mantidos, porque árvores decidem por cortes de ordem e extremos pesam pouco nelas.

## Problemas encontrados e como foram resolvidos

**Técnicos**
- **Notebook não abria** (`Failed to start the Kernel ... spawn UNKNOWN`): o Windows (Controle de Aplicativo) bloqueou o `python.exe` do `.venv` antigo. Recriar o `.venv` com o Python 3.12 instalado e reinstalar `pandas`, `scikit-learn` e `ipykernel` resolveu. O código e os dados não foram afetados.
- **`ConvergenceWarning` na regressão logística:** variáveis em escalas muito diferentes. Resolvido com `StandardScaler` dentro do Pipeline.
- **`UndefinedMetricWarning` na precisão do baseline:** 0/0, porque o modelo nunca prevê calote. O scikit-learn mostra 0,0 por convenção; no relatório a precisão é **indefinida**.

**De raciocínio (o que aprendi errando)**
- Acurácia de 93% parecia boa; era o modelo que não pega nenhum caloteiro.
- Escolher o limiar olhando a validação infla o resultado. Passei a escolher no treino, com previsões fora da amostra.
- ROC-AUC mede a **ordenação**; calcular com previsões 0/1 em vez de probabilidades joga fora informação (0,6631 em vez de 0,7140 na logística) por causa dos empates.
- Chamar PR-AUC de "precisão" e confundir **pontos percentuais** com variação relativa (a precisão caiu 35 pontos, uns 60% do valor original).
- Fórmulas sem parênteses (`VP/VP + FP`) dão o resultado errado em código.
- Exagerar na conclusão: dizer "comprova" ou "campeã" quando a diferença entre profundidades era menor que o desvio.

## Limitações

- Dados de 2011 e de uma competição; o comportamento de crédito atual pode ser diferente.
- Custos **fictícios**: o limiar ótimo real depende dos custos reais da instituição.
- A exploração inicial usou os 150.000 clientes **antes** da divisão. Isso não passa estatísticas ao modelo, mas pode ter influenciado decisões (como criar o indicador de ausência).
- Uma única divisão treino/validação, e a validação já foi usada antes em outras comparações, então ainda pode haver leve otimismo. Um conjunto de teste novo, nunca olhado, daria um número final mais honesto.
- Sem variáveis que capturem um choque financeiro recente; cerca de 1 em cada 3 caloteiros não tem atraso algum e quase não é pego.
- Não foi tratado o `age` = 0 nem os valores absurdos (decisão: manter e documentar).
- Resultados da árvore de profundidade 6 não foram testados em outros conjuntos de dados.

## Próximos passos

- Testes automatizados simples (proporção do split, ausência de `NaN` após o imputador, função de custo).
- Conjunto de teste final separado e nunca olhado.
- Testar tratamento de outliers e outros modelos (por exemplo, florestas e gradient boosting).
- Repetir o processo com o dataset *Home Credit Default Risk*.

## Como este projeto foi feito

Projeto de aprendizado construído de forma incremental, com apoio de um tutor de IA (explicações, revisão e parte do código). Executei o código e conferi os resultados; todos os números vêm da execução.

## Referências

- Competição *Give Me Some Credit* — Kaggle.
- Documentação do scikit-learn: `Pipeline`, `SimpleImputer`, `cross_val_score`, `cross_val_predict`, `CalibrationDisplay`, métricas de classificação.
