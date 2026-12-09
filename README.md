# Predição do risco de evasão nos cursos do IFMG

Classificação do risco de evasão (baixo, médio, alto) dos cursos de graduação do IFMG, 2020–2024,
com dados abertos do [Censo da Educação Superior (INEP)](https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/censo-da-educacao-superior).
Pipeline em Python com DuckDB e scikit-learn. Código do artigo "Análise e Predição da Evasão
Acadêmica no Ensino Superior nos Institutos Federais de Minas Gerais" (IFMG – Campus Sabará, 2026).

## Requisitos

Python 3.13:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # duckdb, pandas, numpy, scikit-learn, matplotlib
```

## Execução

A partir da raiz do repositório, nesta ordem (cerca de 5 minutos no total):

```bash
python -m src.ingestion                  # carrega o CSV em data/analytics.duckdb
python -m src.models.ml_models_train     # cenários de atributos, 5 modelos, importâncias
python -m src.models.run_experiments     # EDA, seleção de atributos, recortes por subgrupo
python -m src.plot_tcc                   # figuras do artigo
```

Semente fixa (42): as métricas são reproduzidas exatamente.

## Estrutura

```
data/raw/            extrato do Censo (IFMG 2020–2024)
data/results/csv/    métricas, previsões fora da amostra, importâncias
data/results/figures*/ figuras
src/ingestion.py, database.py   carga no DuckDB
src/cleaning.py      agregação curso × ano, taxa de evasão, filtro (base ≥ 80)
src/utils.py         atributos, cenários, cortes de risco por quartis
src/models/ml_models_train.py   validação cruzada aninhada agrupada por curso
src/models/run_experiments.py   EDA, seleção de atributos, subgrupos
src/plot_results.py, plot_tcc.py  gráficos
```

## Resultados

238 observações curso × ano (54 cursos). Melhor modelo: Random Forest, cenário completo,
F1-macro 0,606 ± 0,095 e AUC 0,824; com seleção por Informação Mútua, F1-macro 0,652.
Baseline de persistência: 0,439. Detalhes em `data/results/csv/summary_cv_all_models.csv`.

## Licença

MIT.
