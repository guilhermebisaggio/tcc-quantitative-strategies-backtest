# TCC — Backtesting de Estratégias Quantitativas em Diferentes Janelas Temporais

## Objetivo do código

Cada estratégia (Markowitz e Trend Following) é um **modelo com parâmetros fixos**. O backtest simula um investidor que, em cada data de decisão, usa o modelo **apenas com os dados disponíveis até aquele dia** e aplica os pesos aos retornos seguintes.

Os resultados de cada janela de avaliação (horizontes de 1, 3 e 5 anos a partir de 11/02/2021, Covid e bull market) são comparados entre si e com as referências: 1/N, Ibovespa, CDI e o oráculo.

## Arquivos

```
tcc-quantitative-strategies-backtest/
├── main.py, markowitz.py, trend_following.py, backtest.py   módulos principais
├── Auxiliares/    módulos de apoio (dados, universo, métricas, gráficos, planilhas, gerencial)
│   └── dados_cache/   cache dos downloads (B3, Yahoo, BCB), criado na primeira execução
├── Estudos/       estudos de apoio às escolhas metodológicas
│   ├── convergencia.py        número de simulações n (chamado pelo main.py)
│   └── Aluguel_BTC/           aluguel_btc.py e o cache dos PDFs do BDI (pdfs_bdi/)
├── Output/        arquivos Excel gerados, criado na primeira execução
└── Gráficos/      figuras em PNG (com SALVAR_GRAFICOS = True), em subpastas por tipo
```

| Arquivo | Função |
|---|---|
| `main.py` | Parâmetros do experimento (janelas, universo, parâmetros dos modelos, regra de sinais, rebalanceamento, custos) e chamada das etapas. |
| `trend_following.py` | Modelo de Trend Following (médias móveis de 21 e 126 pregões, diferença entre elas, slope de 5 pregões, sinais) e o histórico diário de posições. Regra de sinais: a de **intensidade** (especificação principal desde 12/11: o lado da posição segue o estado atual das médias e o slope define o tamanho). A de **antecipação** (regra original do autor) continua em `REGRAS_SINAIS` para o estudo do anexo. Pesos na escala 1/N (`escala_pesos`). |
| `markowitz.py` | Modelo de Markowitz por simulação (semente fixa por janela, n = 1.000.000, pesos entre 0% e 25%). A carteira ótima é a média dos pesos das q% melhores carteiras simuladas (q = 0,01%). |
| `backtest.py` | Motor único de backtest: datas de decisão (mensais ou, no Trend Following, a cada mudança de sinal), simulação da carteira (caixa remunerado pelo CDI, aluguel das posições vendidas, custo de transação, giro) e funções por estratégia (Markowitz, Trend Following, 1/N, oráculo, índice). |
| `Auxiliares/dados.py` | Downloads e tratamento: carteira atual do Ibovespa (B3, candidatos ao universo), preços ajustados, fechamentos e volumes (`yfinance`), CDI diário (API SGS do Banco Central, série 12); recorte por período, tratamento (`ffill`), retornos e alinhamento do CDI aos pregões. Guarda tudo em cache (`Auxiliares/dados_cache/`). Único módulo do fluxo principal que acessa a internet. |
| `Auxiliares/cotahist.py` | Universo sem viés de sobrevivência: carteira do Ibovespa vigente em cada data de seleção (`composicao_ibovespa.csv`, com as fontes) e série histórica oficial da B3 (arquivos anuais `COTAHIST_AAAAAA.ZIP` em `Auxiliares/dados_cache/cotahist/`): volume financeiro oficial, encadeamento das mudanças de código da mesma ação (ex.: KROT3 → COGN3) e preço das ações que saíram da bolsa. |
| `Auxiliares/composicao_ibovespa.csv` | Carteiras teóricas do Ibovespa de jan-abr/2017, jan-abr/2020 e jan-abr/2021 (vigentes nas três datas de seleção), com a fonte de cada uma. |
| `Auxiliares/universo.py` | Universo investível de cada janela: as 10 ações com maior volume financeiro médio nos 252 pregões até a data de início, com presença mínima de 95% e uma classe por empresa; ou a carteira manual (`universo_manual`). |
| `Auxiliares/metricas.py` | Métricas de risco e desempenho: retorno acumulado e anualizado, volatilidade, Sharpe (com CDI), máximo drawdown, VaR histórico, beta e correlação com o Ibovespa; giro e custos de transação de cada estratégia. |
| `Auxiliares/graficos.py` | Gráficos (médias móveis, retorno acumulado e drawdown por janela, fronteira eficiente, convergência em n). |
| `Auxiliares/planilhas.py` | Gravação dos resultados em Excel com a formatação padrão do TCC. |
| `Auxiliares/gerencial.py` | Gerencial financeiro (R$): patrimônio das estratégias e referências, extrato consolidado (resultado das ações, rendimento do caixa, aluguel, custos) e gerencial por ativo, por período e na janela inteira. Só reorganiza o extrato do backtest. |
| `Estudos/convergencia.py` | Estudo do número de simulações n: Sharpe e variação dos pesos entre sementes em função de n, teste de saturação com correção de Holm, comparação com a carteira ótima exata (scipy) e regra para fixar n. |
| `Estudos/Aluguel_BTC/aluguel_btc.py` | Taxas de aluguel do BTC (B3), base para a taxa de aluguel adotada. Roda sozinho; o Excel e os PDFs ficam na própria pasta. |

Os módulos são importados como pacotes (ex.: `from Auxiliares.dados import tratar_cotacoes`), a partir da pasta `Códigos`.

## Fluxo

```
dados  →  universo de cada janela  →  modelos (pesos em cada decisão)  →  backtest  →  métricas  →  gráficos
```

- **Universo investível:** em cada janela, as 10 ações mais líquidas na data de início (volume financeiro médio diário = fechamento × quantidade, nos 252 pregões até a primeira data de decisão), entre as ações da carteira do Ibovespa **vigente na data de seleção** (`CANDIDATOS = 'historicos'`, desde 12/11). Exige preço em pelo menos 95% dos pregões e histórico completo; fica só a classe mais líquida de cada empresa. Todas as estratégias usam o mesmo universo dentro da janela. O volume vem da série histórica oficial da B3 (COTAHIST). O preço é o do Yahoo ajustado por proventos quando o código atual da ação existe no Yahoo e confere com a B3 (correlação dos retornos ≥ 0,95); senão, o da COTAHIST, ajustado só por desdobramentos e grupamentos. Ação que sai da bolsa durante a janela é vendida no fechamento do último pregão, e o valor vai para o caixa. `CANDIDATOS = 'atuais'` reproduz o critério anterior (carteira atual do Ibovespa, só Yahoo; arquivos com sufixo `_atuais`).
- **Janela de estimação:** dados passados que o modelo usa em cada decisão. No Markowitz são 252 pregões; no Trend Following, as médias de 21 e 126 pregões e o slope de 5.
- **Janela de avaliação:** período em que o desempenho é medido.
- **Caixa:** o que não está alocado rende CDI (BCB). Se a exposição passa de 100%, o caixa negativo paga CDI.
- **Taxa livre de risco do Markowitz:** em cada decisão, o CDI acumulado na própria janela de estimação.
- **Janelas de avaliação:** horizontes de 1, 3 e 5 anos a partir da mesma data (`data_inicial_horizontes` = 11/02/2021, a mais recente com 5 anos de dados), mais as janelas de regime Covid e bull market. Os três horizontes têm o mesmo universo, a mesma semente e a mesma carteira inicial: o backtest de 1 ano é exatamente o começo do de 3 anos, e este, o começo do de 5 (só o oráculo difere, pois usa os dados de cada horizonte inteiro). Assim, a diferença entre os horizontes mede o efeito de esperar mais, a partir do mesmo ponto de partida. A base de dados termina em 11/02/2026 (`data_fim_dados`, fixa, igual à do cache).
- **Regra de sinais do Trend Following:** `regra_sinais = 'intensidade'` (especificação principal desde 12/11). O lado da posição segue o sinal da diferença entre as médias; o slope define o tamanho (nível máximo quando a tendência se confirma, 75% dele num cruzamento incerto e 50% quando a tendência perde força). `'antecipacao'` (regra original: aposta na reversão quando a tendência perde força e mantém a posição sem sinal novo) fica para o estudo do anexo.
- **Escala dos pesos do Trend Following:** `escala_pesos_tf = '1/N'` (desde 12/11). Os níveis 12%, 9% e 6% da tabela de regras viram 1/N, 0,75/N e 0,5/N, com N = número de ativos: a exposição bruta nunca passa de 100%, como no Markowitz e no 1/N, e não depende do tamanho do universo. `'fixa'` reproduz os pesos de 12%, 9% e 6% por ativo usados até 11/11.
- **Rebalanceamento:** mensal no Markowitz, no 1/N e no oráculo. No Trend Following, a cada mudança de sinal (`rebalanceamento_tf = 'sinal'`): só os ativos cujo sinal mudou são negociados. A opção mensal (`'M'`) continua disponível para comparação. A decisão tomada em t vale a partir de t+1.
- **Custos:** custo de transação de 0,1% do valor negociado em todas as estratégias (`taxa_transacao`), inclusive na montagem da carteira; aluguel de 0,5% a.a. nas posições vendidas do Trend Following (`taxa_aluguel`).
- **Valores financeiros:** o backtest simula a carteira em R$, a partir de `capital_inicial` (R$ 1.000.000, aplicado na 1ª data de decisão de cada janela). Como os custos são proporcionais ao valor, retornos e métricas em % não dependem do capital. O gerencial sai por mês (`frequencia_gerencial = 'M'`; também `'Q'`, `'Y'` ou `'D'`). Despesas (aluguel e custos) têm sinal negativo; compras são positivas e vendas, negativas.
- **Sementes do Markowitz:** 24 nos três horizontes (para seguirem a mesma trajetória), Covid = 20, Bull market = 30.
- **Estudo de convergência:** roda uma vez por decisão inicial distinta; os três horizontes compartilham a mesma (rótulo `1 ano / 3 anos / 5 anos`).
- **Oráculo:** Markowitz estimado com os dados da própria janela de avaliação, com retorno e CDI anualizados no Sharpe.
- As etapas podem ser ligadas e desligadas pelas variáveis `EXECUTAR_...` no início de `main.py`.
- **Universo automático ou carteira manual:** `UNIVERSO_AUTOMATICO = True` usa o ranking de liquidez (especificação principal). Com `False`, todas as estratégias usam `carteira_manual`: uma lista (a mesma carteira em todas as janelas) ou um dicionário `{janela: lista}`, com ou sem `.SA`. O código confere se cada ativo tem histórico na janela de liquidez (erro, se não tiver) e avisa se a presença nos pregões for menor que 95%. Ativos que não estão no cache são baixados e acrescentados a ele, sem alterar os dados já salvos. Os arquivos de saída ganham o sufixo `_manual`.
- **Exibição dos gráficos:** `GRAFICOS = True` exibe os gráficos ao final (`plt.show()`); com `False`, não exibe.
- **Gráficos por ativo do Trend Following:** dormentes por padrão (`PLOTAR_TF_POR_ATIVO = False`); a análise exploratória continua imprimindo os sinais.

## Padrão dos gráficos

| Série | Cor | Traço |
|---|---|---|
| Markowitz | azul-marinho `#2B5094` | contínuo |
| Trend Following | azul `#3E95E6` | contínuo |
| 1/N | âmbar `#D98E04` | contínuo |
| Oráculo (Markowitz ex post) | verde-escuro `#1F7A4D` | tracejado |
| Ibovespa | cinza `#A3A8AE` | contínuo |
| CDI | grafite `#2B2F36` | pontilhado |

Janelas (gráfico de convergência): 1 ano azul, 3 anos azul-marinho, 5 anos grafite, Covid âmbar, Bull market verde-escuro. Valores contínuos (Sharpe na fronteira eficiente) usam um gradiente de uma só matiz, do azul-claro ao marinho; a carteira ótima é a estrela âmbar. A paleta foi conferida quanto à distinção entre cores, inclusive para daltonismo; as referências também diferem pelo traço, o que mantém a leitura em impressão em preto e branco.

## Bibliotecas

```
pip install -r requirements.txt
```

## Como executar

Clone o repositório, abra a pasta no VS Code e rode `main.py` (botão "Run Python File"). O `main.py` deve ser executado a partir da raiz do repositório, pois os módulos de `Auxiliares/` e `Estudos/` são importados como pacotes.

### Base de dados dos resultados

Para reproduzir exatamente os resultados da monografia, use a base de dados congelada, em vez de baixar os dados de novo:

1. Baixe `dados_cache.zip` na página de *Releases* do repositório (versão `v1.0`).
2. Descompacte dentro de `Auxiliares/`, de modo que os arquivos fiquem em `Auxiliares/dados_cache/`.
3. (Opcional) Confira a integridade, na raiz do repositório: `sha256sum -c Auxiliares/dados_cache.sha256`.

O arquivo `LEIAME_DADOS.md`, dentro do zip, descreve cada arquivo e sua fonte (Yahoo Finance, B3 e Banco Central do Brasil). A base é disponibilizada só para replicação acadêmica. O Ibovespa (`^BVSP`) não faz parte do cache e é baixado do Yahoo a cada execução. Sem a base congelada, o código baixa tudo de novo, e o preço ajustado do Yahoo, recalculado a cada novo provento, pode levar a números ligeiramente diferentes. Nesse caso, a série histórica da B3 (arquivos anuais `COTAHIST_AAAA.ZIP`, de 2016 em diante) precisa ser baixada no site da B3 e salva em `Auxiliares/dados_cache/cotahist/`.

### Sem a base congelada

Na primeira execução, o código baixa a carteira atual do Ibovespa (B3), os preços e volumes de todos os candidatos (Yahoo) e o CDI (BCB), e guarda tudo em `Auxiliares/dados_cache/`. As execuções seguintes usam o cache, o que congela a base de dados dos resultados. Para atualizar, apague os arquivos do cache. Se a API da B3 estiver fora do ar, baixe o CSV da carteira no site da B3 (página de composição da carteira do Ibovespa, botão Download) e informe o caminho em `arquivo_carteira_b3` no `main.py`.

### Saídas

Os arquivos Excel são salvos em `pasta_saida` (definida no `main.py`; por padrão, a pasta `Output/` ao lado do `main.py`). Com `SALVAR_GRAFICOS = True`, as figuras são gravadas em PNG (300 dpi) em `pasta_graficos` (por padrão, `Gráficos/` ao lado do `main.py`); com `SALVAR_PLANILHAS = False`, os Excel de resultados e do gerencial não são regravados. A execução gera:

- os gráficos, exibidos ao final (com `GRAFICOS = True`);
- `universo.xlsx`, com as ações de cada janela, o ranking de liquidez completo e, com candidatos históricos, a aba `Séries históricas` (caminho de códigos, origem do preço, último pregão e desdobramentos detectados de cada candidato) (gerado sempre, mesmo com todas as etapas `EXECUTAR_...` desligadas);
- `convergencia.xlsx`, com o estudo de convergência e os testes de saturação;
- `resultados_backtest_TF_sinal_intensidade_1N.xlsx` (o nome indica o rebalanceamento, a regra de sinais e a escala dos pesos do TF: por exemplo, `_TF_mensal_antecipacao_1N` ou `_TF_sinal_intensidade_fixa`), com o resumo por janela, o giro e os custos, o universo de cada janela, o ranking de liquidez completo, as tabelas de convergência e os pesos definidos em cada decisão; o resumo traz também o patrimônio final e o resultado em R$;
- `gerencial_TF_sinal_intensidade_1N.xlsx` (mesma regra de nome), com o gerencial financeiro: `Patrimônio` (evolução em R$ das estratégias, do Ibovespa e do CDI), `Gerencial consolidado` (contas de cada período), `Resultado por ativo` (contribuição de cada ação e do caixa na janela, com o total) e `Gerencial por ativo` (contas de cada ação em cada período). Todas as abas têm colunas `Janela` e `Estratégia` para filtrar.

Arquivos gerados com outras regras, outra escala ou outro rebalanceamento do TF têm nomes próprios e não se sobrescrevem.

O `main.py` imprime, para cada janela, o universo selecionado e os candidatos sem histórico na data de seleção. Confira essa lista: uma empresa relevante pode ter ficado de fora por mudança de código de negociação sem histórico no Yahoo.

Com a carteira manual (`UNIVERSO_AUTOMATICO = False`), todos os arquivos acima saem com o sufixo `_manual` (ex.: `resultados_backtest_TF_sinal_intensidade_1N_manual.xlsx`) e não sobrescrevem os do universo automático.
