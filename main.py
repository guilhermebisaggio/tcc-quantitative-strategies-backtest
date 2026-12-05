"""
main.py
Ponto de entrada do projeto: concentra os parâmetros do experimento e chama,
em ordem, dados -> universo -> modelos -> backtest -> métricas -> visualização.

Pergunta do estudo: se cada modelo (com parâmetros fixos) tivesse sido usado em
cada janela de avaliação, usando só a informação disponível à época, qual teria
obtido os melhores resultados? (ver desenho_do_estudo.md)
"""

import os
import pandas as pd
import datetime as dt
import matplotlib.pyplot as plt

# Módulos principais (soltos em Códigos/), de apoio (Auxiliares/) e estudos (Estudos/).
# Rode o main.py a partir da própria pasta Códigos (ex.: "Run Python File" no VS Code).
from Auxiliares.dados import (baixar_cotacoes, recortar_periodo, tratar_cotacoes, baixar_cdi, alinhar_cdi,
                              carteira_ibovespa, baixar_precos_e_volume)
from Auxiliares.universo import selecionar_universo, universo_manual, carteiras_por_janela
from Auxiliares.cotahist import (carregar_composicoes, composicao_na_data, codigos_necessarios, ler_cotahist,
                                 dados_historicos, MUDANCAS_CODIGO)
from trend_following import (calcular_medias_moveis, calcular_posicao, analisar_tendencia,
                             calcular_slope, gerar_sinais, gerar_historico_posicoes)
from markowitz import markowitz
from backtest import (backtest_markowitz, backtest_trend_following, backtest_pesos_iguais,
                      backtest_oraculo, retornos_indice, cdi_no_periodo, datas_de_decisao)
from Estudos.convergencia import estudo_convergencia, teste_saturacao, n_recomendado, corrigir_holm
from Auxiliares.metricas import (montar_comparativo, resumo_desempenho, serie_drawdown, resumo_giro,
                                 correlacao_entre_estrategias)
from Auxiliares.planilhas import salvar_excel
from Auxiliares.gerencial import montar_gerencial
from Auxiliares.graficos import (plotar_medias_moveis, plotar_medias_moveis_recentes,
                                 plotar_retornos_acumulados, plotar_drawdown, plotar_fronteira_eficiente,
                                 plotar_convergencia, salvar_figuras)   # importar graficos já aplica o padrão visual do TCC


# =============================================================================
# 0) Etapas a executar
# =============================================================================
EXECUTAR_TF_EXPLORATORIO = True       # diagnóstico: médias móveis e sinais em uma data
PLOTAR_TF_POR_ATIVO = False            # gráficos de médias móveis de cada ativo (2 por ativo);
                                       # dormentes por padrão (27/10): True para gerá-los
EXECUTAR_MARKOWITZ_DIAGNOSTICO = True  # diagnóstico: fronteira eficiente em uma data de decisão
EXECUTAR_CONVERGENCIA = False          # estudo do número de simulações n (define n antes do backtest)
EXECUTAR_BACKTEST = True               # comparação dos modelos nas janelas de avaliação
EXECUTAR_ORACULO = False               # referência "oráculo" (Markowitz ex post) — entra no trabalho (22/10)
EXECUTAR_ROBUSTEZ_SEMENTES = False     # repete o Markowitz com outras sementes (mais lento)
GRAFICOS = True                        # True: exibe os gráficos ao final (plt.show()); False: não exibe
SALVAR_GRAFICOS = False                # True: grava as figuras em PNG em pasta_graficos (além do plt.show())
SALVAR_PLANILHAS = True                # False: não regrava os Excel de resultados e do gerencial (útil para
                                       # gerar só os gráficos sem apagar abas de etapas desligadas)


# =============================================================================
# 1) Parâmetros
# =============================================================================

# --- Períodos específicos
## Covid-19
start_covid = dt.datetime(2020,2,21) # último pregão antes do carnaval
end_covid = dt.datetime(2020,12,15) # bolsa voltou ao patamar pré pandemia

## Bull Market
start_bull_mkt = dt.datetime(2017,1,20) # período de recuperação da bolsa pós recessão de 2015/16
end_bull_mkt = dt.datetime(2020,2,20)

# --- Janelas de horizonte (decisão de 09/11): a partir da mesma data inicial, a evolução
# de cada modelo em 1, 3 e 5 anos. Os três horizontes têm o mesmo universo, a mesma semente
# e a mesma carteira inicial: o 1 ano é o começo do backtest de 3 anos, e o de 3 anos, o
# começo do de 5 (só o oráculo difere, pois usa os dados de cada horizonte inteiro).
data_inicial_horizontes = dt.datetime(2021,2,11)   # data mais recente com 5 anos de dados na base
horizontes = {'1 ano': 1, '3 anos': 3, '5 anos': 5}   # anos-calendário a partir da data inicial
inicio_h = pd.Timestamp(data_inicial_horizontes)
# 1 ano:  11/02/2021 a 10/02/2022 | 3 anos: 11/02/2021 a 10/02/2024 | 5 anos: 11/02/2021 a 10/02/2026

# --- Janelas de AVALIAÇÃO (backtest): período em que o desempenho é medido, [início, fim)
# Horizontes (mesmo ponto de partida) e regimes de mercado (Covid e bull market)
janelas = {nome: (inicio_h, inicio_h + pd.DateOffset(years=anos)) for nome, anos in horizontes.items()}
janelas['Covid'] = (start_covid, end_covid)
janelas['Bull market'] = (start_bull_mkt, end_bull_mkt)

# --- Universo investível de cada janela
UNIVERSO_AUTOMATICO = True # True: universo dinâmico por ranking de liquidez (especificação principal,
                           #       27/10): em cada janela, as n_ativos ações mais líquidas na data de
                           #       início, entre as que ainda são negociadas (carteira atual do Ibovespa)
                           # False: carteira_manual, escolhida à mão (os arquivos de saída ganham o
                           #        sufixo _manual, para não sobrescrever os do universo automático)

# Universo automático (só com UNIVERSO_AUTOMATICO = True)
n_ativos = 10              # tamanho do universo de cada janela
CANDIDATOS = 'historicos'  # candidatos ao universo automático (decisão de 12/11):
                           # 'historicos' = ações da carteira do Ibovespa VIGENTE na data de seleção
                           #   (Auxiliares/composicao_ibovespa.csv), com volume e preço da série histórica
                           #   oficial da B3 (COTAHIST, em Auxiliares/dados_cache/cotahist/), inclusive de
                           #   empresas que depois saíram da bolsa: elimina o viés de sobrevivência;
                           # 'atuais' = ações da carteira ATUAL do Ibovespa, com dados do Yahoo (até 11/11)
arquivo_carteira_b3 = None # CSV da carteira baixado do site da B3, se a API estiver fora do ar

# Carteira manual (só com UNIVERSO_AUTOMATICO = False): uma lista (a mesma carteira em todas
# as janelas) ou um dicionário {janela: lista}, com ou sem o sufixo '.SA'.
# Abaixo, a carteira fixa usada antes do universo dinâmico (até 27/10).
carteira_manual = ['ITUB4', 'WEGE3', 'PETR4', 'B3SA3', 'PRIO3', 'BBAS3', 'ABEV3', 'BBDC4', 'SUZB3', 'RENT3']
# Exemplo de uma carteira por janela:
# carteira_manual = {'1 ano': [...], '3 anos': [...], '5 anos': [...], 'Covid': [...], 'Bull market': [...]}

# Comuns aos dois modos (no manual, a liquidez é só registrada e o histórico, conferido)
janela_liquidez = 252      # pregões usados para medir a liquidez (mesma janela de estimação do Markowitz)
presenca_minima = 0.95     # preço em pelo menos 95% dos pregões (limiar do Ibovespa)
benchmark = ['^BVSP']      # Ibovespa

# --- Dados: devem começar antes da janela mais antiga com folga para a janela de liquidez
# e de estimação (252 pregões ≈ 1 ano antes do início do bull market, em jan/2017)
data_inicio_dados = '2015-01-01'
# Fim fixo da base de dados (exclusive: inclui 11/02/2026). É o fim dos arquivos do cache
# (dados_cache/*_20150101_20260212.csv): mudar esta data faz o código baixar tudo de novo
data_fim_dados = dt.datetime(2026,2,12)
assert data_fim_dados >= max(fim for inicio, fim in janelas.values()), 'Janela além do fim da base de dados'

# --- Backtest (comum aos modelos)
frequencia_rebalanceamento = 'M'   # mensal (último pregão de cada mês) — Markowitz, 1/N e oráculo
usar_cdi = True                    # CDI (BCB) remunera o caixa e é a taxa livre de risco;
                                   # False = caixa a 0% e cdi fixo de params_mkw (só para testes offline)
taxa_transacao = 0.001   # custo por operação: 0,1% do valor negociado, em todas as estratégias
                         # (emolumentos da B3 de ~0,03% + folga para spread e impacto de preço)
capital_inicial = 1_000_000.0   # R$ aplicados na 1ª data de decisão de cada janela (gerencial financeiro);
                                # não muda retornos nem métricas em %, só a escala dos valores em R$
frequencia_gerencial = 'M'      # períodos do gerencial: 'M' mensal, 'Q' trimestral, 'Y' anual, 'D' diário

# --- Trend Following (parâmetros definitivos, 27/10)
janela_curta = 21    # média móvel curta: 21 pregões ≈ 1 mês
janela_longa = 126   # média móvel longa: 126 pregões ≈ 6 meses
dias = 22            # janela do 1º teste (cruzamentos; só na análise exploratória)
dias2 = 5            # janela do slope (5 dias = 1 semana)
regra_sinais = 'intensidade'  # regra de sinais (ver trend_following.REGRAS_SINAIS):
                              # 'intensidade' = especificação principal (decisão de 12/11): o lado segue
                              #                 as médias e o slope define o tamanho;
                              # 'antecipacao' = regra original do autor, estudo do anexo (12/11): aposta na
                              #                 reversão quando a tendência perde força e mantém a posição
                              #                 quando não há sinal novo
escala_pesos_tf = '1/N'       # escala dos pesos do TF (decisão de 12/11; ver trend_following.fator_escala):
                              # '1/N'  = níveis de 1/N, 0,75/N e 0,5/N (exposição bruta <= 100%, como os demais);
                              # 'fixa' = 12%, 9% e 6% por ativo (até 11/11; exposição bruta de até 12% x N)
params_tf = dict(janela_curta=janela_curta, janela_longa=janela_longa, dias2=dias2, regra_sinais=regra_sinais,
                 escala_pesos=escala_pesos_tf)
rebalanceamento_tf = 'sinal'  # 'sinal' a cada mudança de sinal (especificação principal, 27/10);
                              # 'M' = mensal, como os demais (mantido como comparação)
taxa_aluguel = 0.005   # aluguel das posições vendidas: 0,5% a.a. Valor de segurança, acima da
                       # média das taxas do tomador no BTC da B3 (aluguel_btc.py), que cobre
                       # também outros custos operacionais do tomador

# Análise exploratória (uma data; usa o universo dos horizontes, selecionado em 10/02/2021)
data_inicial_expl = '2022-12-02'
data_final_expl = '2023-11-03'
janela_exploratoria = '3 anos'

# --- Markowitz
lookback_markowitz = 252   # janela de ESTIMAÇÃO: pregões usados em cada decisão (definitivo, 22/10)
semente = 42               # semente fixa -> resultados reproduzíveis (diagnóstico e padrão)
# Uma semente fixa por janela de avaliação (escolha do autor, 22/10). Os horizontes de 1, 3 e
# 5 anos usam a mesma semente (a do antigo 5 anos), para seguirem a mesma trajetória (09/11)
semente_horizontes = 24
sementes_janela = {**{nome: semente_horizontes for nome in horizontes}, 'Covid': 20, 'Bull market': 30}
fracao_topo = 0.0001       # q = 0,01%: carteira ótima = média das melhores q% carteiras simuladas
params_mkw = dict(sims=1000000, max_vol=1, under_weight=0, top_weight=0.25, cdi=.15, seed=semente,
                  fracao_topo=fracao_topo)
# top_weight=.25: no máximo 25% em um ativo (evita concentração); under_weight=0: sem mínimo
# cdi=.15 só é usado se usar_cdi = False; com CDI, cada decisão usa o CDI da própria janela de estimação
sementes_robustez = [1, 2, 3, 4, 5]

# Estudo de convergência (número de simulações n)
grade_n = [1000, 3000, 10000, 30000, 100000, 300000, 1000000]
sementes_convergencia = list(range(1, 21))   # 20 repetições independentes
tolerancia_pesos = 0.01    # ε: variação aceitável dos pesos entre sementes (1 p.p.)
usar_n_recomendado = False # n fixado em 1.000.000 (decisão de 21/10); True: usa o n do estudo

# Diagnóstico: fronteira eficiente na decisão desta data (usa o universo do bull market)
data_diagnostico_mkw = start_bull_mkt
janela_diagnostico_mkw = 'Bull market'

# --- Saída: pasta dos arquivos Excel (formatação padrão em planilhas.py)
# Pasta Output/ ao lado do main.py (criada na primeira execução)
pasta_saida = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Output')
# Figuras em PNG (300 dpi), em subpastas por tipo (Backtest, Markowitz, Convergência,
# Trend Following); o nome do arquivo é o título do gráfico (ex.: 'Retorno acumulado — 5 anos.png')
# Pasta Gráficos/ ao lado do main.py (criada ao salvar as figuras)
pasta_graficos = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Gráficos')
# Sufixo do universo: '' (automático com candidatos históricos), '_atuais' (carteira atual do
# Ibovespa, até 11/11) ou '_manual'. Os cenários não se sobrescrevem
sufixo_universo = ('_manual' if not UNIVERSO_AUTOMATICO else '' if CANDIDATOS == 'historicos' else '_atuais')
arquivo_convergencia = os.path.join(pasta_saida, f'convergencia{sufixo_universo}.xlsx')
arquivo_universo = os.path.join(pasta_saida, f'universo{sufixo_universo}.xlsx')
# O nome indica o rebalanceamento, a regra de sinais e a escala dos pesos do TF, para os cenários
# não se sobrescreverem (ex.: resultados_backtest_TF_sinal_intensidade_1N.xlsx; '_fixa' na escala antiga)
sufixo_escala = '_1N' if escala_pesos_tf == '1/N' else f'_{escala_pesos_tf}'
sufixo_tf = (f"TF_{'mensal' if rebalanceamento_tf == 'M' else rebalanceamento_tf}_{regra_sinais}"
             f"{sufixo_escala}{sufixo_universo}")
arquivo_gerencial = os.path.join(pasta_saida, f'gerencial_{sufixo_tf}.xlsx')
arquivo_resultados = os.path.join(pasta_saida, f'resultados_backtest_{sufixo_tf}.xlsx')


# =============================================================================
# 2) Dados (um único download para todos os candidatos, modelos e janelas)
# =============================================================================
if UNIVERSO_AUTOMATICO:
    # Candidatos: carteira atual do Ibovespa (B3)
    candidatos, data_carteira_b3 = carteira_ibovespa(arquivo_carteira_b3)
else:
    # Candidatos: só os ativos da carteira manual (de todas as janelas)
    carteiras_manuais = carteiras_por_janela(carteira_manual, janelas)
    candidatos = list(dict.fromkeys(t for lista in carteiras_manuais.values() for t in lista))
    data_carteira_b3 = None
dados_yahoo = baixar_precos_e_volume(candidatos, data_inicio_dados, data_fim_dados)
precos_brutos = dados_yahoo['ajustado']          # sem tratamento: NaN = pregão sem negócio
cotacoes = tratar_cotacoes(precos_brutos)

# Candidatos históricos: carteira do Ibovespa vigente em cada data de seleção + COTAHIST (B3)
historico_universo = {}   # janela -> (dados no formato do ranking, diagnóstico das séries, carteira)
if UNIVERSO_AUTOMATICO and CANDIDATOS == 'historicos':
    composicoes = carregar_composicoes()
    selecao = {}
    for nome, (inicio, fim) in janelas.items():
        data_selecao = datas_de_decisao(cotacoes.index, inicio, fim, frequencia_rebalanceamento)[0]
        codigos, carteira = composicao_na_data(composicoes, data_selecao)
        selecao[nome] = (data_selecao, codigos, carteira)
    todos = sorted({c for _, codigos, _ in selecao.values() for c in codigos})
    extraido = ler_cotahist(codigos_necessarios(todos))
    # Yahoo dos códigos atuais (fim das cadeias de mudança de código): preço ajustado por proventos
    finais = sorted({f'{c}.SA' for c in codigos_necessarios(todos)} - set(candidatos))
    yahoo_finais = baixar_precos_e_volume(list(candidatos) + finais, data_inicio_dados, data_fim_dados)['ajustado']
    for nome, (data_selecao, codigos, carteira) in selecao.items():
        inicio_liquidez = cotacoes.index[cotacoes.index <= data_selecao][-janela_liquidez]
        dados_janela, diagnostico = dados_historicos(codigos, inicio_liquidez, data_selecao, cotacoes.index,
                                                     extraido, yahoo_finais)
        diagnostico.insert(0, 'Janela', nome)
        diagnostico.insert(1, 'Carteira do Ibovespa', carteira)
        historico_universo[nome] = (dados_janela, diagnostico, carteira)
cotacoes_bench = tratar_cotacoes(baixar_cotacoes(benchmark, data_inicio_dados, data_fim_dados))

# CDI diário (BCB) convertido em retorno do caixa por pregão
if usar_cdi:
    cdi_diario = baixar_cdi(data_inicio_dados, data_fim_dados)
    retorno_caixa = alinhar_cdi(cdi_diario, cotacoes.index)
else:
    retorno_caixa = 0.0


# =============================================================================
# 3) Universo investível de cada janela (liquidez na data de início ou carteira manual)
# =============================================================================
print(f"Universo: {'automático (ranking de liquidez)' if UNIVERSO_AUTOMATICO else 'carteira manual'}")
universos, rankings, linhas_universo = {}, [], []
for nome, (inicio, fim) in janelas.items():
    # Seleção no fechamento da 1ª data de decisão (último pregão antes do início da janela)
    data_selecao = datas_de_decisao(cotacoes.index, inicio, fim, frequencia_rebalanceamento)[0]
    if UNIVERSO_AUTOMATICO and CANDIDATOS == 'historicos':
        dados_janela = historico_universo[nome][0]
        tickers_janela, ranking = selecionar_universo(dados_janela['negociado'], dados_janela['fechamento'],
                                                      dados_janela['volume'], data_selecao, n_ativos,
                                                      janela_liquidez, presenca_minima)
    elif UNIVERSO_AUTOMATICO:
        tickers_janela, ranking = selecionar_universo(precos_brutos, dados_yahoo['fechamento'],
                                                      dados_yahoo['volume'], data_selecao, n_ativos,
                                                      janela_liquidez, presenca_minima)
    else:
        tickers_janela, ranking = universo_manual(precos_brutos, dados_yahoo['fechamento'],
                                                  dados_yahoo['volume'], carteiras_manuais[nome],
                                                  data_selecao, janela_liquidez, presenca_minima)
    universos[nome] = tickers_janela
    ranking.insert(0, 'Janela', nome)
    ranking.insert(1, 'Data de seleção', data_selecao)
    rankings.append(ranking)
    print(f'Universo — {nome} (seleção em {data_selecao.date()}): {", ".join(tickers_janela)}')

# Candidatos históricos: os preços das ações escolhidas vêm das séries montadas acima (Yahoo
# ajustado quando confere com a B3; senão, COTAHIST), com NaN depois de uma deslistagem
if historico_universo:
    escolhidos = {}
    for nome, tickers_janela in universos.items():
        for t in tickers_janela:
            escolhidos[t] = historico_universo[nome][0]['ajustado'][t]
    precos_brutos = pd.concat([precos_brutos.drop(columns=list(escolhidos), errors='ignore'),
                               pd.DataFrame(escolhidos)], axis=1)
    cotacoes = tratar_cotacoes(precos_brutos)
    tabela_series = pd.concat([d for _, d, _ in historico_universo.values()], ignore_index=True)
    tabela_series['Selecionado'] = [c in universos[j] for j, c in zip(tabela_series['Janela'],
                                                                    tabela_series['Código'])]
    fim_janela = tabela_series['Janela'].map({nome: pd.Timestamp(fim) for nome, (_, fim) in janelas.items()})
    encerradas = tabela_series[tabela_series['Selecionado'] & tabela_series['Fim da série'].str.startswith('fim')
                               & (pd.to_datetime(tabela_series['Último pregão']) < fim_janela)]
    print('Ações escolhidas que deixam de ser negociadas (a posição é vendida no último pregão):')
    for _, linha in encerradas.iterrows():
        print(f"  {linha['Janela']}: {linha['Código']} — último pregão {linha['Último pregão']} ({linha['Fim da série']})")
    print('Origem do preço das ações escolhidas:')
    print(tabela_series[tabela_series['Selecionado']]['Origem do preço'].str.split(' ').str[0].value_counts().to_string())

tabela_ranking = pd.concat(rankings).reset_index()
tabela_universo = tabela_ranking[tabela_ranking['Selecionado']].drop(columns=['Selecionado', 'Elegível',
                                                                            'Histórico completo',
                                                                            'Motivo da exclusão']
                                                                   ).reset_index(drop=True)
# Candidatos sem histórico: confira se alguma empresa relevante ficou de fora por mudança de código
# (na carteira manual, ativo sem histórico já interrompe a execução em universo_manual)
if UNIVERSO_AUTOMATICO:
    sem_historico = tabela_ranking[tabela_ranking['Motivo da exclusão'].str.startswith('sem histórico')]
    print('Candidatos sem histórico na data de seleção (confira mudanças de código):')
    for nome in janelas:
        lista = sem_historico.loc[sem_historico['Janela'] == nome, 'Ticker']
        print(f'  {nome}: {", ".join(t.replace(".SA", "") for t in lista) or "nenhum"}')

# Salvo à parte, para conferir o universo mesmo com as demais etapas desligadas
abas_universo = [('Universo', tabela_universo, None), ('Ranking liquidez', tabela_ranking, None)]
if historico_universo:
    abas_universo += [('Séries históricas', tabela_series, None)]
salvar_excel(arquivo_universo, abas_universo)
print(f'Salvo em {arquivo_universo}')


# =============================================================================
# 4) Diagnóstico — Trend Following em uma data
# =============================================================================
if EXECUTAR_TF_EXPLORATORIO:
    tickers = universos[janela_exploratoria]
    cotaçao = tratar_cotacoes(recortar_periodo(precos_brutos[tickers], data_inicial_expl, data_final_expl))

    short_rol, long_rol = calcular_medias_moveis(cotaçao, janela_curta, janela_longa)
    if PLOTAR_TF_POR_ATIVO:   # dormente por padrão: 2 gráficos por ativo da carteira
        plotar_medias_moveis(cotaçao, short_rol, long_rol, tickers)
        plotar_medias_moveis_recentes(cotaçao, short_rol, long_rol, tickers, 22)

    posiçao = calcular_posicao(short_rol, long_rol)
    df = analisar_tendencia(posiçao, dias)                      # 1º Teste
    dic_slope, df2 = calcular_slope(posiçao, dias2)
    dic_comp, dic_output = gerar_sinais(df2, dic_slope, tickers, regra_sinais) # 2º Teste

    print(f'Trends para o dia {data_final_expl} (regra de sinais: {regra_sinais})')
    print(dic_comp)
    print(dic_output)


# =============================================================================
# 5) Diagnóstico — Markowitz em uma data de decisão
# =============================================================================
if EXECUTAR_MARKOWITZ_DIAGNOSTICO:
    carteira_diag = universos[janela_diagnostico_mkw]
    historico_mkw = cotacoes[cotacoes.index < pd.to_datetime(data_diagnostico_mkw)].tail(lookback_markowitz)
    params_diag = dict(params_mkw)
    if usar_cdi:
        params_diag['cdi'] = cdi_no_periodo(retorno_caixa, historico_mkw.index[1:])
    resultado_markowitz = markowitz(historico_mkw, carteira_diag, **params_diag)
    print(f'Carteira de Markowitz decidida antes de {pd.to_datetime(data_diagnostico_mkw).date()}:')
    print(resultado_markowitz['port'])
    plotar_fronteira_eficiente(resultado_markowitz, rotular_ativos=True,
                               titulo=f'Fronteira eficiente — {janela_diagnostico_mkw}, decisão de '
                                      f'{historico_mkw.index[-1]:%d-%m-%Y}')


# =============================================================================
# 6) Estudo de convergência — fixa o número de simulações n antes do backtest
# =============================================================================
if EXECUTAR_CONVERGENCIA:
    tabelas_conv, testes_sat = [], []
    params_conv = {k: v for k, v in params_mkw.items() if k in ('max_vol', 'under_weight', 'top_weight', 'cdi')}
    # Primeira data de decisão de cada janela, com a janela de estimação do modelo. Janelas com a
    # mesma decisão inicial e o mesmo universo (os horizontes de 1, 3 e 5 anos) dariam o mesmo
    # estudo: roda uma vez só, com o rótulo de todas elas (ex.: "1 ano / 3 anos / 5 anos")
    decisoes_iniciais = {}
    for nome, (inicio, fim) in janelas.items():
        d = datas_de_decisao(cotacoes.index, inicio, fim, frequencia_rebalanceamento)[0]
        decisoes_iniciais.setdefault((d, tuple(universos[nome])), []).append(nome)

    for (d, carteira_conv), nomes in decisoes_iniciais.items():
        rotulo = ' / '.join(nomes)
        historico = cotacoes.loc[:d].tail(lookback_markowitz)
        if usar_cdi:
            params_conv['cdi'] = cdi_no_periodo(retorno_caixa, historico.index[1:])
        print(f'Convergência — janela {rotulo}, decisão de {d.date()}')
        tabela, sharpe_sementes = estudo_convergencia(historico, list(carteira_conv), grade_n, sementes_convergencia,
                                                      fracao_topo, **params_conv)
        tabela.insert(0, 'Janela', rotulo); tabela.insert(1, 'Data', d)
        teste = teste_saturacao(sharpe_sementes)
        teste.insert(0, 'Janela', rotulo)
        tabelas_conv.append(tabela); testes_sat.append(teste)

    tabela_convergencia = pd.concat(tabelas_conv, ignore_index=True)
    # Correção de Holm: testes das transições de n em todas as datas, avaliados em conjunto
    tabela_saturacao = corrigir_holm(pd.concat(testes_sat, ignore_index=True))
    n_rec, criterio = n_recomendado(tabela_convergencia, tolerancia_pesos, fracao_topo)
    print(tabela_convergencia)
    print(tabela_saturacao)
    print(f'n recomendado: {n_rec:,} ({criterio})')
    plotar_convergencia(tabela_convergencia, tolerancia_pesos)

    # Salvo à parte, para funcionar mesmo com o backtest desligado
    salvar_excel(arquivo_convergencia, [('Convergência', tabela_convergencia, None),
                                        ('Saturação', tabela_saturacao, None)])
    print(f'Salvo em {arquivo_convergencia}')

    if usar_n_recomendado:
        params_mkw['sims'] = n_rec


# =============================================================================
# 7) Backtest — comparação dos modelos em cada janela de avaliação
# =============================================================================
if EXECUTAR_BACKTEST:
    resultados = {}
    referencias = {}   # Ibovespa e CDI de cada janela (patrimônio comparado do gerencial)
    resumos = []
    giros = []
    correlacoes = []
    print(f'Trend Following: rebalanceamento {rebalanceamento_tf}, regra de sinais {regra_sinais}, '
          f'escala dos pesos {escala_pesos_tf}')
    print(f'Custo de transação: {taxa_transacao:.2%} por operação; aluguel: {taxa_aluguel:.2%} a.a.')
    for nome, (inicio, fim) in janelas.items():
        print(f'Backtest — janela {nome}: {pd.to_datetime(inicio).date()} a {pd.to_datetime(fim).date()} (exclusive)')
        carteira = universos[nome]
        params_mkw_janela = dict(params_mkw, seed=sementes_janela.get(nome, semente))

        # Sinal diário do Trend Following para os ativos da janela (cada dia usa só dados até
        # aquele dia), a partir do início da janela de liquidez: todos têm preço desde lá
        data_selecao = datas_de_decisao(cotacoes.index, inicio, fim, frequencia_rebalanceamento)[0]
        inicio_historico = cotacoes.index[cotacoes.index <= data_selecao][-janela_liquidez]
        historico_posicoes_tf = gerar_historico_posicoes(cotacoes.loc[inicio_historico:, carteira],
                                                         carteira, **params_tf)

        res = {
            'Markowitz': backtest_markowitz(cotacoes, carteira, inicio, fim, lookback_markowitz,
                                            frequencia_rebalanceamento, retorno_caixa, taxa_transacao,
                                            capital_inicial=capital_inicial, **params_mkw_janela),
            'Trend Following': backtest_trend_following(historico_posicoes_tf, cotacoes, inicio, fim,
                                                        rebalanceamento_tf, retorno_caixa, taxa_aluguel,
                                                        taxa_transacao, capital_inicial=capital_inicial),
            '1/N': backtest_pesos_iguais(cotacoes, carteira, inicio, fim,
                                         frequencia_rebalanceamento, retorno_caixa, taxa_transacao,
                                         capital_inicial=capital_inicial),
        }
        if EXECUTAR_ORACULO:
            res['Oráculo (Markowitz ex post)'] = backtest_oraculo(cotacoes, carteira, inicio, fim,
                                                                 frequencia_rebalanceamento, retorno_caixa,
                                                                 taxa_transacao, capital_inicial=capital_inicial,
                                                                 **params_mkw_janela)
        resultados[nome] = res

        retornos_janela = {estrategia: r['retornos'] for estrategia, r in res.items()}
        retornos_ibov = retornos_indice(cotacoes_bench, inicio, fim)
        retornos_janela['Ibovespa'] = retornos_ibov
        if usar_cdi:
            retornos_janela['CDI'] = retorno_caixa.reindex(res['Markowitz']['retornos'].index)
        referencias[nome] = {k: v for k, v in retornos_janela.items() if k in ('Ibovespa', 'CDI')}

        resumo = resumo_desempenho(retornos_janela,
                                   retorno_caixa if usar_cdi else None,
                                   retornos_ibov)
        # Valores financeiros: o mesmo capital inicial aplicado em cada estratégia e referência
        resumo['Patrimônio final (R$)'] = capital_inicial * (1 + resumo['Retorno acumulado'])
        resumo['Resultado (R$)'] = resumo['Patrimônio final (R$)'] - capital_inicial
        resumo.insert(0, 'Janela', nome)
        resumos.append(resumo)

        # Correlação dos retornos diários entre as estratégias e o Ibovespa (16/11/2026)
        correlacao = correlacao_entre_estrategias(retornos_janela)
        correlacao.insert(0, 'Janela', nome)
        correlacoes.append(correlacao)

        # Giro e custos de transação de cada estratégia
        giro = resumo_giro(res)
        giro.insert(0, 'Janela', nome)
        giros.append(giro)

        comparativo = montar_comparativo(retornos_janela)
        # Só no maior horizonte (5 anos): linhas verticais no fim dos horizontes menores (1 e 3
        # anos), que são o começo da mesma trajetória. Assim, um gráfico de retorno acumulado e
        # um de drawdown cobrem os três horizontes (o oráculo do gráfico é o do maior horizonte)
        maior_horizonte = max(horizontes, key=horizontes.get)
        marcos = ({h: janelas[h][1] for h in horizontes if h != maior_horizonte}
                  if nome == maior_horizonte else None)
        plotar_retornos_acumulados(comparativo, titulo=f'Retorno acumulado — {nome}', marcos=marcos)
        plotar_drawdown(serie_drawdown(pd.DataFrame(retornos_janela)), titulo=f'Drawdown — {nome}',
                        marcos=marcos)

    tabela_resumo = pd.concat(resumos)
    tabela_giro = pd.concat(giros)
    tabela_correlacoes = pd.concat(correlacoes, ignore_index=True)
    print(tabela_resumo)
    print(tabela_giro)

    # Robustez: o resultado do Markowitz depende da semente do sorteio?
    if EXECUTAR_ROBUSTEZ_SEMENTES:
        linhas = []
        for nome, (inicio, fim) in janelas.items():
            for s in sementes_robustez:
                params_s = dict(params_mkw, seed=s)
                r = backtest_markowitz(cotacoes, universos[nome], inicio, fim, lookback_markowitz,
                                       frequencia_rebalanceamento, retorno_caixa, taxa_transacao, **params_s)
                linha = resumo_desempenho({'Markowitz': r['retornos']}).iloc[0]
                linhas.append({'Janela': nome, 'Semente': s, **linha.to_dict()})
        tabela_sementes = pd.DataFrame(linhas)
        print(tabela_sementes.groupby('Janela').agg(['min', 'max']))

    # Arquivo de saída: resumo, universo de cada janela e pesos definidos em cada decisão
    # (formatação em planilhas.py)
    abas = [('Resumo', tabela_resumo, None), ('Giro e custos', tabela_giro, None),
            ('Correlações', tabela_correlacoes, None),
            ('Universo', tabela_universo, None), ('Ranking liquidez', tabela_ranking, None)]
    if historico_universo:
        abas += [('Séries históricas', tabela_series, None)]
    if EXECUTAR_CONVERGENCIA:
        abas += [('Convergência', tabela_convergencia, None), ('Saturação', tabela_saturacao, None)]
    if EXECUTAR_ROBUSTEZ_SEMENTES:
        abas += [('Robustez sementes', tabela_sementes, None)]
    for nome, res in resultados.items():
        abas += [(f'Marko {nome}', res['Markowitz']['pesos_alvo'], '0.0%'),
                 (f'Trend {nome}', res['Trend Following']['pesos_alvo'], '0.00%')]   # 1/N: ex. 3,75%
    if SALVAR_PLANILHAS:
        salvar_excel(arquivo_resultados, abas)
    origem_universo = ('candidatos: carteira do Ibovespa vigente em cada data de seleção'
                       if UNIVERSO_AUTOMATICO and CANDIDATOS == 'historicos'
                       else f'candidatos: carteira do Ibovespa de {data_carteira_b3}' if UNIVERSO_AUTOMATICO
                       else 'universo: carteira manual')
    if SALVAR_PLANILHAS:
        print(f'Salvo em {arquivo_resultados} ({origem_universo})')

    # Gerencial financeiro (R$): consolidado e por ativo, em cada janela e estratégia
    # (capital_inicial aplicado na 1ª data de decisão; ver gerencial.py)
    if SALVAR_PLANILHAS:
        gerencial = montar_gerencial(resultados, referencias, capital_inicial, frequencia_gerencial)
        salvar_excel(arquivo_gerencial, [
            ('Patrimônio', gerencial['patrimonio'], None),
            ('Gerencial consolidado', gerencial['consolidado'], None),
            ('Resultado por ativo', gerencial['resultado_ativos'], None),
            ('Gerencial por ativo', gerencial['por_ativo'], None),
        ])
        capital_br = f'{capital_inicial:,.2f}'.replace(',', 'X').replace('.', ',').replace('X', '.')
        print(f'Gerencial (capital inicial de R$ {capital_br}) salvo em {arquivo_gerencial}')


# =============================================================================
# 8) Visualização
# =============================================================================
# Gravação em PNG antes do plt.show() (depois de fechadas, as janelas podem sair em branco)
if SALVAR_GRAFICOS:
    salvos = salvar_figuras(pasta_graficos)
    print(f'{len(salvos)} gráficos salvos em {pasta_graficos}')

# Com GRAFICOS = False as figuras são montadas, mas não aparecem na tela
if not GRAFICOS:
    pass
else:
    plt.show()
