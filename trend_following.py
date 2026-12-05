"""
trend_following.py
Estratégia de Trend Following baseada no cruzamento de médias móveis
e no coeficiente angular (slope) da diferença entre elas.
Apenas o modelo: não faz download, backtest nem gráficos.

Parâmetros definitivos (27/10/2026): médias móveis simples de 21 e 126 pregões
(≈ 1 e 6 meses, base de 252 pregões por ano) e slope de 5 pregões (1 semana).

Regras de sinais disponíveis (parâmetro `regra_sinais`, ver REGRAS_SINAIS):
- 'intensidade' (especificação principal desde 12/11): o lado da posição segue o
  estado atual das médias; o slope só define o tamanho;
- 'antecipacao' (regra original do autor; estudo do anexo desde 12/11): aposta na
  reversão quando a diferença entre as médias perde força e mantém a posição
  anterior quando não há sinal novo.

Escala dos pesos (parâmetro `escala_pesos`, decisão de 12/11):
- '1/N' (padrão): os níveis da tabela (12%, 9% e 6%) viram 1/N, 0,75/N e 0,5/N,
  com N = número de ativos da carteira. A exposição bruta nunca passa de 100%,
  como no Markowitz e no 1/N, e não depende do tamanho do universo;
- 'fixa': níveis de 12%, 9% e 6% por ativo, como até 11/11 (exposição bruta de
  até 12% x N: 120% com 10 ativos, 240% com 20).
"""

import numpy as np
import pandas as pd


# =============================================================================
# Regras de sinais
# =============================================================================
# Chave: (sinal de D no início da semana, sinal de D hoje, sinal do slope β),
# com D = média curta - média longa. Valor: (descrição, peso do ativo).
# Peso NaN = sem sinal novo: mantém a posição anterior (ffill em gerar_historico_posicoes).
# Combinações fora da tabela (D ou β exatamente zero, ou sem dados) também dão NaN.

# Casos com cruzamento na semana: iguais nas duas regras
CRUZAMENTOS = {
    (+1, -1, +1): ("Ocorreu uma Sell Trend, porém incerta porque a posição está negativa, mas com um Slope positivo", -0.09),
    (-1, +1, -1): ("Ocorreu uma Buy Trend, porém incerta porque a posição está positiva, mas com um Slope negativo", 0.09),
    (+1, -1, -1): ("Ocorreu uma Sell Trend boa porque o Slope é negativo", -0.12),
    (-1, +1, +1): ("Ocorreu uma Buy Trend boa porque o Slope é positivo", 0.12),
}

REGRAS_SINAIS = {
    # Regra de intensidade: o lado é sempre o do sinal de D hoje; o slope define
    # 12% (tendência confirmada), 9% (cruzamento incerto) ou 6% (tendência perdendo força).
    # Nunca fica vendido numa alta (nem comprado numa baixa) e não herda a posição anterior.
    'intensidade': {
        **CRUZAMENTOS,
        (+1, +1, -1): ("Tendência de alta perdendo força", 0.06),
        (-1, -1, +1): ("Tendência de baixa perdendo força", -0.06),
        (+1, +1, +1): ("Tendência de alta confirmada", 0.12),
        (-1, -1, -1): ("Tendência de baixa confirmada", -0.12),
    },
    # Regra de antecipação (original do autor): quando a diferença entre as médias
    # perde força, aposta na reversão antes do cruzamento (±6% contra a tendência);
    # tendência que segue firme não gera sinal novo e mantém a posição anterior.
    'antecipacao': {
        **CRUZAMENTOS,
        (+1, +1, -1): ("Possível Sell Trend", -0.06),
        (-1, -1, +1): ("Possível Buy Trend", 0.06),
        (+1, +1, +1): ("Nenhuma Mudança na Trend", np.nan),
        (-1, -1, -1): ("Nenhuma Mudança na Trend", np.nan),
    },
}

# Nível máximo da tabela de regras: base da conversão para a escala 1/N
PESO_MAXIMO_TABELA = 0.12
ESCALAS_PESOS = ('1/N', 'fixa')


def fator_escala(n_ativos, escala_pesos='1/N'):
    """
    Fator que multiplica os pesos da tabela de regras.

    '1/N'  -> 1 / (0,12 x N): 12% vira 1/N, 9% vira 0,75/N e 6% vira 0,5/N
              (exposição bruta máxima de 100%, qualquer que seja N);
    'fixa' -> 1 (pesos de 12%, 9% e 6% por ativo).
    """
    if escala_pesos not in ESCALAS_PESOS:
        raise ValueError(f"escala_pesos deve ser uma de {list(ESCALAS_PESOS)}, não '{escala_pesos}'")
    if escala_pesos == 'fixa':
        return 1.0
    return 1.0 / (PESO_MAXIMO_TABELA * n_ativos)


def calcular_medias_moveis(cotaçao, janela_curta=21, janela_longa=126):
    """
    Calcula as médias móveis simples curta e longa.

    Retorna
    -------
    (short_rol, long_rol) : tuple[pd.DataFrame, pd.DataFrame]
    """
    long_rol = cotaçao.rolling(janela_longa).mean()
    short_rol = cotaçao.rolling(janela_curta).mean()
    return short_rol, long_rol


def calcular_posicao(short_rol, long_rol):
    """
    Posição = média curta - média longa (positivo indica tendência de alta).

    Retorna
    -------
    pd.DataFrame
    """
    posiçao = short_rol - long_rol
    return posiçao


def analisar_tendencia(posiçao, dias=22):
    """
    1º Teste: identifica cruzamentos de médias nos últimos `dias` pregões
    ('Buy Trend', 'Sell Trend' ou 'Sem Mudança').

    Retorna
    -------
    pd.DataFrame indexado por data.
    """
    dfa = posiçao.tail(dias)
    dfa['Date'] = dfa.index
    dfa = dfa.reset_index(drop = True)
    dfb = dfa.iloc[:,0:-1]
    # dtype=object: necessário no pandas >= 3 para aceitar os rótulos em texto (resultado idêntico ao original)
    df = pd.DataFrame(0 , index = range(len(dfb)), columns = dfb.columns, dtype = object)

    for coluna in df.columns:
        condicao1 = (dfb[coluna] > 0) & (dfb[coluna].shift(1) < 0)
        condicao2 = (dfb[coluna] < 0) & (dfb[coluna].shift(1) > 0)
        condicao3 = ~((dfb[coluna] < 0) ^ (dfb[coluna].shift(1) < 0))
        df.loc[condicao1, coluna] = 'Buy Trend'
        df.loc[condicao2, coluna] = 'Sell Trend'
        df.loc[condicao3, coluna] = 'Sem Mudança'

    df['Date'] = dfa['Date']
    df = df.set_index('Date')
    return df


def calcular_slope(posiçao, dias2=5):
    """
    Coeficiente angular (regressão linear) da posição nos últimos `dias2` pregões.

    Retorna
    -------
    (dic_slope, df2) : slope por ativo e o recorte da posição utilizado.
    """
    df2 = posiçao.tail(dias2)
    dic_slope = {}
    y = np.arange(len(df2))
    for etf in posiçao:
        # Calcular o coeficiente angular
        slope, intercept = np.polyfit(y, df2[etf], 1)
        dic_slope[etf] = slope
    return dic_slope, df2


def gerar_sinais(df2, dic_slope, tickers, regra_sinais='intensidade'):
    """
    2º Teste: combina o sinal da diferença entre as médias (D) no início e no fim
    da semana com o slope (β) para classificar a tendência e definir o peso,
    segundo a regra escolhida (tabelas em REGRAS_SINAIS).

    Parâmetros
    ----------
    regra_sinais : 'intensidade' (principal) ou 'antecipacao' (estudo do anexo).

    Retorna
    -------
    (dic_comp, dic_output) : descrição textual e peso da tabela (±0.06, ±0.09, ±0.12
    ou NaN), antes da escala (ver fator_escala).
    """
    if regra_sinais not in REGRAS_SINAIS:
        raise ValueError(f"regra_sinais deve ser uma de {list(REGRAS_SINAIS)}, não '{regra_sinais}'")
    tabela = REGRAS_SINAIS[regra_sinais]

    first_line = df2.head(1)
    dic_first_line = first_line.to_dict(orient = 'records')[0]
    last_line = df2.tail(1)
    dic_last_line = last_line.to_dict(orient = 'records')[0]
    dic_comp = {} # comparar taxa (slope) com os preços
    dic_output = {}

    for etf in tickers:
        # Sinais (+1, -1 ou 0) de D no início da semana, de D hoje e do slope
        chave = (np.sign(dic_first_line[etf]), np.sign(dic_last_line[etf]), np.sign(dic_slope[etf]))
        if chave in tabela:
            dic_comp[etf], dic_output[etf] = tabela[chave]
        else:
            # Empate (D ou β exatamente zero) ou sem dados: mantém a posição anterior
            dic_comp[etf] = "Indefinido"
            dic_output[etf] = np.nan

    return dic_comp, dic_output


def trend_following(historico, tickers, janela_curta=21, janela_longa=126, dias2=5,
                    regra_sinais='intensidade', escala_pesos='1/N'):
    """
    Modelo de Trend Following para uma data de decisão: recebe apenas o
    histórico de preços disponível até essa data e devolve o sinal (peso) de cada ativo.

    Parâmetros
    ----------
    historico : pd.DataFrame de preços já tratados (dados.tratar_cotacoes), até a data de decisão.
    tickers : list[str]
    janela_curta, janela_longa : janelas das médias móveis.
    dias2 : janela do slope (2º teste).
    regra_sinais : 'intensidade' (principal) ou 'antecipacao' (estudo do anexo).
    escala_pesos : '1/N' (principal; exposição bruta <= 100%) ou 'fixa' (12/9/6% por ativo).

    Retorna
    -------
    dic_output : dict {ticker: peso}; NaN = mantém a posição anterior.
    """
    short_rol, long_rol = calcular_medias_moveis(historico, janela_curta, janela_longa)
    posiçao = calcular_posicao(short_rol, long_rol)

    # Análise do coeficiente angular e 2º Teste (define os pesos).
    # O 1º Teste (analisar_tendencia) não afeta os pesos e fica só na análise exploratória.
    dic_slope, df2 = calcular_slope(posiçao, dias2)
    dic_comp, dic_output = gerar_sinais(df2, dic_slope, tickers, regra_sinais)

    # Escala dos pesos: N = número de ativos da carteira (NaN continua NaN)
    fator = fator_escala(len(tickers), escala_pesos)
    return {etf: peso * fator for etf, peso in dic_output.items()}


def gerar_historico_posicoes(cotacoes, tickers, janela_curta=21, janela_longa=126, dias2=5,
                             regra_sinais='intensidade', escala_pesos='1/N'):
    """
    Aplica o modelo em todos os pregões (sinal diário), cada dia usando apenas
    preços até aquele dia. Sinal NaN mantém a posição anterior (ffill): na regra de
    intensidade, só em casos indefinidos; na de antecipação, também quando a
    tendência segue firme. Antes do primeiro sinal a posição é zero.

    O sinal é diário porque a regra olha a última semana. O backtest (backtest.py)
    lê essa posição nas datas de negociação: a cada mudança de sinal (especificação
    principal) ou no fim de cada mês.

    Parâmetros
    ----------
    cotacoes : pd.DataFrame de preços tratados. Com o universo dinâmico, o main.py
        passa só os ativos da janela, a partir do início da janela de liquidez
        (todos com preço desde a primeira linha).
    regra_sinais : 'intensidade' (principal) ou 'antecipacao' (estudo do anexo).
    escala_pesos : '1/N' (principal; exposição bruta <= 100%) ou 'fixa' (12/9/6% por ativo).

    Retorna
    -------
    backtest_posiçao : pd.DataFrame (pregões x ativos) com a posição-alvo em cada dia.
    """
    # Linhas necessárias para que as últimas `dias2` posições tenham as duas médias
    n_min = janela_longa + dias2 - 1

    dict_trend = {}
    for i in range(n_min - 1, len(cotacoes)):
        # Só as últimas n_min linhas até o dia i (resultado idêntico ao do histórico completo)
        historico = cotacoes.iloc[i + 1 - n_min: i + 1]
        dict_trend[cotacoes.index[i]] = trend_following(historico, tickers, janela_curta, janela_longa, dias2,
                                                        regra_sinais, escala_pesos)

    backtest_posiçao = pd.DataFrame(data = dict_trend)
    backtest_posiçao = backtest_posiçao.T
    backtest_posiçao = backtest_posiçao.reindex(cotacoes.index)
    backtest_posiçao = backtest_posiçao.ffill().fillna(0)
    # Sem preço (antes do início ou depois da deslistagem da ação): posição zero
    backtest_posiçao = backtest_posiçao[tickers].where(cotacoes[tickers].notna(), 0.0)

    # Deslistagem dentro da janela (decisão de 24/11/2026, com o orientador): sem conversão
    # para outro código, a carteira passa a ter N - 1 ativos, e na escala 1/N os pesos das
    # demais são recompostos em 1/(N - 1), 0,75/(N - 1) e 0,5/(N - 1), como no 1/N e no
    # Markowitz. N em cada dia = ativos que ainda serão negociados no pregão seguinte; assim,
    # a recomposição ocorre no fechamento do último pregão da ação que sai, junto com a venda
    # dela (backtest.simular_carteira), e gera uma única negociação nas demais.
    if escala_pesos == '1/N':
        com_preco = cotacoes[tickers].notna()
        ativos_seguinte = com_preco.shift(-1).fillna(com_preco).astype(bool).sum(axis=1)
        ajuste = len(tickers) / ativos_seguinte.where(ativos_seguinte > 0, len(tickers))
        backtest_posiçao = backtest_posiçao.mul(ajuste, axis=0)
    return backtest_posiçao
