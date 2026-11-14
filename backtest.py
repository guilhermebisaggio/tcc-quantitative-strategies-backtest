"""
backtest.py
Motor de backtest único para todas as estratégias.

Protocolo (ver desenho_do_estudo.md):
- em cada data de decisão, o modelo usa só preços até o fechamento daquele dia;
- os pesos valem a partir do pregão seguinte (decisão em t, retorno de t+1);
- rebalanceamento na frequência escolhida (padrão: mensal, no último pregão do mês);
  no Trend Following há também a opção de negociar a cada mudança de sinal;
- entre rebalanceamentos, os pesos flutuam com os preços;
- a parcela não alocada (1 - soma dos pesos) fica em caixa, rendendo o CDI
  (`retorno_caixa`); caixa negativo (exposição acima de 100%) paga o CDI;
- posições vendidas pagam aluguel (taxa anual fixa, cobrada diariamente sobre o
  valor vendido e descontada do caixa);
- a simulação é feita em valores financeiros (R$), a partir de `capital_inicial`,
  e gera um extrato diário consolidado e por ativo (base do gerencial, em gerencial.py);
- ação que deixa de ser negociada na janela (deslistagem ou incorporação) é zerada no
  fechamento do seu último pregão, e o valor vai para o caixa (universo histórico, 12/11);
- toda negociação paga custo de transação proporcional ao valor negociado
  (taxa única para todas as estratégias, inclusive na montagem da carteira inicial);
- no Markowitz, Sharpe = (mu - CDI) / sigma, com mu = média dos retornos diários x 252,
  CDI = média do CDI diário nos mesmos pregões x 252 e sigma = desvio diário x raiz(252)
  (decisão de 12/11; até 11/11 retorno e CDI eram acumulados na janela).
"""

import pandas as pd

from Auxiliares.dados import calcular_retornos, recortar_periodo
from markowitz import markowitz, pesos_markowitz


def datas_de_decisao(pregoes, inicio, fim, frequencia='M'):
    """
    Datas em que o modelo é chamado: o último pregão antes do início da janela
    (carteira inicial) e o último pregão de cada período (mês, por padrão) dentro da janela.

    Parâmetros
    ----------
    pregoes : pd.DatetimeIndex dos pregões disponíveis.
    inicio, fim : limites da janela de avaliação [inicio, fim).
    frequencia : 'M' (mensal), 'Q' (trimestral) etc.

    Retorna
    -------
    pd.DatetimeIndex
    """
    inicio, fim = pd.to_datetime(inicio), pd.to_datetime(fim)
    anteriores = pregoes[pregoes < inicio]
    if len(anteriores) == 0:
        raise ValueError(f'Não há pregões antes de {inicio.date()}: antecipe o início dos dados.')

    dias = pregoes[(pregoes >= inicio) & (pregoes < fim)]
    ultimos_do_periodo = dias.to_series().groupby(dias.to_period(frequencia)).max()
    # Uma decisão no último dia da janela não teria efeito
    ultimos_do_periodo = ultimos_do_periodo[ultimos_do_periodo < dias[-1]]

    return pd.DatetimeIndex([anteriores[-1]]).append(pd.DatetimeIndex(ultimos_do_periodo.values))


def datas_mudanca_sinal(historico_posicoes, inicio, fim):
    """
    Datas de decisão do Trend Following com rebalanceamento por sinal: o último
    pregão antes do início da janela (carteira inicial) e cada pregão da janela em
    que a posição-alvo de algum ativo muda em relação ao pregão anterior.

    Retorna
    -------
    pd.DatetimeIndex
    """
    pregoes = historico_posicoes.index
    carteira_inicial = datas_de_decisao(pregoes, inicio, fim)[:1]
    dias = pregoes[(pregoes >= pd.to_datetime(inicio)) & (pregoes < pd.to_datetime(fim))]

    mudou = historico_posicoes.ne(historico_posicoes.shift(1)).any(axis=1)
    mudancas = dias[mudou.reindex(dias).to_numpy()]
    # Uma decisão no último dia da janela não teria efeito
    mudancas = mudancas[mudancas < dias[-1]]
    return carteira_inicial.append(mudancas)


def simular_carteira(pesos_alvo, cotacoes, inicio, fim, retorno_caixa=0.0, taxa_aluguel=0.0,
                     taxa_transacao=0.0, capital_inicial=1.0):
    """
    Simula a evolução da carteira na janela [inicio, fim), em valores financeiros (R$).

    Parâmetros
    ----------
    pesos_alvo : pd.DataFrame (datas de decisão x ativos) com os pesos definidos em cada decisão.
        NaN = ativo não negociado naquela data (a posição continua flutuando com o preço).
    cotacoes : pd.DataFrame de preços tratados.
    retorno_caixa : retorno do caixa por pregão — pd.Series (CDI alinhado por
        dados.alinhar_cdi) ou número fixo (ex.: 0.0).
    taxa_aluguel : taxa anual de aluguel das ações vendidas a descoberto (ex.: 0.005 = 0,5% a.a.).
        Convertida em taxa por pregão, (1 + taxa) ^ (1/252) - 1, e cobrada sobre o
        valor absoluto das posições vendidas no início de cada dia.
    taxa_transacao : custo por operação, em proporção do valor negociado
        (ex.: 0.001 = 0,1%: emolumentos da B3 + spread/impacto). Cobrado em cada
        compra e em cada venda, inclusive na montagem da carteira inicial, e pago
        no fechamento do dia da negociação; os pesos-alvo valem sobre o patrimônio
        já descontado o custo (ver executar_ordens). Entra no retorno do pregão seguinte.
    capital_inicial : patrimônio aplicado na primeira data de decisão, em R$
        (ex.: 1_000_000). Como todos os custos são proporcionais ao valor, os
        retornos, pesos, giro e custos em % não dependem desse valor; ele só
        define a escala do extrato financeiro.

    Retorna
    -------
    dict com
    - 'retornos' : pd.Series diária da carteira;
    - 'pesos' : pesos diários após a flutuação de preços;
    - 'pesos_alvo';
    - 'giro' : volume negociado em cada decisão, em proporção do patrimônio
      (a 1ª linha é a montagem da carteira inicial);
    - 'custos' : custo de transação pago em cada decisão, em proporção do patrimônio;
    - 'capital_inicial';
    - 'extrato' : pd.DataFrame diário em R$ (1ª linha = montagem da carteira, na
      1ª data de decisão), com patrimônio inicial, resultado das ações, rendimento
      do caixa, aluguel, custos de transação (despesas com sinal negativo),
      patrimônio final, caixa e posições comprada e vendida. Fecha em cada dia:
      patrimônio final = inicial + resultado das ações + caixa + aluguel + custos;
    - 'extrato_ativos' : dict de pd.DataFrame diários (datas x ativos) em R$:
      'posicao_inicial', 'resultado', 'aluguel', 'negociado' (+ compra, - venda),
      'custo' e 'posicao_final'. Fecha em cada ativo:
      posição final = posição inicial + resultado + negociado.
    """
    ativos = pesos_alvo.columns
    retornos = calcular_retornos(cotacoes[ativos]).fillna(0.0)
    dias = retornos.index[(retornos.index >= pd.to_datetime(inicio)) & (retornos.index < pd.to_datetime(fim))]
    zeros = pd.Series(0.0, index=ativos)

    # Carteira inicial: montada no fechamento da primeira data de decisão
    d0 = pesos_alvo.index[0]
    nav = float(capital_inicial)
    valores, caixa, negociado = executar_ordens(pesos_alvo.iloc[0].fillna(0.0), zeros, nav, taxa_transacao)
    giro = {d0: negociado / nav}
    custos = {d0: taxa_transacao * negociado / nav}

    extrato = {d0: _linha_extrato(nav, 0.0, 0.0, 0.0, -taxa_transacao * negociado, caixa, valores)}
    mov = {'posicao_inicial': {d0: zeros}, 'resultado': {d0: zeros}, 'aluguel': {d0: zeros},
           'negociado': {d0: valores - zeros}, 'custo': {d0: -taxa_transacao * (valores - zeros).abs()},
           'posicao_final': {d0: valores}}

    aluguel_diario = (1 + taxa_aluguel) ** (1 / 252) - 1

    # Ações que deixam de ser negociadas na janela (deslistagem, incorporação): a posição é
    # vendida (ou recomprada, se vendida) no fechamento do último pregão, e o ativo fica
    # fora da carteira daí em diante (universo histórico, 12/11/2026)
    ultimo_pregao = cotacoes[ativos].apply(lambda serie: serie.last_valid_index())
    encerram = {a: d for a, d in ultimo_pregao.items() if d is not None and d in dias and d < dias[-1]}
    encerrados = []

    ret_carteira = {}
    pesos_diarios = {}
    for d in dias:
        patrimonio_inicial = caixa + valores.sum()
        posicao_inicial = valores
        # Aluguel do dia sobre o valor vendido a descoberto (pago com o caixa); negativo = despesa
        aluguel_ativos = valores.clip(upper=0.0) * aluguel_diario
        custo_aluguel = -aluguel_ativos.sum()
        # Cada posição (comprada ou vendida) varia com o retorno do seu ativo
        resultado = valores * retornos.loc[d]
        valores = valores + resultado
        rendimento_caixa = caixa * taxa_caixa(retorno_caixa, d)
        caixa = caixa + rendimento_caixa - custo_aluguel
        nav_novo = caixa + valores.sum()

        ret_carteira[d] = nav_novo / nav - 1
        nav = nav_novo
        pesos_diarios[d] = valores / nav

        # Rebalanceamento no fechamento do dia de decisão (e encerramento das ações deslistadas)
        negociado_ativos, custo_dia = zeros, 0.0
        encerrados += [a for a, ultimo in encerram.items() if ultimo == d]
        if d in pesos_alvo.index or any(ultimo == d for ultimo in encerram.values()):
            alvo = pesos_alvo.loc[d].copy() if d in pesos_alvo.index else pd.Series(float('nan'), index=ativos)
            alvo[encerrados] = 0.0
            antes = valores
            valores, caixa, negociado = executar_ordens(alvo, valores, nav, taxa_transacao)
            negociado_ativos = valores - antes
            custo_dia = taxa_transacao * negociado
            giro[d] = negociado / nav
            custos[d] = custo_dia / nav

        extrato[d] = _linha_extrato(patrimonio_inicial, resultado.sum(), rendimento_caixa,
                                    -custo_aluguel, -custo_dia, caixa, valores)
        mov['posicao_inicial'][d] = posicao_inicial
        mov['resultado'][d] = resultado
        mov['aluguel'][d] = aluguel_ativos
        mov['negociado'][d] = negociado_ativos
        mov['custo'][d] = -taxa_transacao * negociado_ativos.abs()
        mov['posicao_final'][d] = valores

    return {
        'retornos': pd.Series(ret_carteira),
        'pesos': pd.DataFrame(pesos_diarios).T,
        'pesos_alvo': pesos_alvo,
        'giro': pd.Series(giro),
        'custos': pd.Series(custos),
        'capital_inicial': float(capital_inicial),
        'extrato': pd.DataFrame(extrato).T,
        'extrato_ativos': {nome: pd.DataFrame(linhas).T for nome, linhas in mov.items()},
    }


def _linha_extrato(patrimonio_inicial, resultado_acoes, rendimento_caixa, aluguel, custo, caixa, valores):
    """Uma linha do extrato financeiro diário (R$); despesas com sinal negativo."""
    return {
        'Patrimônio inicial (R$)': patrimonio_inicial,
        'Resultado das ações (R$)': resultado_acoes,
        'Rendimento do caixa (R$)': rendimento_caixa,
        'Aluguel (R$)': aluguel,
        'Custos de transação (R$)': custo,
        'Patrimônio final (R$)': caixa + valores.sum(),
        'Caixa (R$)': caixa,
        'Posição comprada (R$)': valores.clip(lower=0.0).sum(),
        'Posição vendida (R$)': valores.clip(upper=0.0).sum(),
    }


def executar_ordens(alvo, valores, nav, taxa_transacao=0.0):
    """
    Leva a carteira aos pesos-alvo no fechamento, pagando o custo de transação.

    Os pesos-alvo valem sobre o patrimônio DEPOIS do custo, para a carteira ficar
    exatamente com os pesos decididos (sem alavancagem implícita):
        patrimônio após o custo = nav - taxa x volume negociado,
    e o volume negociado depende desse patrimônio. A conta é resolvida por
    iteração de ponto fixo, que converge em poucas rodadas porque a taxa é pequena.

    Parâmetros
    ----------
    alvo : pd.Series de pesos-alvo; NaN = ativo não negociado (mantém o valor atual).
    valores : pd.Series do valor atual de cada posição (antes da negociação).
    nav : patrimônio antes da negociação.

    Retorna
    -------
    (novos_valores, caixa, volume_negociado)
    """
    nav_apos = nav
    for _ in range(50):
        novos = (alvo * nav_apos).where(alvo.notna(), valores)
        negociado = (novos - valores).abs().sum()
        nav_novo = nav - taxa_transacao * negociado
        if abs(nav_novo - nav_apos) < 1e-14 * max(abs(nav), 1.0):   # tolerância relativa (R$)
            break
        nav_apos = nav_novo
    novos = (alvo * nav_apos).where(alvo.notna(), valores)
    negociado = (novos - valores).abs().sum()
    caixa = nav - taxa_transacao * negociado - novos.sum()
    return novos, caixa, negociado


def taxa_caixa(retorno_caixa, d):
    """Retorno do caixa no pregão d (aceita série do CDI ou número fixo)."""
    if isinstance(retorno_caixa, pd.Series):
        return retorno_caixa.get(d, 0.0)
    return retorno_caixa


def cdi_no_periodo(retorno_caixa, datas):
    """
    Taxa livre de risco anual do Markowitz: média do CDI diário nos pregões indicados
    (os mesmos dos retornos usados pelo modelo) x 252 — mesma convenção do retorno
    esperado dos ativos (markowitz.preparar_dados_markowitz). Até 11/11 era o CDI
    acumulado no período.
    """
    return retorno_caixa.reindex(datas).fillna(0.0).mean() * 252


# ---------------------------------------------------------------- estratégias

def backtest_markowitz(cotacoes, tickers, inicio, fim, lookback=252, frequencia='M',
                       retorno_caixa=0.0, taxa_transacao=0.0, capital_inicial=1.0, **params_markowitz):
    """
    Markowitz com janela de estimação rolante: em cada decisão, usa os últimos
    `lookback` pregões até a data (inclusive). Se `retorno_caixa` for a série do
    CDI, a taxa livre de risco (`cdi`) de cada decisão é a média do CDI diário x 252 nos
    pregões dessa janela; caso contrário, usa o `cdi` fixo de params_markowitz.
    """
    datas = datas_de_decisao(cotacoes.index, inicio, fim, frequencia)
    pesos = {}
    for d in datas:
        historico = cotacoes.loc[:d].tail(lookback)
        if len(historico) < lookback:
            raise ValueError(f'Histórico insuficiente em {d.date()}: antecipe o início dos dados.')
        params = dict(params_markowitz)
        if isinstance(retorno_caixa, pd.Series):
            # Retornos do modelo são de historico.index[1:] (pct_change) -> CDI nos mesmos dias
            params['cdi'] = cdi_no_periodo(retorno_caixa, historico.index[1:])
        pesos[d] = pesos_markowitz(historico, tickers, **params)
    pesos_alvo = pd.DataFrame(pesos).T
    return simular_carteira(pesos_alvo, cotacoes, inicio, fim, retorno_caixa, taxa_transacao=taxa_transacao,
                            capital_inicial=capital_inicial)


def backtest_trend_following(historico_posicoes, cotacoes, inicio, fim, frequencia='sinal', retorno_caixa=0.0,
                             taxa_aluguel=0.0, taxa_transacao=0.0, capital_inicial=1.0):
    """
    Trend Following: lê, em cada data de decisão, a posição indicada pelo sinal
    diário (trend_following.gerar_historico_posicoes, que usa só dados até cada dia).

    frequencia :
        'sinal' (especificação principal, decidida em 27/10) — negocia no fechamento
            de cada pregão em que o sinal de algum ativo muda; só os ativos cujo sinal
            mudou são negociados, os demais seguem flutuando;
        'M', 'Q' etc. — rebalanceamento periódico: em cada data, todos os ativos
            voltam à posição-alvo do sinal.
    taxa_aluguel : taxa anual de aluguel das posições vendidas (ver simular_carteira).
    taxa_transacao : custo por operação sobre o valor negociado (ver simular_carteira).
    """
    if frequencia == 'sinal':
        datas = datas_mudanca_sinal(historico_posicoes, inicio, fim)
        pesos_alvo = historico_posicoes.loc[datas].copy()
        # Depois da carteira inicial, NaN nos ativos cujo sinal não mudou (não são negociados)
        anteriores = historico_posicoes.shift(1).loc[datas[1:]]
        pesos_alvo.iloc[1:] = pesos_alvo.iloc[1:].where(pesos_alvo.iloc[1:].ne(anteriores))
    else:
        datas = datas_de_decisao(cotacoes.index, inicio, fim, frequencia)
        pesos_alvo = historico_posicoes.loc[datas]
    return simular_carteira(pesos_alvo, cotacoes, inicio, fim, retorno_caixa, taxa_aluguel, taxa_transacao,
                            capital_inicial)


def backtest_pesos_iguais(cotacoes, tickers, inicio, fim, frequencia='M', retorno_caixa=0.0, taxa_transacao=0.0,
                          capital_inicial=1.0):
    """Referência 1/N: pesos iguais entre os ativos com preço disponível na data de decisão."""
    datas = datas_de_decisao(cotacoes.index, inicio, fim, frequencia)
    pesos = {}
    for d in datas:
        disponiveis = cotacoes.loc[d, tickers].notna()
        pesos[d] = disponiveis / disponiveis.sum()
    pesos_alvo = pd.DataFrame(pesos).T.astype(float)
    return simular_carteira(pesos_alvo, cotacoes, inicio, fim, retorno_caixa, taxa_transacao=taxa_transacao,
                            capital_inicial=capital_inicial)


def backtest_oraculo(cotacoes, tickers, inicio, fim, frequencia='M', retorno_caixa=0.0, taxa_transacao=0.0,
                     capital_inicial=1.0, **params_markowitz):
    """
    Carteira "oráculo" (Markowitz ex post): carteira de máximo Sharpe estimada com
    os dados da PRÓPRIA janela de avaliação — informação que o investidor não teria.
    Os mesmos pesos são restabelecidos em cada rebalanceamento.
    Serve para medir o quanto cada modelo se distancia de quem conhecesse o futuro.

    Retorno dos ativos e CDI como médias diárias x 252 (anuais qualquer que seja o
    tamanho da janela, de 1 a 5 anos), na mesma escala da volatilidade anualizada.
    """
    janela = recortar_periodo(cotacoes, inicio, fim)
    validos = [t for t in tickers if janela[t].notna().all()]
    params = dict(params_markowitz)
    if isinstance(retorno_caixa, pd.Series):
        params['cdi'] = cdi_no_periodo(retorno_caixa, janela.index[1:])
    pesos_otimos = markowitz(janela, validos, **params)['port'].iloc[0].reindex(tickers).fillna(0.0)

    datas = datas_de_decisao(cotacoes.index, inicio, fim, frequencia)
    pesos_alvo = pd.DataFrame([pesos_otimos] * len(datas), index=datas)
    return simular_carteira(pesos_alvo, cotacoes, inicio, fim, retorno_caixa, taxa_transacao=taxa_transacao,
                            capital_inicial=capital_inicial)


def retornos_indice(cotacoes_indice, inicio, fim):
    """Retornos diários de um índice de referência (ex.: Ibovespa) na janela [inicio, fim)."""
    retornos = calcular_retornos(cotacoes_indice).iloc[:, 0]
    return retornos[(retornos.index >= pd.to_datetime(inicio)) & (retornos.index < pd.to_datetime(fim))]
