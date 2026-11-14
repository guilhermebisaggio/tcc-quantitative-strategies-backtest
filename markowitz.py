"""
markowitz.py
Carteira eficiente de Markowitz por simulação de Monte Carlo (Markowitz histórico).
Apenas o modelo: não faz download, backtest nem gráficos.
"""

import numpy as np
import pandas as pd

from Auxiliares.dados import tratar_cotacoes, calcular_retornos
from Auxiliares.metricas import retorno_acumulado, volatilidade, sharpe


def preparar_dados_markowitz(cotacoes):
    """
    A partir dos preços, calcula retornos diários (após o tratamento comum,
    ffill), matriz de covariância e retorno esperado de cada ativo.

    Retorno esperado (decisão de 12/11/2026, comentário do orientador sobre o cap. 3):
    média aritmética dos retornos diários x 252, na mesma escala da volatilidade
    anualizada (desvio diário x raiz de 252). Até 11/11 era o retorno acumulado da
    janela (geométrico), que penalizava duas vezes a volatilidade e tornava apenas
    aproximada a soma ponderada w'mu.

    Retorna
    -------
    (rets, cov, ret_esperado) : retornos diários, covariância diária e retorno esperado anual.
    """
    rets = calcular_retornos(tratar_cotacoes(cotacoes))
    cov = rets.cov()
    ret_esperado = rets.mean() * 252
    return rets, cov, ret_esperado


def simular_carteiras(cov, cum_ret, assets, sims=100000, max_vol=.5, under_weight=0, top_weight=0, cdi=.15, rng=None):
    """
    Sorteia `sims` carteiras com pesos entre under_weight e top_weight
    (normalizados) e volatilidade anualizada <= max_vol.

    Mesma regra do laço original, calculada para todas as carteiras de uma vez:
    as carteiras acima de max_vol são sorteadas novamente até todas serem aceitas.
    Os limites de peso são garantidos repetindo o ajuste (clip + renormalização).

    Parâmetros
    ----------
    rng : np.random.Generator (semente fixa -> resultados reproduzíveis).

    Retorna
    -------
    (df_weights, df_rets, df_std, df_sharpe) : arrays NumPy com pesos,
    retornos, volatilidades e Sharpe de cada carteira simulada.
    """
    if rng is None:
        rng = np.random.default_rng()
    n = len(assets)
    # Com poucos ativos válidos, o teto precisa permitir somar 100% (n * teto >= 1)
    top_weight = max(top_weight, 1 / n)
    df_weights = np.zeros((sims, n))
    df_std = np.zeros(sims)

    pendentes = np.arange(sims)
    tentativas = 0
    while len(pendentes) > 0:
        weights = rng.uniform(under_weight, top_weight, (len(pendentes), n))
        weights = weights/weights.sum(axis=1, keepdims=True)
        weights = np.clip(weights, under_weight, top_weight)
        weights = weights/weights.sum(axis=1, keepdims=True)
        # Renormalizar pode empurrar pesos para fora dos limites. Nas carteiras que
        # violam o teto, os pesos acima dele são fixados no teto e o restante do
        # capital é redistribuído proporcionalmente entre os demais ativos
        # (repetido até nenhum peso passar do teto; no máximo n rodadas).
        for _ in range(n):
            linhas = (weights > top_weight + 1e-12).any(axis=1)
            if not linhas.any():
                break
            w = weights[linhas]
            no_teto = w >= top_weight - 1e-12
            livre = 1 - top_weight * no_teto.sum(axis=1, keepdims=True)
            soma_livre = np.where(no_teto, 0, w).sum(axis=1, keepdims=True)
            escala = livre / np.where(soma_livre > 0, soma_livre, 1)
            weights[linhas] = np.where(no_teto, top_weight, w * escala)
        # Piso (under_weight > 0): mesmo ajuste por clip + renormalização
        for _ in range(100):
            linhas = (weights < under_weight - 1e-12).any(axis=1)
            if not linhas.any():
                break
            w = np.clip(weights[linhas], under_weight, top_weight)
            weights[linhas] = w/w.sum(axis=1, keepdims=True)
        df_weights[pendentes] = weights

        std = volatilidade(weights, cov)
        df_std[pendentes] = std
        pendentes = pendentes[~(std <= max_vol)]

        tentativas += 1
        if tentativas > 1000:
            raise ValueError('Não foi possível sortear carteiras com volatilidade <= max_vol.')

    df_rets = df_weights @ np.asarray(cum_ret)
    df_sharpe = sharpe(df_rets, cdi, df_std)

    return df_weights, df_rets, df_std, df_sharpe


def carteira_otima(df_weights, df_sharpe, assets, fracao_topo=0.0001):
    """
    Carteira ótima = média dos pesos das `fracao_topo` (q) melhores carteiras
    simuladas por Sharpe, normalizada para somar 100%.

    Motivação: perto do ótimo, carteiras bem diferentes têm Sharpe quase igual;
    a média do topo estabiliza a escolha. Com k = 1 carteira, equivale ao
    critério clássico (maior Sharpe).

    Retorna
    -------
    (port, sharpe_max, topo) : DataFrame de pesos ('Carteira Ótima'), índice da
    carteira de maior Sharpe e índices das k carteiras do topo.
    """
    sharpe_max = df_sharpe.argmax()
    k = max(1, int(round(fracao_topo * len(df_sharpe))))
    topo = np.argpartition(-df_sharpe, k - 1)[:k] if k < len(df_sharpe) else np.arange(len(df_sharpe))

    pesos = df_weights[topo].mean(axis=0)
    pesos = pesos/pesos.sum()
    port = pd.DataFrame(pesos).T
    port.columns = assets
    port.index = ['Carteira Ótima'] + list(port.index[1:])
    return port, sharpe_max, topo


def markowitz(cotacoes, assets, sims=1000000, max_vol=.5, under_weight=.025, top_weight=.2, cdi=.15,
              seed=42, fracao_topo=0.0001, anualizar=False):
    """
    Executa o Markowitz histórico sobre as cotações fornecidas (a janela de
    estimação já recortada).

    Parâmetros
    ----------
    cotacoes : pd.DataFrame de preços da janela de estimação.
    assets : list[str]
    sims : número de carteiras simuladas (n).
    max_vol : volatilidade anualizada máxima aceita.
    under_weight, top_weight : limites de peso por ativo.
    cdi : taxa livre de risco usada no Sharpe.
    seed : semente do sorteio (None = aleatório a cada execução).
    fracao_topo : q — fração das melhores carteiras cuja média define a carteira ótima.
    cdi : taxa livre de risco anual na mesma convenção (média do CDI diário x 252,
        ver backtest.cdi_no_periodo).
    anualizar : sem efeito desde 12/11 (mantido por compatibilidade): com médias
        diárias x 252, retorno e CDI já são anuais qualquer que seja o tamanho da janela.

    Retorna
    -------
    dict com 'port' (carteira ótima), resultados da simulação
    ('df_weights', 'df_rets', 'df_std', 'df_sharpe', 'sharpe_max', 'topo'),
    risco e retorno da carteira ótima ('ret_otima', 'vol_otima', 'sharpe_otima'),
    dispersão dos pesos no topo ('dispersao_topo') e insumos ('cov', 'cum_ret', 'assets').
    """
    rng = np.random.default_rng(seed)
    rets, cov, cum_ret = preparar_dados_markowitz(cotacoes[assets])   # cum_ret = retorno esperado anual
    df_weights, df_rets, df_std, df_sharpe = simular_carteiras(
        cov, cum_ret, assets, sims, max_vol, under_weight, top_weight, cdi, rng)
    port, sharpe_max, topo = carteira_otima(df_weights, df_sharpe, assets, fracao_topo)

    # Risco e retorno da carteira ótima (média do topo), com as mesmas fórmulas da simulação
    w = port.iloc[0].to_numpy()
    ret_otima = np.sum(cum_ret * w)
    vol_otima = volatilidade(w, cov)

    return {
        'port': port,
        'df_weights': df_weights,
        'df_rets': df_rets,
        'df_std': df_std,
        'df_sharpe': df_sharpe,
        'sharpe_max': sharpe_max,
        'topo': topo,
        'ret_otima': ret_otima,
        'vol_otima': vol_otima,
        'sharpe_otima': sharpe(ret_otima, cdi, vol_otima),
        'dispersao_topo': pd.Series(df_weights[topo].std(axis=0), index=assets) if len(topo) > 1 else None,
        'cov': cov,
        'cum_ret': cum_ret,
        'assets': assets,
    }


def pesos_markowitz(historico, tickers, **params):
    """
    Modelo de Markowitz para uma data de decisão: recebe o histórico da janela
    de estimação e devolve os pesos da carteira ótima.

    Só entram ativos com preço em toda a janela de estimação; os demais recebem peso 0.

    Retorna
    -------
    pd.Series {ticker: peso}
    """
    validos = [t for t in tickers if historico[t].notna().all()]
    port = markowitz(historico, validos, **params)['port']
    return port.iloc[0].reindex(tickers).fillna(0.0)
