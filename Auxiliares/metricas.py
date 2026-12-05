"""
metricas.py
Métricas de desempenho compartilhadas entre as estratégias.
As fórmulas preservam as dos códigos originais.
"""

import numpy as np
import pandas as pd


def retorno_acumulado(retornos):
    """
    Retorno acumulado composto: (1 + r).cumprod() - 1.

    Parâmetros
    ----------
    retornos : pd.DataFrame | pd.Series de retornos simples.

    Retorna
    -------
    Mesmo tipo da entrada, com o retorno acumulado em cada data.
    """
    return (1 + retornos).cumprod() - 1


def volatilidade(weights, cov):
    """
    Volatilidade anualizada de uma carteira: sqrt(w' * (Cov * 252) * w).

    Parâmetros
    ----------
    weights : np.ndarray de pesos — vetor (uma carteira) ou matriz
        (uma carteira por linha, para calcular várias de uma vez).
    cov : pd.DataFrame, matriz de covariância dos retornos diários.

    Retorna
    -------
    float (vetor) ou np.ndarray (matriz)
    """
    return np.sqrt(np.einsum('...i,ij,...j->...', weights, np.asarray(cov) * 252, weights))


def volatilidade_ativo(cov, ticker):
    """Volatilidade anualizada de um ativo individual: sqrt(Var diária * 252)."""
    return np.sqrt(cov.loc[ticker, ticker] * 252)


def sharpe(retorno, cdi, vol):
    """
    Índice de Sharpe: (retorno - cdi) / volatilidade.

    Retorna
    -------
    float
    """
    return (retorno - cdi)/vol


def ema(cotaçao, span=20):
    """Média móvel exponencial (EWMA) com adjust=False."""
    return cotaçao.ewm(span = span, adjust = False).mean()


def volatilidade_anualizada(retornos):
    """Volatilidade anualizada de uma série de retornos diários: desvio padrão * sqrt(252)."""
    return retornos.std() * np.sqrt(252)


def retorno_anualizado(retornos):
    """
    Retorno anualizado (base 252 pregões): (prod(1 + r)) ^ (252 / n) - 1.
    Mesma fórmula da função cdi_periodo do autor; serve também para anualizar o CDI.
    """
    retornos = retornos.dropna()
    return (1 + retornos).prod() ** (252 / len(retornos)) - 1


def serie_drawdown(retornos):
    """
    Drawdown em cada data: queda do patrimônio em relação ao pico anterior.
    O patrimônio parte de 1 antes do primeiro retorno, para captar quedas desde o início.

    Retorna
    -------
    pd.Series | pd.DataFrame com valores <= 0.
    """
    riqueza = (1 + retornos.fillna(0)).cumprod()
    inicio = riqueza.iloc[:1] * 0 + 1
    inicio.index = [riqueza.index[0] - pd.Timedelta(days=1)]
    riqueza = pd.concat([inicio, riqueza])
    picos = riqueza.cummax()
    drawd = (riqueza - picos)/picos
    return drawd.iloc[1:]


def max_drawdown(retornos):
    """Máximo drawdown (positivo): maior queda do patrimônio a partir de um pico (função mdd do autor)."""
    return - serie_drawdown(retornos).min()


def var_historico(retornos, nivel=0.95):
    """VaR histórico diário: quantil (1 - nivel) dos retornos (valor negativo = perda)."""
    return retornos.quantile(1 - nivel)


def beta(retornos, retornos_bench):
    """Beta em relação ao benchmark: Cov(r, r_bench) / Var(r_bench), nas datas em comum."""
    dados = pd.concat([retornos, retornos_bench], axis=1, join='inner').dropna()
    return dados.iloc[:, 0].cov(dados.iloc[:, 1]) / dados.iloc[:, 1].var()


def montar_comparativo(retornos_por_estrategia):
    """
    Retorno acumulado diário de cada estratégia, lado a lado.

    Parâmetros
    ----------
    retornos_por_estrategia : dict {nome: pd.Series de retornos diários}.

    Retorna
    -------
    pd.DataFrame (datas x estratégias)
    """
    comparativo = pd.DataFrame(retornos_por_estrategia)
    return retorno_acumulado(comparativo)


def resumo_desempenho(retornos_por_estrategia, retorno_caixa=None, retornos_bench=None):
    """
    Tabela de métricas de risco e desempenho por estratégia em uma janela de avaliação.

    Parâmetros
    ----------
    retornos_por_estrategia : dict {nome: pd.Series de retornos diários}.
    retorno_caixa : pd.Series do CDI por pregão (para o Sharpe); None = sem Sharpe.
    retornos_bench : pd.Series de retornos do benchmark (para beta e correlação); None = sem beta.

    Retorna
    -------
    pd.DataFrame (estratégias x métricas)
    """
    linhas = {}
    for nome, retornos in retornos_por_estrategia.items():
        retornos = retornos.dropna()
        linha = {
            'Retorno acumulado': retorno_acumulado(retornos).iloc[-1],
            'Retorno anualizado': retorno_anualizado(retornos),
            'Volatilidade anualizada': volatilidade_anualizada(retornos),
        }
        if retorno_caixa is not None:
            # CDI anualizado nos mesmos pregões da estratégia
            cdi_ano = retorno_anualizado(retorno_caixa.reindex(retornos.index).fillna(0.0))
            linha['Sharpe'] = sharpe(linha['Retorno anualizado'], cdi_ano, linha['Volatilidade anualizada'])
            # Alfa (16/11/2026): excesso de retorno anualizado sobre o CDI do mesmo período.
            # Não é o alfa de Jensen (não desconta o beta); é o numerador do Sharpe.
            linha['Alfa (excesso sobre o CDI, a.a.)'] = linha['Retorno anualizado'] - cdi_ano
        linha['Máx. drawdown'] = max_drawdown(retornos)
        # Índice de Calmar (16/11/2026): retorno anualizado / máximo drawdown da janela
        linha['Calmar'] = (linha['Retorno anualizado'] / linha['Máx. drawdown']
                           if linha['Máx. drawdown'] > 0 else np.nan)
        linha['VaR 95% (diário)'] = var_historico(retornos, 0.95)
        linha['VaR 99% (diário)'] = var_historico(retornos, 0.99)
        if retornos_bench is not None:
            linha['Beta'] = beta(retornos, retornos_bench)
            linha['Correlação c/ benchmark'] = pd.concat([retornos, retornos_bench], axis=1, join='inner').corr().iloc[0, 1]
        linhas[nome] = linha
    return pd.DataFrame(linhas).T


def correlacao_entre_estrategias(retornos_por_estrategia):
    """
    Matriz de correlação dos retornos diários entre estratégias e referências na janela
    (16/11/2026), nas datas em comum. O CDI fica de fora: sua variação diária quase não
    oscila, e a correlação com ele não tem leitura econômica.

    Retorna
    -------
    pd.DataFrame (estratégias x estratégias), com a coluna 'Estratégia' à esquerda.
    """
    dados = pd.DataFrame({k: v for k, v in retornos_por_estrategia.items() if k != 'CDI'}).dropna()
    matriz = dados.corr()
    matriz.insert(0, 'Estratégia', matriz.index)
    return matriz.reset_index(drop=True)


def resumo_giro(resultados):
    """
    Giro e custos de transação de cada estratégia na janela.

    - Rebalanceamentos: número de datas em que houve negociação (sem a montagem inicial);
    - Giro anual: volume negociado por ano, em proporção do patrimônio
      (soma de |compras| + |vendas|), sem a montagem da carteira inicial;
    - Custo de transação anual: custos pagos por ano, em proporção do patrimônio,
      sem a montagem inicial (≈ giro anual x taxa de transação);
    - Custo total na janela: todos os custos pagos, inclusive na montagem da carteira.

    Parâmetros
    ----------
    resultados : dict {estratégia: dict retornado por backtest.simular_carteira}.

    Retorna
    -------
    pd.DataFrame (estratégias x métricas de giro e custo).
    """
    linhas = {}
    for estrategia, r in resultados.items():
        giro = r['giro'].iloc[1:]
        anos = len(r['retornos']) / 252
        custos = r.get('custos', pd.Series(0.0, index=r['giro'].index))
        linhas[estrategia] = {
            'Rebalanceamentos': len(giro),
            'Giro anual': giro.sum() / anos,
            'Custo de transação anual': custos.iloc[1:].sum() / anos,
            'Custo total na janela': custos.sum(),
        }
    return pd.DataFrame(linhas).T.astype({'Rebalanceamentos': int})
