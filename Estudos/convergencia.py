"""
convergencia.py
Estudo do número de carteiras simuladas (n) no Markowitz por simulação.

Para uma data de decisão (mesmos dados da janela de estimação usada pelo modelo),
repete a simulação com várias sementes e diferentes n e mede:
- o Sharpe da carteira escolhida (média do top q%) e sua variação entre sementes;
- a variação, entre sementes, dos pesos escolhidos (ruído do sorteio);
- a dispersão dos pesos dentro do top q% (quão "indefinido" é o ótimo);
- a distância à carteira ótima exata (otimizador numérico com as mesmas restrições).

Regra para fixar n antes do backtest: menor n da grade em que a variação dos
pesos entre sementes fica abaixo da tolerância em todas as datas analisadas.
Se nenhum n da grade atingir a tolerância, estima-se n* = (σ_topo / ε)² / q,
pois o ruído da média de k = q·n carteiras cai como σ_topo / √k.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import ttest_rel

from markowitz import preparar_dados_markowitz, simular_carteiras
from Auxiliares.metricas import volatilidade, sharpe


def otimo_exato(cov, cum_ret, cdi, under_weight=0, top_weight=1, max_vol=1):
    """
    Carteira de máximo Sharpe resolvida por otimização numérica (SLSQP), com as
    mesmas fórmulas e restrições da simulação: pesos entre under_weight e
    top_weight, soma 100% e volatilidade anualizada <= max_vol.

    Retorna
    -------
    (sharpe_otimo, pesos) : float e np.ndarray
    """
    n = len(cum_ret)
    m = np.asarray(cum_ret)
    objetivo = lambda w: -sharpe(w @ m, cdi, volatilidade(w, cov))
    restricoes = [{'type': 'eq', 'fun': lambda w: w.sum() - 1},
                  {'type': 'ineq', 'fun': lambda w: max_vol - volatilidade(w, cov)}]
    melhor = None
    # Vários pontos de partida (carteira igualitária e carteiras concentradas) para evitar ótimos locais
    for x0 in [np.ones(n) / n] + list(np.eye(n)):
        x0 = np.clip(x0, under_weight, top_weight)
        x0 = x0 / x0.sum()
        r = minimize(objetivo, x0, method='SLSQP', bounds=[(under_weight, top_weight)] * n, constraints=restricoes)
        if r.success and (melhor is None or r.fun < melhor.fun):
            melhor = r
    return -melhor.fun, melhor.x


def estudo_convergencia(historico, tickers, grade_n, sementes, fracao_topo=0.0001, cdi=.15,
                        max_vol=1, under_weight=0, top_weight=1):
    """
    Estudo de convergência para uma data de decisão.

    Para cada semente, sorteia max(grade_n) carteiras uma única vez e avalia os
    primeiros n sorteios para cada n da grade (os sorteios são independentes,
    então os prefixos são amostras válidas de tamanho n).

    Parâmetros
    ----------
    historico : pd.DataFrame de preços da janela de estimação.
    grade_n : list[int] valores de n a avaliar.
    sementes : list[int] sementes (repetições independentes).

    Retorna
    -------
    (tabela, sharpe_por_semente) :
        tabela — pd.DataFrame com uma linha por n;
        sharpe_por_semente — pd.DataFrame (sementes x n) com o Sharpe da carteira escolhida,
        usado no teste de saturação.
    """
    validos = [t for t in tickers if historico[t].notna().all()]
    rets, cov, cum_ret = preparar_dados_markowitz(historico[validos])
    sharpe_exato, pesos_exatos = otimo_exato(cov, cum_ret, cdi, under_weight, top_weight, max_vol)

    n_max = max(grade_n)
    pesos_escolhidos = {n: [] for n in grade_n}
    sharpe_escolhido = {n: [] for n in grade_n}
    dispersao_topo = {n: [] for n in grade_n}

    for s in sementes:
        W, df_rets, df_std, df_sharpe = simular_carteiras(cov, cum_ret, validos, n_max, max_vol,
                                                          under_weight, top_weight, cdi,
                                                          np.random.default_rng(s))
        for n in grade_n:
            sh = df_sharpe[:n]
            k = max(1, int(round(fracao_topo * n)))
            topo = np.argpartition(-sh, k - 1)[:k] if k < n else np.arange(n)
            w = W[:n][topo].mean(axis=0)
            w = w / w.sum()
            pesos_escolhidos[n].append(w)
            sharpe_escolhido[n].append(sharpe(w @ np.asarray(cum_ret), cdi, volatilidade(w, cov)))
            dispersao_topo[n].append(W[:n][topo].std(axis=0, ddof=1).mean() if k > 1 else np.nan)

    linhas = []
    for n in grade_n:
        P = np.array(pesos_escolhidos[n])
        dp_pesos = P.std(axis=0, ddof=1)
        linhas.append({
            'n': n,
            'k (carteiras no topo)': max(1, int(round(fracao_topo * n))),
            'Sharpe médio': np.mean(sharpe_escolhido[n]),
            'Sharpe dp': np.std(sharpe_escolhido[n], ddof=1),
            'dp pesos (média)': dp_pesos.mean(),
            'dp pesos (máx.)': dp_pesos.max(),
            'Dispersão no topo': np.nanmean(dispersao_topo[n]) if not np.all(np.isnan(dispersao_topo[n])) else np.nan,
            'Distância ao ótimo exato (máx.)': np.abs(P.mean(axis=0) - pesos_exatos).max(),
            'Sharpe ótimo exato': sharpe_exato,
        })
    tabela = pd.DataFrame(linhas)
    sharpe_por_semente = pd.DataFrame(sharpe_escolhido, index=sementes)
    return tabela, sharpe_por_semente


def teste_saturacao(sharpe_por_semente, alfa=0.05):
    """
    Teste t pareado entre níveis consecutivos de n (mesmas sementes): o Sharpe
    da carteira escolhida muda de forma significativa ao aumentar n?

    Retorna
    -------
    pd.DataFrame com a diferença média, o p-valor e se a diferença é significativa.
    """
    grade = list(sharpe_por_semente.columns)
    linhas = []
    for n0, n1 in zip(grade[:-1], grade[1:]):
        dif = sharpe_por_semente[n1] - sharpe_por_semente[n0]
        p = ttest_rel(sharpe_por_semente[n1], sharpe_por_semente[n0]).pvalue if dif.abs().sum() > 0 else 1.0
        linhas.append({'de n': n0, 'para n': n1, 'Δ Sharpe médio': dif.mean(), 'p-valor': p,
                       'significativo': p < alfa})
    return pd.DataFrame(linhas)


def n_recomendado(tabelas, tolerancia=0.01, fracao_topo=0.0001):
    """
    Menor n da grade em que a variação média dos pesos entre sementes fica
    abaixo da tolerância em TODAS as datas analisadas. Se nenhum n atingir,
    estima n* = (σ_topo / ε)² / q com a maior dispersão no topo observada.

    Parâmetros
    ----------
    tabelas : pd.DataFrame com as tabelas de todas as datas (coluna 'Data').
    tolerancia : ε, em fração (0.01 = 1 p.p. de peso).

    Retorna
    -------
    (n, criterio) : int e texto explicando como foi obtido.
    """
    pior_por_n = tabelas.groupby('n')['dp pesos (média)'].max()
    atende = pior_por_n[pior_por_n <= tolerancia]
    if len(atende) > 0:
        return int(atende.index.min()), 'menor n da grade com dp dos pesos <= tolerância em todas as datas'
    sigma = tabelas['Dispersão no topo'].max()
    n_est = int(np.ceil((sigma / tolerancia) ** 2 / fracao_topo))
    return n_est, 'nenhum n da grade atingiu a tolerância: estimativa (σ_topo / ε)² / q'


def corrigir_holm(tabela_saturacao, alfa=0.05):
    """
    Correção de Holm para comparações múltiplas: os testes de saturação de todas
    as janelas e transições de n são avaliados em conjunto, controlando a chance
    de pelo menos um falso positivo em alfa.

    Retorna
    -------
    pd.DataFrame com as colunas 'p-valor (Holm)' e 'significativo (Holm)'.
    """
    tabela = tabela_saturacao.copy()
    p = tabela['p-valor'].to_numpy()
    m = len(p)
    ordem = np.argsort(p)
    ajustado = np.empty(m)
    maximo = 0.0
    for posicao, i in enumerate(ordem):
        maximo = max(maximo, (m - posicao) * p[i])
        ajustado[i] = min(1.0, maximo)
    tabela['p-valor (Holm)'] = ajustado
    tabela['significativo (Holm)'] = ajustado < alfa
    return tabela
