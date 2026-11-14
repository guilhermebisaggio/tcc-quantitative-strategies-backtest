"""
universo.py
Universo investível dinâmico: em cada janela de avaliação, os N ativos mais
líquidos na data de início, entre os candidatos que ainda são negociados em bolsa.

Critério (decisão de 27/10/2026):
- data de seleção: a primeira data de decisão da janela (último pregão antes do
  início), com informação disponível só até esse dia;
- liquidez: volume financeiro médio diário (fechamento x quantidade negociada)
  nos `janela` pregões até a data de seleção, inclusive. Pregões sem negociação
  do ativo contam como volume zero;
- elegibilidade:
    (a) ter preço em pelo menos `presenca_minima` dos pregões da janela de liquidez
        (mesmo limiar de 95% usado pela B3 no Ibovespa);
    (b) já ter preço no primeiro pregão da janela de liquidez, para que o ativo
        tenha histórico completo na janela de estimação do Markowitz (252 pregões)
        e nas médias do Trend Following;
- uma ação por empresa: se duas classes da mesma companhia forem elegíveis
  (ex.: PETR3 e PETR4), fica só a mais líquida (empresa = 4 primeiras letras do código);
- seleção: as `n_ativos` primeiras do ranking.

Alternativa (UNIVERSO_AUTOMATICO = False no main.py): carteira escolhida à mão,
igual em todas as janelas ou uma por janela (universo_manual). O ranking de
liquidez dos ativos escolhidos é calculado do mesmo jeito, só para registro.

Limitação (documentar no texto): os candidatos são as ações da carteira ATUAL do
Ibovespa. Empresas que deixaram a bolsa ou mudaram de código sem histórico no
Yahoo não podem ser escolhidas, o que mantém um viés de sobrevivência residual.
"""

import pandas as pd


def empresa(ticker):
    """Raiz do código de negociação (4 letras), que identifica a companhia: PETR4.SA -> PETR."""
    return ticker.replace('.SA', '')[:4]


def ranking_liquidez(precos, fechamento, volume, data_selecao, janela=252, presenca_minima=0.95):
    """
    Ranking de liquidez dos candidatos na data de seleção.

    Parâmetros
    ----------
    precos : pd.DataFrame de preços ajustados SEM tratamento (NaN = sem negociação no pregão).
    fechamento, volume : pd.DataFrame de fechamento (sem ajuste por proventos) e quantidade negociada.
    data_selecao : data (inclusive) até a qual a informação pode ser usada.
    janela : número de pregões da janela de liquidez.
    presenca_minima : fração mínima de pregões com preço.

    Retorna
    -------
    pd.DataFrame (um ativo por linha, do mais para o menos líquido) com o volume
    financeiro médio (R$ milhões), a presença, a elegibilidade e o motivo de exclusão.
    """
    pregoes = precos.index[precos.index <= pd.to_datetime(data_selecao)][-janela:]
    if len(pregoes) < janela:
        raise ValueError(f'Menos de {janela} pregões antes de {pd.to_datetime(data_selecao).date()}: '
                         'antecipe o início dos dados.')

    volume_financeiro = (fechamento.loc[pregoes] * volume.loc[pregoes]).fillna(0.0)
    tabela = pd.DataFrame({
        'Volume financeiro médio (R$ milhões)': volume_financeiro.mean() / 1e6,
        'Presença nos pregões': precos.loc[pregoes].notna().mean(),
        # Tem preço no 1º pregão da janela ou antes (após o ffill, histórico completo)
        'Histórico completo': precos.loc[:pregoes[0]].notna().any(),
    })
    tabela.index.name = 'Ticker'

    motivo = pd.Series('', index=tabela.index)
    motivo[~tabela['Histórico completo']] = 'sem histórico no início da janela de liquidez'
    motivo[tabela['Histórico completo'] & (tabela['Presença nos pregões'] < presenca_minima)] = \
        f'presença abaixo de {presenca_minima:.0%}'
    tabela['Elegível'] = motivo == ''

    tabela = tabela.sort_values('Volume financeiro médio (R$ milhões)', ascending=False)

    # Uma ação por empresa: entre as elegíveis, as demais classes da mesma companhia saem
    elegiveis = tabela[tabela['Elegível']]
    repetidas = elegiveis.index[elegiveis.index.map(empresa).duplicated()]
    motivo[repetidas] = 'outra classe da mesma empresa é mais líquida'
    tabela.loc[repetidas, 'Elegível'] = False

    tabela['Motivo da exclusão'] = motivo.reindex(tabela.index)
    return tabela


def selecionar_universo(precos, fechamento, volume, data_selecao, n_ativos=10, janela=252,
                        presenca_minima=0.95):
    """
    Seleciona os `n_ativos` mais líquidos na data de seleção (ver ranking_liquidez).

    Retorna
    -------
    (tickers, ranking) : list[str] na ordem de liquidez e o ranking completo, com a
    coluna 'Selecionado' e a 'Posição no ranking' entre os elegíveis.
    """
    ranking = ranking_liquidez(precos, fechamento, volume, data_selecao, janela, presenca_minima)
    elegiveis = ranking.index[ranking['Elegível']]
    if len(elegiveis) < n_ativos:
        raise ValueError(f'Só {len(elegiveis)} ativos elegíveis em {pd.to_datetime(data_selecao).date()} '
                         f'(pedidos: {n_ativos}).')
    tickers = list(elegiveis[:n_ativos])

    ranking['Posição no ranking'] = pd.Series(range(1, len(elegiveis) + 1), index=elegiveis)
    ranking['Selecionado'] = ranking.index.isin(tickers)
    return tickers, ranking


# -----------------------------------------------------------------------------
# Carteira manual (UNIVERSO_AUTOMATICO = False no main.py)
# -----------------------------------------------------------------------------
def codigo_yahoo(ticker):
    """Acrescenta o sufixo '.SA' do Yahoo aos códigos da B3: PETR4 -> PETR4.SA (índices '^' ficam iguais)."""
    ticker = ticker.strip().upper()
    return ticker if ('.' in ticker or ticker.startswith('^')) else f'{ticker}.SA'


def carteiras_por_janela(carteira, janelas):
    """
    Carteira manual de cada janela.

    Parâmetros
    ----------
    carteira : list[str] (a mesma carteira em todas as janelas) ou dict {janela: list[str]}.
    janelas : dict {nome: (inicio, fim)} do main.py.

    Retorna
    -------
    dict {janela: list[str]} com os códigos no formato do Yahoo ('.SA').
    """
    if isinstance(carteira, dict):
        faltando = [nome for nome in janelas if nome not in carteira]
        if faltando:
            raise ValueError(f'carteira_manual sem as janelas: {", ".join(faltando)}.')
        return {nome: [codigo_yahoo(t) for t in carteira[nome]] for nome in janelas}
    return {nome: [codigo_yahoo(t) for t in carteira] for nome in janelas}


def universo_manual(precos, fechamento, volume, tickers, data_selecao, janela=252, presenca_minima=0.95):
    """
    Usa a carteira escolhida à mão como universo da janela, na ordem informada.

    Calcula o mesmo ranking de liquidez do modo automático (só para os ativos
    escolhidos), para manter as mesmas tabelas de saída. Duas classes da mesma
    empresa são aceitas (escolha do usuário). Ativos sem histórico na janela de
    liquidez geram erro, pois o Markowitz precisa dos 252 pregões de estimação e o
    Trend Following, das médias móveis; presença abaixo do mínimo gera só um aviso.

    Retorna
    -------
    (tickers, ranking) no mesmo formato de selecionar_universo.
    """
    tickers = list(dict.fromkeys(tickers))   # remove repetições, preservando a ordem
    data = pd.to_datetime(data_selecao).date()
    ranking = ranking_liquidez(precos[tickers], fechamento[tickers], volume[tickers],
                               data_selecao, janela, presenca_minima)

    # Na carteira manual, outra classe da mesma empresa não é motivo de exclusão
    outra_classe = ranking['Motivo da exclusão'] == 'outra classe da mesma empresa é mais líquida'
    ranking.loc[outra_classe, 'Motivo da exclusão'] = ''
    ranking.loc[outra_classe, 'Elegível'] = True

    sem_historico = list(ranking.index[~ranking['Histórico completo']])
    if sem_historico:
        raise ValueError(f'Carteira manual: {", ".join(sem_historico)} sem preço no início da janela de '
                         f'liquidez da seleção de {data} ({janela} pregões). Troque esses ativos ou '
                         'use uma carteira por janela (dicionário em carteira_manual).')
    pouca_presenca = list(ranking.index[~ranking['Elegível']])
    if pouca_presenca:
        print(f'AVISO — carteira manual em {data}: {", ".join(pouca_presenca)} com preço em menos de '
              f'{presenca_minima:.0%} dos pregões (dias sem negócio viram preço repetido no ffill).')

    elegiveis = ranking.index[ranking['Elegível']]
    ranking['Posição no ranking'] = pd.Series(range(1, len(elegiveis) + 1), index=elegiveis)
    ranking['Selecionado'] = True
    return tickers, ranking
