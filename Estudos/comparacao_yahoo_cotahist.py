"""
comparacao_yahoo_cotahist.py
Teste de conferência (fora do texto do TCC, salvo decisão em contrário): para os mesmos
ativos, compara o retorno acumulado de 5 anos calculado com

- Yahoo 'Adj Close'  : preço ajustado por proventos e desdobramentos (o que o backtest usa);
- Yahoo 'Close'      : ajustado só por desdobramentos (sem proventos);
- COTAHIST (B3)      : fechamento oficial, ajustado aqui só por desdobramentos e grupamentos
                       (cotahist.ajustar_desdobramentos), seguindo as mudanças de código.

Leitura esperada:
- Yahoo Close ~ COTAHIST: as duas são retorno de preço; se baterem, a leitura da COTAHIST,
  o encadeamento de códigos e os ajustes de desdobramento estão corretos;
- Yahoo Adj Close - COTAHIST ~ proventos (dividendos e JCP) acumulados no período: é o
  quanto o retorno das ações precificadas só pela COTAHIST (as deslistadas) fica subestimado.

Ativos: por padrão, os 10 mais líquidos da carteira do Ibovespa vigente em 10/02/2021
(regra do universo histórico), no horizonte de 5 anos (11/02/2021 a 10/02/2026).

Rodar a partir da pasta Códigos:  python -m Estudos.comparacao_yahoo_cotahist
(ou "Run Python File" no VS Code: o caminho da pasta Códigos é acrescentado abaixo).
"""

import sys
from pathlib import Path

PASTA_CODIGOS = Path(__file__).resolve().parents[1]
if str(PASTA_CODIGOS) not in sys.path:
    sys.path.insert(0, str(PASTA_CODIGOS))

import numpy as np
import pandas as pd

from Auxiliares.dados import baixar_precos_e_volume, carteira_ibovespa
from Auxiliares.cotahist import (carregar_composicoes, composicao_na_data, codigos_necessarios, ler_cotahist,
                                 serie_da_acao, ajustar_desdobramentos, EVENTOS_CONHECIDOS)
from Auxiliares.universo import selecionar_universo
from Auxiliares.cotahist import dados_historicos

# --- Parâmetros
inicio = pd.Timestamp(2021, 2, 11)      # início do horizonte de 5 anos (como no main.py)
fim = pd.Timestamp(2026, 2, 11)         # exclusive
data_selecao = pd.Timestamp(2021, 2, 10)
n_ativos = 10
ativos_manuais = None                   # ex.: ['PETR4', 'VALE3', ...] para escolher à mão
data_inicio_dados, data_fim_dados = '2015-01-01', '2026-02-12'   # mesmo cache do main.py
pasta_saida = PASTA_CODIGOS / 'Output'


def retorno_acumulado(serie, inicio, fim):
    """Retorno do último pregão antes de `inicio` até o último pregão antes de `fim`."""
    serie = serie.dropna()
    antes = serie[serie.index < inicio]
    ate = serie[serie.index < fim]
    if antes.empty or ate.empty:
        return np.nan
    return ate.iloc[-1] / antes.iloc[-1] - 1


def main():
    candidatos_atuais, _ = carteira_ibovespa()
    calendario = baixar_precos_e_volume(candidatos_atuais, data_inicio_dados, data_fim_dados)['ajustado'].index

    composicoes = carregar_composicoes()
    codigos, carteira = composicao_na_data(composicoes, data_selecao)
    extraido = ler_cotahist(codigos_necessarios(codigos))

    if ativos_manuais is None:
        inicio_liquidez = calendario[calendario <= data_selecao][-252]
        dados, _ = dados_historicos(codigos, inicio_liquidez, data_selecao, calendario, extraido)
        ativos, _ = selecionar_universo(dados['negociado'], dados['fechamento'], dados['volume'],
                                        data_selecao, n_ativos)
        ativos = [a.replace('.SA', '') for a in ativos]
    else:
        ativos = list(ativos_manuais)
    print(f'Ativos ({carteira}, seleção em {data_selecao.date()}): {", ".join(ativos)}')

    # Séries da COTAHIST (encadeadas) e código atual de cada ação no Yahoo
    series, finais = {}, {}
    for codigo in ativos:
        serie, caminho = serie_da_acao(extraido, codigo, inicio - pd.Timedelta(days=30), data_selecao)
        codigos_caminho = {c for c, _, _, _ in caminho}
        conhecidos = {pd.Timestamp(d): f for (c, d), f in EVENTOS_CONHECIDOS.items() if c in codigos_caminho}
        series[codigo] = (ajustar_desdobramentos(serie['fechamento'], conhecidos)[0], caminho)
        finais[codigo] = f'{caminho[-1][0]}.SA'

    yahoo = baixar_precos_e_volume(sorted(set(finais.values())), data_inicio_dados, data_fim_dados)

    linhas = []
    for codigo in ativos:
        cotahist, caminho = series[codigo]
        y_aj = yahoo['ajustado'][finais[codigo]]
        y_close = yahoo['fechamento'][finais[codigo]]
        ultimo = cotahist.index.max()
        r_aj = retorno_acumulado(y_aj[y_aj.index <= ultimo], inicio, fim)
        r_close = retorno_acumulado(y_close[y_close.index <= ultimo], inicio, fim)
        r_b3 = retorno_acumulado(cotahist, inicio, fim)
        linhas.append({
            'Ativo': codigo,
            'Código no Yahoo': finais[codigo],
            'Caminho na B3': ' -> '.join(c for c, _, _, _ in caminho),
            'Último pregão (até o fim)': min(ultimo, fim - pd.Timedelta(days=1)).date(),
            'Yahoo Adj Close': r_aj,
            'Yahoo Close': r_close,
            'COTAHIST': r_b3,
            'Close - COTAHIST (p.p.)': (r_close - r_b3) * 100,
            'Adj Close - COTAHIST (p.p.)': (r_aj - r_b3) * 100,
            'Proventos implícitos (% a.a.)': ((1 + r_aj) / (1 + r_b3)) ** (1 / 5) - 1 if r_b3 > -1 else np.nan,
        })
    tabela = pd.DataFrame(linhas).set_index('Ativo')

    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', 20)
    print(f'\nRetorno acumulado de {inicio.date()} a {(fim - pd.Timedelta(days=1)).date()}:')
    formatada = tabela.copy()
    for col in ['Yahoo Adj Close', 'Yahoo Close', 'COTAHIST', 'Proventos implícitos (% a.a.)']:
        formatada[col] = formatada[col].map(lambda x: f'{x:.1%}' if pd.notna(x) else '-')
    for col in ['Close - COTAHIST (p.p.)', 'Adj Close - COTAHIST (p.p.)']:
        formatada[col] = formatada[col].map(lambda x: f'{x:+.1f}' if pd.notna(x) else '-')
    print(formatada.drop(columns=['Caminho na B3']).to_string())
    print('\nMédia simples dos ativos com dado nas três fontes:')
    print(tabela[['Yahoo Adj Close', 'Yahoo Close', 'COTAHIST']].dropna().mean().map('{:.1%}'.format).to_string())

    pasta_saida.mkdir(exist_ok=True)
    arquivo = pasta_saida / 'comparacao_yahoo_cotahist.xlsx'
    tabela.to_excel(arquivo)
    print(f'\nSalvo em {arquivo}')
    return tabela


if __name__ == '__main__':
    main()
