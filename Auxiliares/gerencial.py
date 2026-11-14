"""
gerencial.py
Gerencial financeiro (R$) das estratégias, a partir do extrato diário gerado
por backtest.simular_carteira.

Em vez de olhar só o retorno em %, o gerencial simula um investidor que aplica
`capital_inicial` reais na primeira data de decisão de cada janela e acompanha,
período a período (mensal por padrão):

- consolidado: patrimônio inicial, resultado das ações, rendimento do caixa (CDI),
  aluguel das posições vendidas, custos de transação, resultado do período,
  patrimônio final e resultado acumulado;
- por ativo: posição inicial, compras, vendas, resultado, aluguel, custos,
  resultado líquido e posição final de cada ação;
- resultado por ativo na janela: quanto cada ação (e o caixa) contribuiu, em R$,
  para o resultado da estratégia;
- patrimônio: evolução do patrimônio das estratégias e das referências
  (Ibovespa e CDI) com o mesmo capital inicial.

Convenções: despesas (aluguel e custos) têm sinal negativo; compras são
positivas e vendas negativas; a 1ª linha de cada janela inclui a montagem
da carteira (custo de transação na 1ª data de decisão, antes da janela).
As contas fecham: patrimônio final = patrimônio inicial + soma dos resultados;
posição final = posição inicial + resultado + compras + vendas.

Só reorganiza os valores do backtest: não altera nenhum cálculo.
"""

import pandas as pd


def _periodo(indice, frequencia):
    """Rótulo do período de cada data: o 1º dia do mês ('M') ou a própria data ('D')."""
    indice = pd.DatetimeIndex(indice)
    if frequencia == 'D':
        return indice
    return indice.to_period(frequencia).to_timestamp()


def gerencial_consolidado(resultado, frequencia='M'):
    """
    Gerencial consolidado de uma estratégia em uma janela, em R$.

    Parâmetros
    ----------
    resultado : dict retornado por backtest.simular_carteira (ou backtest_*).
    frequencia : 'M' (mensal), 'Q' (trimestral), 'Y' (anual) ou 'D' (diário).

    Retorna
    -------
    pd.DataFrame (períodos x contas), índice 'Período'.
    """
    extrato = resultado['extrato']
    g = extrato.groupby(_periodo(extrato.index, frequencia))
    fluxos = ['Resultado das ações (R$)', 'Rendimento do caixa (R$)', 'Aluguel (R$)',
              'Custos de transação (R$)']
    tabela = pd.concat([g['Patrimônio inicial (R$)'].first(), g[fluxos].sum()], axis=1)
    tabela['Resultado do período (R$)'] = tabela[fluxos].sum(axis=1)
    tabela['Patrimônio final (R$)'] = g['Patrimônio final (R$)'].last()
    tabela['Resultado acumulado (R$)'] = tabela['Patrimônio final (R$)'] - resultado['capital_inicial']
    for conta in ['Caixa (R$)', 'Posição comprada (R$)', 'Posição vendida (R$)']:
        tabela[conta] = g[conta].last()
    tabela.index.name = 'Período'
    return tabela


def gerencial_por_ativo(resultado, frequencia='M', omitir_zerados=True):
    """
    Gerencial de cada ativo de uma estratégia em uma janela, em R$ (formato longo:
    uma linha por período e ativo, para filtrar no Excel).

    omitir_zerados : se True, tira as linhas de ativos sem posição nem negociação
        no período (comum no Trend Following, que zera posições).

    Retorna
    -------
    pd.DataFrame com as colunas 'Período', 'Ativo' e as contas.
    """
    mov = resultado['extrato_ativos']
    chave = _periodo(mov['resultado'].index, frequencia)

    def agrupar(nome, como):
        return getattr(mov[nome].groupby(chave), como)()

    negociado = mov['negociado']
    contas = {
        'Posição inicial (R$)': agrupar('posicao_inicial', 'first'),
        'Compras (R$)': negociado.clip(lower=0.0).groupby(chave).sum(),
        'Vendas (R$)': negociado.clip(upper=0.0).groupby(chave).sum(),
        'Resultado (R$)': agrupar('resultado', 'sum'),
        'Aluguel (R$)': agrupar('aluguel', 'sum'),
        'Custos de transação (R$)': agrupar('custo', 'sum'),
        'Posição final (R$)': agrupar('posicao_final', 'last'),
    }
    tabela = pd.concat({conta: df.stack() for conta, df in contas.items()}, axis=1)
    tabela['Resultado líquido (R$)'] = tabela[['Resultado (R$)', 'Aluguel (R$)',
                                               'Custos de transação (R$)']].sum(axis=1)
    tabela.index.names = ['Período', 'Ativo']
    tabela = tabela.reset_index()
    tabela['Ativo'] = tabela['Ativo'].str.replace('.SA', '', regex=False)
    if omitir_zerados:
        valores = tabela.drop(columns=['Período', 'Ativo'])
        tabela = tabela[valores.abs().sum(axis=1) > 1e-9]
    return tabela.reset_index(drop=True)


def resultado_por_ativo(resultado):
    """
    Resultado de cada ativo na janela inteira, em R$, mais a linha do caixa (CDI)
    e o total. A soma dos resultados líquidos é igual ao patrimônio final menos
    o capital inicial.

    Retorna
    -------
    pd.DataFrame com a coluna 'Ativo' e as contas.
    """
    mov = resultado['extrato_ativos']
    negociado = mov['negociado']
    tabela = pd.DataFrame({
        'Compras (R$)': negociado.clip(lower=0.0).sum(),
        'Vendas (R$)': negociado.clip(upper=0.0).sum(),
        'Resultado (R$)': mov['resultado'].sum(),
        'Aluguel (R$)': mov['aluguel'].sum(),
        'Custos de transação (R$)': mov['custo'].sum(),
    })
    tabela['Resultado líquido (R$)'] = tabela[['Resultado (R$)', 'Aluguel (R$)',
                                               'Custos de transação (R$)']].sum(axis=1)
    tabela['Posição final (R$)'] = mov['posicao_final'].iloc[-1]
    tabela.index = tabela.index.str.replace('.SA', '', regex=False)

    extrato = resultado['extrato']
    caixa = extrato['Rendimento do caixa (R$)'].sum()
    tabela.loc['Caixa (CDI)', ['Resultado (R$)', 'Resultado líquido (R$)']] = caixa
    tabela.loc['Caixa (CDI)', 'Posição final (R$)'] = extrato['Caixa (R$)'].iloc[-1]
    tabela.loc['Total'] = tabela.sum()
    tabela.index.name = 'Ativo'
    return tabela.fillna(0.0).reset_index()


def patrimonio_comparado(resultados, retornos_referencias, capital_inicial, frequencia='M'):
    """
    Patrimônio (R$) no fim de cada período das estratégias e das referências,
    todas partindo do mesmo capital inicial.

    Parâmetros
    ----------
    resultados : dict {estratégia: dict de backtest.simular_carteira}.
    retornos_referencias : dict {nome: pd.Series de retornos diários} (ex.: Ibovespa, CDI).

    Retorna
    -------
    pd.DataFrame (períodos x séries), índice 'Período'.
    """
    series = {nome: r['extrato']['Patrimônio final (R$)'] for nome, r in resultados.items()}
    # Referências partem do capital inicial na mesma data das estratégias (1ª data de decisão)
    d0 = min(s.index[0] for s in series.values()) if series else None
    for nome, retornos in retornos_referencias.items():
        serie = capital_inicial * (1 + retornos.fillna(0.0)).cumprod()
        if d0 is not None and d0 < serie.index[0]:
            serie = pd.concat([pd.Series(float(capital_inicial), index=[d0]), serie])
        series[nome] = serie
    tabela = pd.DataFrame(series).sort_index().ffill()
    tabela = tabela.groupby(_periodo(tabela.index, frequencia)).last()
    tabela.index.name = 'Período'
    return tabela


def montar_gerencial(resultados_por_janela, retornos_referencias_por_janela, capital_inicial, frequencia='M'):
    """
    Junta o gerencial de todas as janelas e estratégias em tabelas únicas
    (colunas 'Janela' e 'Estratégia' para filtrar no Excel).

    Parâmetros
    ----------
    resultados_por_janela : dict {janela: {estratégia: dict de simular_carteira}}.
    retornos_referencias_por_janela : dict {janela: {nome: pd.Series de retornos}}.

    Retorna
    -------
    dict {'consolidado', 'por_ativo', 'resultado_ativos', 'patrimonio'} de pd.DataFrame.
    """
    consolidado, por_ativo, resultado_ativos, patrimonio = [], [], [], []
    for janela, res in resultados_por_janela.items():
        for estrategia, r in res.items():
            rotulos = {'Janela': janela, 'Estratégia': estrategia}
            c = gerencial_consolidado(r, frequencia).reset_index()
            a = gerencial_por_ativo(r, frequencia)
            t = resultado_por_ativo(r)
            for df in (c, a, t):
                for i, (col, valor) in enumerate(rotulos.items()):
                    df.insert(i, col, valor)
            consolidado.append(c); por_ativo.append(a); resultado_ativos.append(t)
        p = patrimonio_comparado(res, retornos_referencias_por_janela.get(janela, {}),
                                 capital_inicial, frequencia).reset_index()
        p.columns = [c if c == 'Período' else f'{c} (R$)' for c in p.columns]
        p.insert(0, 'Janela', janela)   # uma coluna por série, para plotar direto no Excel
        patrimonio.append(p)
    return {
        'consolidado': pd.concat(consolidado, ignore_index=True),
        'por_ativo': pd.concat(por_ativo, ignore_index=True),
        'resultado_ativos': pd.concat(resultado_ativos, ignore_index=True),
        'patrimonio': pd.concat(patrimonio, ignore_index=True),
    }
