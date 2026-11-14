"""
cotahist.py
Série histórica oficial da B3 (arquivos COTAHIST) e composição histórica do Ibovespa:
base do universo sem viés de sobrevivência (decisão de 12/11/2026).

Por que a COTAHIST: o Yahoo Finance não guarda as ações que saíram da bolsa (BRFS3,
CIEL3, BRML3, GNDI3, SULA11, NTCO3, FIBR3...), e várias delas estavam entre as mais
líquidas do Ibovespa nas datas de seleção. A COTAHIST tem todos os negócios do mercado
à vista, inclusive de empresas deslistadas.

Fluxo:
1. `composicao_na_data`: candidatos = ações da carteira teórica do Ibovespa vigente
   na data de seleção (arquivo composicao_ibovespa.csv, com as fontes).
2. `ler_cotahist`: lê os arquivos anuais COTAHIST_AAAA.ZIP (mercado à vista, lote padrão).
3. `series_encadeadas`: monta a série de cada código, seguindo as mudanças de código
   da mesma ação (ex.: KROT3 -> COGN3), validadas pela continuidade do preço.
4. `dados_historicos`: preço ajustado, fechamento e volume no formato usado por
   universo.ranking_liquidez. Volume = volume financeiro oficial da B3. Preço:
   Yahoo ajustado (código atual) quando confere com a COTAHIST; senão, COTAHIST
   ajustada só por desdobramentos e grupamentos (sem proventos).
   Ação deslistada: preço NaN depois do último pregão (o backtest liquida a posição).

Formato do COTAHIST (layout da B3): registro tipo 01, colunas fixas; preços com 2 casas
decimais implícitas e divididos pelo fator de cotação (FATCOT).
"""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

PASTA_AUXILIARES = Path(__file__).resolve().parent
ARQUIVO_COMPOSICAO = PASTA_AUXILIARES / 'composicao_ibovespa.csv'
PASTA_COTAHIST = PASTA_AUXILIARES / 'dados_cache' / 'cotahist'
ARQUIVO_EXTRAIDO = PASTA_AUXILIARES / 'dados_cache' / 'cotahist_extraido.csv'

# Mudanças de código da MESMA ação (troca de código ou conversão 1:1). A série segue
# para o código novo só se o preço for contínuo na passagem (ver series_encadeadas).
# Incorporações por outra empresa (ex.: GNDI3 -> HAPV3, BRFS3 -> MBRF3) NÃO entram:
# a ação termina no último pregão e o backtest vende a posição a esse preço.
# Também fica de fora VALE5 -> VALE3 (conversão de 1 PNA em 0,9342 ON, não 1:1).
MUDANCAS_CODIGO = {
    'BVMF3': 'B3SA3',    # BM&FBovespa -> B3 (2017)
    'KROT3': 'COGN3',    # Kroton -> Cogna (2019)
    'ESTC3': 'YDUQ3',    # Estácio -> Yduqs (2019)
    'RUMO3': 'RAIL3',    # Rumo
    'NATU3': 'NTCO3',    # Natura -> Natura &Co (2019); o código NATU3 volta em 2024
    'NTCO3': 'NATU3',    # Natura &Co -> Natura (2024)
    'SUZB5': 'SUZB3',    # conversão das PNA em ON (2017)
    'PCAR4': 'PCAR3',    # GPA: conversão das PN em ON (2020)
    'TIMP3': 'TIMS3',    # TIM Participações -> TIM S.A. (2020)
    'VIVT4': 'VIVT3',    # Telefônica Brasil: conversão das PN em ON (2020)
    'BRDT3': 'VBBR3',    # BR Distribuidora -> Vibra (2021)
    'BTOW3': 'AMER3',    # B2W -> Americanas S.A. (2021)
    'VVAR3': 'VIIA3',    # Via Varejo -> Via (2021)
    'VIIA3': 'BHIA3',    # Via -> Casas Bahia (2023)
    'SMLE3': 'SMLS3',    # Smiles (2017)
    'TBLE3': 'EGIE3',    # Tractebel -> Engie Brasil (2016)
    'MRFG3': 'MBRF3',    # Marfrig -> MBRF (2025)
    'ELET3': 'AXIA3',    # Eletrobras -> Axia (2025)
    'ELET6': 'AXIA6',
    'CCRO3': 'MOTV3',    # CCR -> Motiva (2025)
    'EMBR3': 'EMBJ3',    # Embraer (2025)
    'CPLE6': 'CPLE3',    # Copel: migração para o Novo Mercado (2025)
    'JBSS3': 'JBSS32',   # JBS: ações viram BDRs com a listagem nos EUA (2025)
}

# Continuidade exigida na troca de código: preço do 1º pregão do código novo dividido
# pelo do último pregão do código antigo, e intervalo máximo entre os dois pregões
RAZAO_MAX_CONTINUIDADE = 1.15
INTERVALO_MAX_DIAS = 15

# Desdobramentos/grupamentos detectados por saltos de preço que batem com uma fração simples
# Só razões inteiras (k:1 ou 1:k): frações como 2/9 confundiriam quedas reais (ex.: AMER3 em jan/2023)
FATORES_SPLIT = sorted({float(k) for k in range(2, 101)} | {1 / k for k in range(2, 101)})
TOLERANCIA_SPLIT = 0.04

# Grupamentos em que o preço também se moveu muito no dia (a detecção pela razão inteira
# erraria o fator). Fator = ações novas por ação antiga (grupamento 30:1 -> 1/30).
# Fontes: fatos relevantes e notícias da época (InfoMoney, Suno, Análise de Ações).
EVENTOS_CONHECIDOS = {
    ('IRBR3', '2023-01-25'): 1 / 30,    # IRB: grupamento 30:1 (ação caiu 20,9% no 1º pregão)
    ('BHIA3', '2023-12-15'): 1 / 25,    # Casas Bahia: grupamento 25:1 (queda de ~10% no dia)
    ('AMER3', '2024-08-27'): 1 / 100,   # Americanas: grupamento 100:1 (alta de ~40% no dia)
}


# -----------------------------------------------------------------------------
# Composição histórica do Ibovespa
# -----------------------------------------------------------------------------
def carregar_composicoes(arquivo=ARQUIVO_COMPOSICAO):
    """Carteiras teóricas do Ibovespa (uma linha por código e carteira), com as fontes."""
    tabela = pd.read_csv(arquivo, parse_dates=['inicio_vigencia', 'fim_vigencia'])
    tabela['codigo'] = tabela['codigo'].str.strip().str.upper()
    return tabela


def composicao_na_data(composicoes, data):
    """
    Códigos da carteira do Ibovespa vigente na data (ou, entre duas carteiras, a última
    que começou antes da data).

    Retorna
    -------
    (codigos, carteira) : list[str] sem sufixo e o rótulo da carteira (ex.: '2021-1').
    """
    data = pd.to_datetime(data)
    vigentes = composicoes[composicoes['inicio_vigencia'] <= data]
    if vigentes.empty:
        raise ValueError(f'Nenhuma carteira do Ibovespa em composicao_ibovespa.csv começa antes de {data.date()}.')
    inicio = vigentes['inicio_vigencia'].max()
    carteira = vigentes[vigentes['inicio_vigencia'] == inicio]
    if data > carteira['fim_vigencia'].iloc[0] + pd.Timedelta(days=10):
        raise ValueError(f'A carteira {carteira["carteira"].iloc[0]} terminou em '
                         f'{carteira["fim_vigencia"].iloc[0].date()}; falta a carteira vigente em {data.date()}.')
    return list(carteira['codigo']), carteira['carteira'].iloc[0]


# -----------------------------------------------------------------------------
# Leitura da COTAHIST
# -----------------------------------------------------------------------------
def _ler_arquivo(caminho, codigos):
    """Lê um COTAHIST (.ZIP ou .TXT), só mercado à vista (TPMERC 010) e os códigos pedidos."""
    caminho = Path(caminho)
    if caminho.suffix.upper() == '.ZIP':
        with zipfile.ZipFile(caminho) as z:
            nome = [n for n in z.namelist() if n.upper().startswith('COTAHIST')][0]
            return _filtrar(io.TextIOWrapper(z.open(nome), encoding='latin-1'), codigos)
    with open(caminho, encoding='latin-1') as arquivo:
        return _filtrar(arquivo, codigos)


def _filtrar(linhas, codigos):
    """Registros do mercado à vista (TPMERC 010) dos códigos pedidos, linha a linha."""
    registros = []
    for linha in linhas:
        if linha[:2] != '01' or linha[24:27] != '010':
            continue
        codigo = linha[12:24].strip()
        if codigo not in codigos:
            continue
        fator = int(linha[210:217])
        registros.append((linha[2:10], codigo, linha[10:12],
                          int(linha[108:121]) / 100 / fator,     # PREULT (R$ por ação)
                          int(linha[152:170]),                    # QUATOT (ações)
                          int(linha[170:188]) / 100))             # VOLTOT (R$)
    return registros


def ler_cotahist(codigos, pasta=PASTA_COTAHIST, arquivo_cache=ARQUIVO_EXTRAIDO, usar_cache=True):
    """
    Fechamento, quantidade e volume financeiro diários dos códigos pedidos, de todos os
    arquivos COTAHIST da pasta. O extrato fica em cache (cotahist_extraido.csv); se faltar
    algum código, os arquivos são lidos de novo.

    Retorna
    -------
    pd.DataFrame com colunas data, codigo, codbdi, fechamento, quantidade, volume (R$).
    """
    codigos = set(codigos)
    arquivo_codigos = Path(arquivo_cache).with_suffix('.codigos.txt')   # códigos já pedidos
    if usar_cache and Path(arquivo_cache).exists() and arquivo_codigos.exists():
        ja_pedidos = set(arquivo_codigos.read_text().split())
        if codigos <= ja_pedidos:
            extraido = pd.read_csv(arquivo_cache, parse_dates=['data'], dtype={'codbdi': str})
            print(f'COTAHIST lida do cache: {extraido["codigo"].nunique()} códigos')
            return extraido[extraido['codigo'].isin(codigos)].reset_index(drop=True)
        codigos |= ja_pedidos   # relê os arquivos para todos os códigos (os antigos e os novos)

    arquivos = sorted(Path(pasta).glob('COTAHIST_A*.*'))
    if not arquivos:
        raise FileNotFoundError(
            f'Nenhum arquivo COTAHIST em {pasta}. Baixe os arquivos anuais (COTAHIST_AAAAAA.ZIP) em '
            'B3 > Market Data e Índices > Séries Históricas > Cotações Históricas e salve nessa pasta.')
    registros = []
    for arquivo in arquivos:
        registros += _ler_arquivo(arquivo, codigos)
        print(f'  COTAHIST: {arquivo.name} lido')
    extraido = pd.DataFrame(registros, columns=['data', 'codigo', 'codbdi', 'fechamento', 'quantidade', 'volume'])
    extraido['data'] = pd.to_datetime(extraido['data'], format='%Y%m%d')
    # Lote padrão (BDI 02) primeiro; outros BDIs (ex.: 12) só em dias sem negócio no lote padrão
    extraido['prioridade'] = (extraido['codbdi'] != '02').astype(int)
    extraido = (extraido.sort_values(['codigo', 'data', 'prioridade'])
                .drop_duplicates(['codigo', 'data']).drop(columns='prioridade').reset_index(drop=True))

    if usar_cache:
        Path(arquivo_cache).parent.mkdir(parents=True, exist_ok=True)
        extraido.to_csv(arquivo_cache, index=False)
        arquivo_codigos.write_text('\n'.join(sorted(codigos)))
        print(f'COTAHIST extraída e salva em cache: {Path(arquivo_cache).name} ({len(codigos)} códigos pedidos)')
    return extraido


def codigos_necessarios(codigos):
    """Os códigos pedidos, seus códigos anteriores e seus sucessores em MUDANCAS_CODIGO."""
    todos = []
    for codigo in codigos:
        for atual in _antecessores(codigo):
            while atual and atual not in todos:
                todos.append(atual)
                atual = MUDANCAS_CODIGO.get(atual)
    return todos


# -----------------------------------------------------------------------------
# Séries encadeadas (mesma ação, com mudanças de código)
# -----------------------------------------------------------------------------
def _trecho(dados_codigo, desde):
    """Pregões do código a partir de `desde`, até a primeira interrupção longa (código reutilizado)."""
    trecho = dados_codigo[dados_codigo['data'] >= desde].sort_values('data')
    if trecho.empty:
        return trecho
    saltos = trecho['data'].diff() > pd.Timedelta(days=90)
    if saltos.any():
        trecho = trecho.loc[:saltos.idxmax()].iloc[:-1]
    return trecho


def serie_encadeada(extraido, codigo, data_inicio):
    """
    Série da ação negociada com `codigo` em `data_inicio`, seguindo as mudanças de código.

    Retorna
    -------
    (serie, caminho) : pd.DataFrame (data x fechamento, quantidade, volume) e a lista de
    (código, primeira data, última data) percorrida, com o motivo do fim da série.
    """
    por_codigo = {c: d for c, d in extraido.groupby('codigo')}
    fim_base = extraido['data'].max()
    if codigo not in por_codigo:
        return pd.DataFrame(columns=['fechamento', 'quantidade', 'volume']), [(codigo, None, None, 'sem dados')]

    # Começa no trecho do código que inclui a data de início (códigos reutilizados, como NATU3)
    d = por_codigo[codigo].sort_values('data')
    antes = d[d['data'] <= data_inicio]
    desde = antes['data'].iloc[0] if not antes.empty else d['data'].iloc[0]
    if not antes.empty:
        lacunas = antes['data'].diff() > pd.Timedelta(days=90)
        if lacunas.any():
            desde = antes.loc[lacunas[lacunas].index[-1], 'data']
    partes, caminho = [], []
    atual, trecho = codigo, _trecho(d, desde)
    while True:
        partes.append(trecho)
        ultima = trecho['data'].iloc[-1]
        novo = MUDANCAS_CODIGO.get(atual)
        motivo = ('negociada até o fim da base' if (fim_base - ultima).days <= 10
                  else 'fim (deixou de ser negociada)')
        if novo is not None and novo in por_codigo:
            seguinte = _trecho(por_codigo[novo], ultima + pd.Timedelta(days=1))
            if not seguinte.empty:
                intervalo = (seguinte['data'].iloc[0] - ultima).days
                razao = seguinte['fechamento'].iloc[0] / trecho['fechamento'].iloc[-1]
                if intervalo <= INTERVALO_MAX_DIAS and 1 / RAZAO_MAX_CONTINUIDADE <= razao <= RAZAO_MAX_CONTINUIDADE:
                    caminho.append((atual, trecho['data'].iloc[0], ultima, f'continua em {novo}'))
                    atual, trecho = novo, seguinte
                    continue
                motivo = f'fim (sem continuidade para {novo}: {intervalo} dias, preço x{razao:.2f})'
        elif novo is not None:
            motivo = f'fim ({novo} sem dados)'
        caminho.append((atual, trecho['data'].iloc[0], ultima, motivo))
        break

    serie = pd.concat(partes).set_index('data')[['fechamento', 'quantidade', 'volume']]
    return serie[~serie.index.duplicated()], caminho


def ajustar_desdobramentos(fechamento, eventos_conhecidos=None):
    """
    Ajusta uma série de fechamentos não ajustada por desdobramentos e grupamentos,
    detectados por saltos diários que batem com frações simples (ex.: 1:2, 10:1, 1:25).
    Proventos não são ajustados (limitação: subestima o retorno dessas ações).

    Retorna
    -------
    (ajustado, eventos) : pd.Series ajustada (preços antigos na escala atual) e lista de eventos.
    """
    razao = fechamento / fechamento.shift(1)
    fator = pd.Series(1.0, index=fechamento.index)
    eventos = []
    eventos_conhecidos = eventos_conhecidos or {}
    for data, r in razao.dropna().items():
        if data in eventos_conhecidos:
            # Mesma convenção da detecção: razão do dia x fator ~ 1 (grupamento 30:1 -> 1/30)
            fator.loc[data] = eventos_conhecidos[data]
            eventos.append((data, r, eventos_conhecidos[data]))
            continue
        if 1 / 1.8 < r < 1.8:
            continue
        candidato = min(FATORES_SPLIT, key=lambda f: abs(np.log(r * f)))
        if abs(np.log(r * candidato)) < TOLERANCIA_SPLIT:
            fator.loc[data] = candidato
            eventos.append((data, r, candidato))
    # Fator acumulado: preços antes de cada evento são divididos pelo fator do evento
    acumulado = fator[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return fechamento / acumulado, eventos


# -----------------------------------------------------------------------------
# Dados no formato do universo (ranking_liquidez) e do backtest
# -----------------------------------------------------------------------------
def _antecessores(codigo):
    """Códigos anteriores da mesma ação, do mais antigo ao próprio código (ex.: COGN3 -> [KROT3, COGN3])."""
    inverso = {novo: antigo for antigo, novo in MUDANCAS_CODIGO.items()}
    cadeia = [codigo]
    while cadeia[0] in inverso and inverso[cadeia[0]] not in cadeia:
        cadeia.insert(0, inverso[cadeia[0]])
    return cadeia


def serie_da_acao(extraido, codigo, data_inicio, data_selecao):
    """
    Série da ação negociada com `codigo` na data de seleção, desde `data_inicio`: começa
    no código anterior, se a ação mudou de código no meio do caminho (ex.: a COGN3 de
    2020 era KROT3 em 2019), e segue para os códigos seguintes.
    """
    data_inicio, data_selecao = pd.to_datetime(data_inicio), pd.to_datetime(data_selecao)
    for raiz in _antecessores(codigo):
        serie, caminho = serie_encadeada(extraido, raiz, data_inicio)
        if any(a is not None and a <= data_selecao <= b for c, a, b, _ in caminho):
            return serie, caminho
    return serie_encadeada(extraido, codigo, data_selecao)


def dados_historicos(codigos, data_inicio, data_selecao, pregoes, extraido, yahoo_ajustado=None,
                     concordancia_minima=0.90, cobertura_minima=0.98, tolerancia_retorno=0.005):
    """
    Preço ajustado, fechamento e volume dos códigos (como negociados na data de seleção),
    desde `data_inicio` (início da janela de liquidez), no calendário de pregões `pregoes`,
    para o ranking de liquidez e o backtest.

    - 'volume' x 'fechamento' = volume financeiro oficial da B3 (VOLTOT): 'fechamento' é o
      preço médio do dia (VOLTOT / QUATOT) e 'volume', a quantidade negociada;
    - 'ajustado': Yahoo ajustado do último código da série quando ele cobre a série
      (>= cobertura_minima dos pregões) e os retornos conferem com a COTAHIST (em pelo menos
      concordancia_minima dos dias, diferença de retorno diário <= tolerancia_retorno; os dias
      restantes são proventos, cisões e erros pontuais); senão, a COTAHIST ajustada por
      desdobramentos (sem proventos). NaN depois do último pregão da ação.

    Retorna
    -------
    (dados, diagnostico) : dict {'ajustado', 'fechamento', 'volume', 'negociado'} de pd.DataFrame
    (pregões x 'CODIGO.SA') e pd.DataFrame com a origem do preço e o caminho de cada código.
    """
    ajustado, fechamento, volume, linhas = {}, {}, {}, []
    for codigo in codigos:
        coluna = f'{codigo}.SA'
        serie, caminho = serie_da_acao(extraido, codigo, data_inicio, data_selecao)
        linha = {'Código': coluna, 'Caminho': ' -> '.join(f'{c} ({a.date() if a is not None else "-"} a '
                                                         f'{b.date() if b is not None else "-"})'
                                                         for c, a, b, _ in caminho),
                 'Fim da série': caminho[-1][3]}
        if serie.empty:
            ajustado[coluna] = fechamento[coluna] = volume[coluna] = pd.Series(np.nan, index=pregoes)
            linha.update({'Origem do preço': 'sem dados na COTAHIST', 'Último pregão': None})
            linhas.append(linha)
            continue

        serie = serie[serie.index.isin(pregoes)]
        ultimo = serie.index.max()
        com_negocio = serie['quantidade'] > 0
        fechamento[coluna] = (serie['volume'] / serie['quantidade']).where(com_negocio).reindex(pregoes)
        volume[coluna] = serie['quantidade'].reindex(pregoes)

        codigos_caminho = {c for c, _, _, _ in caminho}
        conhecidos = {pd.Timestamp(d): f for (c, d), f in EVENTOS_CONHECIDOS.items() if c in codigos_caminho}
        cotahist_aj, eventos = ajustar_desdobramentos(serie['fechamento'], conhecidos)
        origem = 'COTAHIST (ajuste só por desdobramentos)'
        preco = cotahist_aj
        codigo_final = caminho[-1][0]
        if yahoo_ajustado is not None and f'{codigo_final}.SA' in yahoo_ajustado.columns:
            y = yahoo_ajustado[f'{codigo_final}.SA'].reindex(serie.index)

            def confere(trecho):
                """Cobertura do Yahoo e fração de dias em que os retornos batem com a COTAHIST."""
                yy, cc = y.loc[trecho], cotahist_aj.loc[trecho]
                diferenca = (yy.pct_change() - cc.pct_change()).abs().dropna()
                return yy.notna().mean(), ((diferenca <= tolerancia_retorno).mean() if len(diferenca) else 0.0)

            cobertura, concordancia = confere(serie.index)
            inicio_final = caminho[-1][1]
            if cobertura >= cobertura_minima and concordancia >= concordancia_minima:
                preco = y
                origem = f'Yahoo ({codigo_final}.SA, ajustado; concorda com a COTAHIST em {concordancia:.0%} dos dias)'
            elif len(caminho) > 1 and inicio_final is not None:
                # O Yahoo do código atual pode não ter o histórico do código anterior (ex.: SUZB5 ->
                # SUZB3, cujo SUZB3 antigo era outra ação): usa o Yahoo só no trecho do código
                # atual e a COTAHIST antes, emendadas no 1º pregão do código atual
                trecho = serie.index[serie.index >= inicio_final]
                cob_f, conc_f = confere(trecho)
                if len(trecho) > 20 and cob_f >= cobertura_minima and conc_f >= concordancia_minima:
                    escala = y.loc[trecho[0]] / cotahist_aj.loc[trecho[0]]
                    preco = pd.concat([cotahist_aj[serie.index < inicio_final] * escala, y.loc[trecho]])
                    origem = (f'COTAHIST até {inicio_final.date()} e Yahoo ({codigo_final}.SA, ajustado) depois '
                              f'(concorda em {conc_f:.0%} dos dias do trecho)')
                else:
                    origem += (f' — Yahoo {codigo_final}.SA recusado (cobertura {cobertura:.0%}, '
                               f'concordância {concordancia:.0%})')
            else:
                origem += (f' — Yahoo {codigo_final}.SA recusado (cobertura {cobertura:.0%}, '
                           f'concordância {concordancia:.0%})')
        # Dentro da vida da ação: dias sem negócio repetem o último preço; depois do último pregão, NaN
        preco = preco.reindex(pregoes)
        preco = preco.ffill().where(pregoes <= ultimo)
        ajustado[coluna] = preco
        linha.update({'Origem do preço': origem, 'Último pregão': ultimo.date(),
                      'Desdobramentos detectados': '; '.join(f'{d.date()} (x{1 / f:.3g})' for d, _, f in eventos)})
        linhas.append(linha)

    # 'negociado': preço só nos dias com negócio (presença e histórico no ranking de liquidez)
    dados = {'ajustado': pd.DataFrame(ajustado), 'fechamento': pd.DataFrame(fechamento),
             'volume': pd.DataFrame(volume), 'negociado': pd.DataFrame(fechamento)}
    return dados, pd.DataFrame(linhas)
