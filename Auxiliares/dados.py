"""
dados.py
Aquisição e tratamento das cotações utilizadas pelas estratégias.
Nenhuma estratégia faz download diretamente: todas recebem as cotações daqui.

Fontes:
- preços, preços de fechamento e volumes: Yahoo Finance (biblioteca yfinance);
- candidatos ao universo investível: carteira teórica do Ibovespa divulgada pela B3;
- CDI: série 12 do SGS/Banco Central.
"""

import base64
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf


def baixar_cotacoes(tickers, data_inicial, data_final):
    """
    Baixa os preços de fechamento ajustados ('Adj Close': proventos e desdobramentos)
    do Yahoo Finance, com as colunas na mesma ordem da lista `tickers`.

    Parâmetros
    ----------
    tickers : list[str]
    data_inicial, data_final : str | datetime
        Intervalo [data_inicial, data_final) — o yfinance exclui a data final.

    Retorna
    -------
    pd.DataFrame com os preços (sem tratamento de faltantes).
    """
    # auto_adjust=False mantém a coluna 'Adj Close' (com o padrão True ela não existe);
    # [tickers] reordena as colunas, pois o yfinance as devolve em ordem alfabética
    cotaçao = yf.download(tickers, data_inicial, data_final, auto_adjust=False)["Adj Close"][tickers]
    return cotaçao


def recortar_periodo(cotaçao, data_inicial, data_final):
    """
    Recorta uma base de cotações já baixada no intervalo [data_inicial, data_final),
    reproduzindo o mesmo recorte que yf.download(tickers, data_inicial, data_final) faria.

    Retorna
    -------
    pd.DataFrame (cópia) com as linhas do período.
    """
    datas = cotaçao.index
    filtro = (datas >= pd.to_datetime(data_inicial)) & (datas < pd.to_datetime(data_final))
    return cotaçao.loc[filtro].copy()


def tratar_cotacoes(cotaçao, tolerancia_dias=10):
    """
    Tratamento das cotações comum aos dois modelos: preenche faltantes com o
    último preço conhecido (ffill). Datas anteriores ao início da série de um
    ativo permanecem NaN (o ativo fica fora até ter dados).

    Ação que deixou de ser negociada (deslistagem, incorporação) fica NaN depois do
    último pregão, para os modelos não a escolherem e o backtest vender a posição
    (universo histórico, 12/11/2026). Uma série que termina a até `tolerancia_dias`
    do fim da base é tratada como ainda negociada (falta pontual de dado no fim).

    Retorna
    -------
    pd.DataFrame tratado.
    """
    tratada = cotaçao.ffill()
    if isinstance(cotaçao, pd.DataFrame) and len(cotaçao) > 0:
        ultimo = cotaçao.apply(lambda serie: serie.last_valid_index())
        fim_base = cotaçao.index[-1]
        for coluna, data in ultimo.items():
            if data is not None and (fim_base - data).days > tolerancia_dias:
                tratada.loc[tratada.index > data, coluna] = float('nan')
    return tratada


def calcular_retornos(cotaçao):
    """
    Calcula os retornos simples diários (pct_change) a partir dos preços.

    Retorna
    -------
    pd.DataFrame de retornos (primeira linha NaN).
    """
    retorno = cotaçao.pct_change()
    return retorno


# Pasta do cache, ao lado deste arquivo (não depende da pasta de onde o main.py é rodado)
PASTA_CACHE = Path(__file__).resolve().parent / 'dados_cache'


# -----------------------------------------------------------------------------
# Universo investível: candidatos (B3) e preços com volume (Yahoo Finance)
# -----------------------------------------------------------------------------
URL_B3_CARTEIRA_DIA = 'https://sistemaswebb3-listados.b3.com.br/indexProxy/indexCall/GetPortfolioDay/'
PADRAO_TICKER_B3 = re.compile(r'^[A-Z]{4}\d{1,2}$')   # ex.: PETR4, VALE3, BPAC11


def _ler_carteira_b3_csv(arquivo):
    """
    Lê o CSV da carteira do Ibovespa baixado manualmente do site da B3
    (botão "Download" da página de composição da carteira). O arquivo tem
    uma linha de título, o cabeçalho e linhas de rodapé (quantidade teórica
    total e redutor); só as linhas cuja 1ª coluna é um código de negociação são lidas.

    Retorna
    -------
    list[str] com os códigos (sem o sufixo .SA).
    """
    for codificacao in ('latin-1', 'utf-8-sig'):
        try:
            linhas = Path(arquivo).read_text(encoding=codificacao).splitlines()
            break
        except UnicodeDecodeError:
            continue
    codigos = []
    for linha in linhas:
        primeiro = linha.split(';')[0].strip()
        if PADRAO_TICKER_B3.match(primeiro):
            codigos.append(primeiro)
    return codigos


def _baixar_carteira_b3(indice='IBOV'):
    """
    Consulta a carteira do dia do índice na API pública da B3 (a mesma usada pela
    página de composição da carteira no site da B3).

    Retorna
    -------
    list[str] com os códigos (sem o sufixo .SA).
    """
    parametros = {'language': 'pt-br', 'pageNumber': 1, 'pageSize': 200, 'index': indice, 'segment': '1'}
    codificado = base64.b64encode(json.dumps(parametros, separators=(',', ':')).encode()).decode()
    resposta = requests.get(URL_B3_CARTEIRA_DIA + codificado, timeout=30,
                            headers={'User-Agent': 'Mozilla/5.0 (TCC backtesting; python-requests)'})
    resposta.raise_for_status()
    resultados = resposta.json().get('results', [])
    codigos = [str(r.get('cod', '')).strip() for r in resultados]
    codigos = [c for c in codigos if PADRAO_TICKER_B3.match(c)]
    if not codigos:
        raise ValueError('A resposta da B3 não trouxe códigos de negociação.')
    return codigos


def carteira_ibovespa(arquivo_manual=None, usar_cache=True):
    """
    Lista de candidatos ao universo investível: ações da carteira atual do
    Ibovespa (B3). Garante que todos os candidatos ainda são negociados em bolsa;
    a seleção em cada janela é feita depois, por liquidez na data de início
    (universo.selecionar_universo).

    Cache (reprodutibilidade): a primeira consulta bem-sucedida é salva em
    dados_cache/carteira_ibovespa.csv, com a data da consulta. Nas execuções
    seguintes a lista é lida desse arquivo, sem acessar a B3. Para atualizar,
    apague o arquivo ou use usar_cache=False.

    Se a API da B3 estiver fora do ar: baixe o CSV no site da B3 (Market Data e
    Índices > Índices > Índices Amplos > Ibovespa > Composição da carteira >
    Download) e informe o caminho em `arquivo_manual`.

    Parâmetros
    ----------
    arquivo_manual : str | None — CSV baixado do site da B3 (tem prioridade sobre a API).
    usar_cache : bool

    Retorna
    -------
    (tickers, data_consulta) : list[str] com sufixo .SA (formato do Yahoo) e a data
    em que a carteira foi obtida.
    """
    arquivo_cache = PASTA_CACHE / 'carteira_ibovespa.csv'

    if usar_cache and arquivo_cache.exists() and arquivo_manual is None:
        tabela = pd.read_csv(arquivo_cache)
        data_consulta = str(tabela['data_consulta'].iloc[0])
        print(f'Carteira do Ibovespa lida do cache: {len(tabela)} ações (consulta de {data_consulta})')
        return list(tabela['ticker']), data_consulta

    if arquivo_manual is not None:
        codigos = _ler_carteira_b3_csv(arquivo_manual)
        origem = f'arquivo {Path(arquivo_manual).name}'
    else:
        try:
            codigos = _baixar_carteira_b3('IBOV')
        except Exception as erro:
            raise RuntimeError(
                'Não foi possível obter a carteira do Ibovespa na B3 '
                f'({erro}). Baixe o CSV no site da B3 (página de composição da carteira '
                'do Ibovespa, botão Download) e informe o caminho em arquivo_manual.'
            ) from erro
        origem = 'API da B3'

    codigos = list(dict.fromkeys(codigos))   # remove repetições, preservando a ordem
    data_consulta = pd.Timestamp.today().strftime('%Y-%m-%d')
    tickers = [f'{c}.SA' for c in codigos]
    print(f'Carteira do Ibovespa obtida ({origem}): {len(tickers)} ações')

    if usar_cache:
        PASTA_CACHE.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'ticker': tickers, 'data_consulta': data_consulta}).to_csv(arquivo_cache, index=False)
        print(f'Carteira salva em cache: {arquivo_cache.name}')
    return tickers, data_consulta


def baixar_precos_e_volume(tickers, data_inicial, data_final, usar_cache=True):
    """
    Baixa do Yahoo Finance, num único download, para todos os candidatos:
    - 'ajustado': preço ajustado por proventos e desdobramentos ('Adj Close'),
      usado para calcular retornos;
    - 'fechamento': preço de fechamento sem ajuste por proventos ('Close');
    - 'volume': quantidade de ações negociadas ('Volume').
    O volume financeiro diário (R$) é fechamento x volume; os dois são ajustados
    apenas por desdobramentos, então o produto é consistente ao longo do tempo.

    Ativos sem dados no Yahoo ficam com colunas vazias (NaN) e não entram no
    universo de nenhuma janela.

    Cache (reprodutibilidade): o download é salvo em dados_cache/ (três CSVs,
    nomeados pelas datas). Nas execuções seguintes os dados são lidos de lá,
    o que congela a base usada nos resultados. Para baixar de novo, apague os
    arquivos ou use usar_cache=False.
    Se algum ativo pedido não estiver no cache (ex.: carteira manual), só ele é
    baixado e acrescentado aos arquivos; os dados já salvos não mudam.

    Retorna
    -------
    dict {'ajustado', 'fechamento', 'volume'} de pd.DataFrame (pregões x tickers), sem tratamento.
    """
    inicio, fim = pd.to_datetime(data_inicial), pd.to_datetime(data_final)
    sufixo = f'{inicio:%Y%m%d}_{fim:%Y%m%d}'
    campos = {'ajustado': 'Adj Close', 'fechamento': 'Close', 'volume': 'Volume'}
    arquivos = {nome: PASTA_CACHE / f'yahoo_{nome}_{sufixo}.csv' for nome in campos}

    tickers = list(tickers)
    em_cache = None
    a_baixar = tickers
    if usar_cache and all(a.exists() for a in arquivos.values()):
        em_cache = {nome: pd.read_csv(a, index_col=0, parse_dates=True) for nome, a in arquivos.items()}
        faltantes = [t for t in tickers if any(t not in df.columns for df in em_cache.values())]
        if not faltantes:
            print(f'Preços e volumes lidos do cache: {len(tickers)} ativos ({sufixo})')
            return {nome: df[tickers] for nome, df in em_cache.items()}
        # Ativos fora do cache (ex.: carteira manual com ações que não estão entre os
        # candidatos): baixa só esses e os acrescenta ao cache, sem alterar os já salvos
        print(f'Fora do cache: {", ".join(faltantes)} — baixando só esses ativos')
        a_baixar = faltantes
        # Releitura exata dos números (round_trip): ao regravar o cache, os valores já
        # salvos ficam idênticos, sem nem o arredondamento da conversão texto -> número
        em_cache = {nome: pd.read_csv(a, index_col=0, parse_dates=True, float_precision='round_trip')
                    for nome, a in arquivos.items()}

    bruto = yf.download(a_baixar, inicio, fim, auto_adjust=False, progress=False)
    novos = {}
    for nome, campo in campos.items():
        if campo in bruto.columns.get_level_values(0):
            df = bruto[campo]
            if isinstance(df, pd.Series):   # versões antigas do yfinance, com um único ativo
                df = df.to_frame(a_baixar[0])
        else:
            df = pd.DataFrame(index=bruto.index)
        novos[nome] = df.reindex(columns=a_baixar)   # ordem da lista; ausentes viram NaN

    sem_dados = [t for t in a_baixar if novos['ajustado'][t].isna().all()]
    if sem_dados:
        print(f'Sem dados no Yahoo (ficam fora do universo): {", ".join(sem_dados)}')

    if em_cache is None:
        dados = novos
    else:
        # Os novos ativos entram no calendário de pregões do cache: os dados já salvos
        # (e os resultados obtidos com eles) não mudam
        dados = {nome: pd.concat([em_cache[nome].drop(columns=a_baixar, errors='ignore'),
                                  novos[nome].reindex(em_cache[nome].index)], axis=1)
                 for nome in campos}

    if usar_cache:
        PASTA_CACHE.mkdir(parents=True, exist_ok=True)
        for nome, a in arquivos.items():
            dados[nome].to_csv(a)
        print(f'Preços e volumes salvos em cache ({sufixo})')
    return {nome: df[tickers] for nome, df in dados.items()}


# -----------------------------------------------------------------------------
# CDI (SGS/Banco Central)
# -----------------------------------------------------------------------------
URL_SGS_CDI = 'https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados'
CABECALHOS_SGS = {
    'User-Agent': 'Mozilla/5.0 (TCC backtesting; python-requests)',
    'Accept': 'application/json',
}
# Erros do lado do servidor (ou excesso de requisições): vale tentar de novo
STATUS_TRANSITORIOS = {429, 500, 502, 503, 504}


def _consultar_sgs(params, tentativas=5, espera_inicial=2.0):
    """
    Faz uma consulta à API do SGS, repetindo-a em erros transitórios
    (502 Bad Gateway, 503, 504, 429, quedas de conexão e timeouts), com
    espera crescente entre as tentativas (2s, 4s, 8s, 16s).

    Erros permanentes (ex.: 400 por período acima de 10 anos) não são repetidos.

    Retorna
    -------
    list[dict] com os registros {'data': 'dd/mm/aaaa', 'valor': '...'}.
    """
    erro = None
    for tentativa in range(1, tentativas + 1):
        try:
            response = requests.get(URL_SGS_CDI, params=params, headers=CABECALHOS_SGS, timeout=30)
        except (requests.ConnectionError, requests.Timeout) as e:
            erro = e
        else:
            if response.status_code == 200:
                return response.json()
            if response.status_code not in STATUS_TRANSITORIOS:
                response.raise_for_status()   # erro permanente: não adianta repetir
            erro = requests.HTTPError(f'{response.status_code} para {response.url}', response=response)

        if tentativa < tentativas:
            espera = espera_inicial * 2 ** (tentativa - 1)
            print(f"  CDI {params['dataInicial']}-{params['dataFinal']}: falha ({erro}); "
                  f"nova tentativa em {espera:.0f}s ({tentativa}/{tentativas - 1})")
            time.sleep(espera)

    raise RuntimeError(
        f"API do BCB indisponível após {tentativas} tentativas "
        f"({params['dataInicial']} a {params['dataFinal']}). Tente mais tarde ou salve a "
        f"série 12 manualmente no arquivo de cache (ver docstring de baixar_cdi)."
    ) from erro


def baixar_cdi(data_inicial, data_final, anos_por_consulta=5, usar_cache=True):
    """
    Baixa a taxa DI diária (série 12 do SGS/Banco Central).

    A API do SGS limita cada consulta a 10 anos; por isso o período é dividido
    em blocos de `anos_por_consulta` anos. Cada bloco é repetido automaticamente
    em caso de instabilidade da API (ver _consultar_sgs).

    Cache: o primeiro download bem-sucedido é salvo em
    dados_cache/cdi_sgs12_AAAAMMDD_AAAAMMDD.csv (datas inicial e final). Nas
    execuções seguintes a série é lida desse arquivo, sem acessar a API. Isso
    congela os dados usados nos backtests (reprodutibilidade). Para baixar de
    novo, apague o arquivo ou use usar_cache=False. Se a API estiver fora do ar,
    a série pode ser salva manualmente nesse arquivo, com as colunas 'data' e
    'CDI' (taxa diária em decimal).

    Parâmetros
    ----------
    data_inicial, data_final : str | datetime (datas inclusivas, como na API).
    anos_por_consulta : int, tamanho de cada bloco consultado (máx. 10).
    usar_cache : bool, se True lê/grava o cache local.

    Retorna
    -------
    pd.Series diária com a taxa em decimal (ex.: 0.0004 = 0,04% no dia), indexada por data.
    """
    inicio, fim = pd.to_datetime(data_inicial), pd.to_datetime(data_final)
    arquivo_cache = PASTA_CACHE / f'cdi_sgs12_{inicio:%Y%m%d}_{fim:%Y%m%d}.csv'

    if usar_cache and arquivo_cache.exists():
        cdi = pd.read_csv(arquivo_cache, index_col='data', parse_dates=['data'])['CDI']
        print(f'CDI lido do cache: {arquivo_cache.name} ({len(cdi)} dias)')
        return cdi

    partes = []
    bloco_inicio = inicio
    while bloco_inicio <= fim:
        bloco_fim = min(bloco_inicio + pd.DateOffset(years=anos_por_consulta) - pd.Timedelta(days=1), fim)
        params = {
            'formato': 'json',
            'dataInicial': bloco_inicio.strftime('%d/%m/%Y'),
            'dataFinal': bloco_fim.strftime('%d/%m/%Y'),
        }
        partes.append(pd.DataFrame(_consultar_sgs(params)))
        bloco_inicio = bloco_fim + pd.Timedelta(days=1)
        time.sleep(0.5)   # pausa curta entre blocos, por cortesia ao servidor

    df = pd.concat(partes, ignore_index=True)
    if df.empty:
        raise ValueError('Não há dados de CDI disponíveis para o período informado.')

    df['data'] = pd.to_datetime(df['data'], format='%d/%m/%Y')
    df['valor'] = pd.to_numeric(df['valor']) / 100   # % ao dia -> decimal

    cdi = df.drop_duplicates('data').set_index('data')['valor'].sort_index()
    cdi.name = 'CDI'

    if usar_cache:
        PASTA_CACHE.mkdir(parents=True, exist_ok=True)
        cdi.to_csv(arquivo_cache)
        print(f'CDI salvo em cache: {arquivo_cache.name} ({len(cdi)} dias)')
    return cdi


def alinhar_cdi(cdi_diario, pregoes):
    """
    Converte o CDI diário em retorno do caixa por pregão da base de preços.

    A taxa DI publicada para o dia d remunera o dinheiro de d até o dia útil
    seguinte. Assim, o caixa mantido do fechamento de um pregão até o fechamento
    do pregão seguinte rende o CDI acumulado de todos os dias nesse intervalo
    (do pregão anterior, inclusive, ao pregão atual, exclusive). Nenhum dia de
    CDI se perde quando os calendários não coincidem exatamente.

    Retorna
    -------
    pd.Series indexada pelos pregões (retorno do caixa em cada pregão; 0 no primeiro).
    """
    fator_acumulado = (1 + cdi_diario).cumprod()
    # Fator acumulado com as taxas dos dias estritamente anteriores a cada pregão
    fator_antes = fator_acumulado.reindex(pregoes - pd.Timedelta(days=1), method='ffill').fillna(1.0)
    fator_antes.index = pregoes
    retorno_caixa = fator_antes / fator_antes.shift(1) - 1
    return retorno_caixa.fillna(0.0)
