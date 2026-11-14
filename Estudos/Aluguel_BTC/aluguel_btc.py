"""
aluguel_btc.py
Taxa média de aluguel (empréstimo de ações, BTC) das ações da carteira do TCC,
a partir da tabela "Empréstimos de Ativos – Empréstimos Registrados" do
Boletim Diário do Mercado (BDI) da B3, considerando apenas os pregões de
FEVEREIRO de cada ano (amostra reduzida, como proxy da taxa anual).

Uso no TCC: calibrar o custo de aluguel das posições vendidas do Trend Following
(ver pendencias_metodologicas.md no projeto, "Opção A": taxa anual fixa cobrada
diariamente sobre o valor absoluto das posições vendidas).

Por que PDF e não a API?
    A API do BDI (arquivos.b3.com.br/bdi/table/BTBLoanBalance/...) só devolve
    os pregões mais recentes (limitDate = D-21). Para datas antigas, o próprio
    site do BDI baixa o boletim em PDF por
    arquivos.b3.com.br/bdi/download/bdi/AAAA-MM-DD/BDI_<capítulo>_AAAAMMDD.pdf
    (os endereços de armazenamento informados em /bdi/download/status estão
    desatualizados: alguns não existem mais e outros devolvem 403).
    Desde 2026 há o capítulo "Empréstimos de ativos" (BDI_04-2, ~1 MB); antes
    disso só existe o boletim completo (BDI_00, ~16-18 MB e ~700 páginas).

Layout da tabela (conferido nos PDFs de 05/02/2024, 04/02/2025 e 10/02/2026):
    [data] ticker ISIN empresa [mercado] contratos quantidade valor_R$
    doador_min% doador_média% doador_máx% tomador_min% tomador_média% tomador_máx%
    - cada ação aparece em até 3 linhas por pregão (Registro e negociação
      eletrônica D+0/D+1), cada uma com seu volume;
    - em 2024-2025 a coluna "Valor em R$" vem zerada em várias linhas; por isso a
      ponderação usa a QUANTIDADE de ações (no mesmo pregão e na mesma ação,
      ponderar por quantidade ou por valor dá o mesmo resultado).

Dependências: pip install requests pandas pymupdf openpyxl

Saídas:
    aluguel_btc_fev.xlsx   — aba 'Linhas do boletim' (como no PDF), aba 'Diário'
                             (uma linha por ação e pregão),
                             aba 'Por ano' (médias por ação e ano) e
                             aba 'Carteira' (taxa única por ano).
    pdfs_bdi/              — cache dos PDFs baixados (não baixa de novo).
"""

import re
import time
import unicodedata
from pathlib import Path

import pymupdf as fitz  # PyMuPDF: extração de texto de PDF bem mais rápida que pdfplumber
import pandas as pd
import requests


# =============================================================================
# Parâmetros
# =============================================================================
# Carteira base do backtest (main.py), sem o sufixo '.SA' do Yahoo Finance
CARTEIRA = ['ITUB4', 'WEGE3', 'PETR4', 'B3SA3', 'PRIO3',
            'BBAS3', 'ABEV3', 'BBDC4', 'SUZB3', 'RENT3']

# "Últimos 3 anos": fevereiros de 2024, 2025 e 2026 (fev/2026 coincide com a
# data final das janelas do backtest, 11/02/2026)
ANOS = [2024, 2025, 2026]
MES = 2

# Caminhos ao lado deste arquivo (não dependem da pasta de onde o script é rodado)
PASTA_ESTUDO = Path(__file__).resolve().parent
PASTA_PDFS = PASTA_ESTUDO / 'pdfs_bdi'
ARQUIVO_SAIDA = PASTA_ESTUDO / 'aluguel_btc_fev.xlsx'
DEBUG = False   # True: imprime as linhas lidas de cada PDF (útil na 1ª execução)

BDI = 'https://arquivos.b3.com.br/bdi'
SESSAO = requests.Session()
SESSAO.headers.update({'User-Agent': 'Mozilla/5.0 (pesquisa academica - TCC)'})

# Colunas numéricas da tabela, na ordem em que aparecem no boletim
COLUNAS_VOLUME = ['contratos', 'quantidade', 'valor_rs']
COLUNAS_TAXA = ['doador_min', 'doador_media', 'doador_max',
                'tomador_min', 'tomador_media', 'tomador_max']   # % a.a.
COLUNAS_NUM = COLUNAS_VOLUME + COLUNAS_TAXA


# =============================================================================
# 1) Pregões de fevereiro (calendário da própria B3: já exclui o Carnaval)
# =============================================================================
def pregoes_do_mes(ano, mes):
    """Lista os pregões do mês segundo o calendário de dias úteis do BDI."""
    r = SESSAO.get(f'{BDI}/table/workdays',
                   params={'date': f'{ano}-12-31', 'hasHistory': 'true'}, timeout=60)
    r.raise_for_status()
    datas = pd.to_datetime(r.json())
    return sorted(d for d in datas if d.year == ano and d.month == mes)


# =============================================================================
# 2) Endereço e download do PDF de cada pregão
# =============================================================================
def baixar_bytes(url, destino):
    """Baixa em streaming e guarda em cache; devolve None se a B3 responder erro."""
    if destino.exists() and destino.stat().st_size > 0:
        return destino
    destino.parent.mkdir(parents=True, exist_ok=True)
    with SESSAO.get(url, stream=True, timeout=300) as r:
        if r.status_code != 200:
            return None
        tmp = destino.with_suffix('.part')
        with open(tmp, 'wb') as f:
            for bloco in r.iter_content(chunk_size=1 << 20):
                f.write(bloco)
        tmp.replace(destino)
    return destino


def baixar_pdf(data):
    """
    Baixa o PDF do pregão `data` pelo mesmo caminho que o site do BDI usa:
    primeiro tenta o capítulo 'Empréstimos de ativos' (BDI_04-2, existe a partir
    de 2026); se não existir, baixa o boletim completo (BDI_00).
    """
    for capitulo in ('04-2', '00'):
        nome = f'BDI_{capitulo}_{data:%Y%m%d}.pdf'
        url = f'{BDI}/download/bdi/{data:%Y-%m-%d}/{nome}'
        caminho = baixar_bytes(url, PASTA_PDFS / nome)
        if caminho is not None:
            return caminho
    raise ValueError(f'Nenhum PDF disponível para {data.date()}')


# =============================================================================
# 3) Extração da tabela "Empréstimos registrados" do PDF
# =============================================================================
def normalizar(texto):
    """Minúsculas e sem acentos, para localizar títulos de seção com segurança."""
    sem_acento = unicodedata.normalize('NFKD', texto).encode('ascii', 'ignore').decode()
    return sem_acento.lower()


NUMERO_BR = re.compile(r'^-?\d{1,3}(\.\d{3})*(,\d+)?$|^-?\d+(,\d+)?$')
TAXA_BR = re.compile(r'^\d[\d.]*,\d+%$')


def para_float(token):
    """'1.234,56' -> 1234.56 ; '0,05%' -> 0.05"""
    return float(token.rstrip('%').replace('.', '').replace(',', '.'))


def ler_linha(tokens, tickers):
    """
    Interpreta uma linha da tabela 'Empréstimos registrados' já quebrada em tokens.
    Regra: a linha contém um ticker da carteira e TERMINA com 6 taxas em '%'
    (só esta tabela do boletim tem esse formato); os 3 números imediatamente
    antes das taxas são contratos, quantidade e valor em R$.
    Devolve dict ou None.
    """
    pos = next((i for i, t in enumerate(tokens) if t in tickers), None)
    if pos is None or len(tokens) < pos + 10:
        return None
    taxas = tokens[-6:]
    if not all(TAXA_BR.match(t) for t in taxas):
        return None
    numeros = [t for t in tokens[pos + 1:-6] if NUMERO_BR.match(t)]
    if len(numeros) < 3:
        return None
    reg = dict(zip(COLUNAS_VOLUME, [para_float(t) for t in numeros[-3:]]))
    reg.update(zip(COLUNAS_TAXA, [para_float(t) for t in taxas]))
    reg['ticker'] = tokens[pos]
    return reg


def linhas_da_pagina(pagina):
    """
    Reconstrói as linhas da tabela juntando as palavras que estão na mesma
    altura da página (a extração em texto corrido mistura células de linhas
    vizinhas nesses PDFs).
    """
    linhas = {}
    for x0, y0, x1, y1, palavra, *_ in pagina.get_text('words'):
        linhas.setdefault(round((y0 + y1) / 2), []).append((x0, palavra))
    return [[p for _, p in sorted(v)] for _, v in sorted(linhas.items())]


def extrair_emprestimos_registrados(caminho_pdf, tickers):
    """Lê todas as linhas das ações da carteira na tabela 'Empréstimos registrados'."""
    registros = []
    with fitz.open(caminho_pdf) as doc:
        for pagina in doc:
            texto = pagina.get_text('text')
            if '%' not in texto or not any(t in texto for t in tickers):
                continue   # atalho: pula as ~700 páginas sem a tabela
            for tokens in linhas_da_pagina(pagina):
                reg = ler_linha(tokens, tickers)
                if reg:
                    registros.append(reg)
                    if DEBUG:
                        print('   ', ' '.join(tokens))
    return registros


# =============================================================================
# 4) Coleta
# =============================================================================
def coletar(anos=ANOS, mes=MES, tickers=CARTEIRA):
    tickers = set(tickers)
    linhas = []
    for ano in anos:
        for data in pregoes_do_mes(ano, mes):
            try:
                pdf = baixar_pdf(data)
                regs = extrair_emprestimos_registrados(pdf, tickers)
            except Exception as erro:   # um pregão com problema não interrompe a coleta
                print(f'{data.date()}: ERRO — {erro}')
                continue
            faltando = tickers - {r['ticker'] for r in regs}
            print(f'{data.date()}: {len(regs)} linhas'
                  + (f' | sem registro: {sorted(faltando)}' if faltando else ''))
            for r in regs:
                r['data'] = data
            linhas.extend(regs)
            time.sleep(0.5)   # gentileza com o servidor da B3
    if not linhas:
        raise RuntimeError('Nenhuma linha lida: rode com DEBUG = True e confira o layout do PDF.')
    df = pd.DataFrame(linhas)
    df['ano'] = df['data'].dt.year
    return df[['data', 'ano', 'ticker'] + COLUNAS_NUM]


# =============================================================================
# 5) Médias
# =============================================================================
def media_ponderada(g, coluna, peso='quantidade'):
    if g[peso].sum() == 0:
        return float('nan')
    return (g[coluna] * g[peso]).sum() / g[peso].sum()


def taxa_diaria(df):
    """
    Junta as até 3 linhas (mercados) de cada ação em cada pregão: taxa do dia =
    média das taxas médias ponderada pela quantidade emprestada em cada mercado.
    """
    return (df.groupby(['ano', 'data', 'ticker'])
              .apply(lambda g: pd.Series({
                  'tomador_media': media_ponderada(g, 'tomador_media'),
                  'doador_media': media_ponderada(g, 'doador_media'),
                  'quantidade': g['quantidade'].sum(),
                  'contratos': g['contratos'].sum(),
              }), include_groups=False)
              .reset_index()
              .dropna(subset=['tomador_media']))


def resumir(df):
    """
    Por ação e ano (taxas em % a.a.):
      - tomador_pond: taxa média do TOMADOR ponderada pela quantidade emprestada
        -> custo efetivo de quem vende a descoberto (a usar no TF);
      - tomador_simples: média simples das taxas diárias (robustez);
      - doador_pond: taxa recebida pelo doador.
    """
    dia = taxa_diaria(df)
    por_ano = (dia.groupby(['ticker', 'ano'])
                  .apply(lambda g: pd.Series({
                      'tomador_pond': media_ponderada(g, 'tomador_media'),
                      'tomador_simples': g['tomador_media'].mean(),
                      'doador_pond': media_ponderada(g, 'doador_media'),
                      'pregoes': g['data'].nunique(),
                      'quantidade': g['quantidade'].sum(),
                  }), include_groups=False)
                  .reset_index())

    # Taxa única da carteira por ano: média simples entre as ações (todas com o
    # mesmo peso, como no 1/N) e mediana (menos sensível a um papel "apertado")
    carteira = (por_ano.groupby('ano')['tomador_pond']
                       .agg(media_entre_acoes='mean', mediana_entre_acoes='median')
                       .reset_index())
    return dia, por_ano, carteira


# =============================================================================
if __name__ == '__main__':
    diario = coletar()
    dia, por_ano, carteira = resumir(diario)

    tabela = por_ano.pivot(index='ticker', columns='ano', values='tomador_pond').round(2)
    print('\nTaxa média do tomador (% a.a., ponderada por volume) — fevereiro de cada ano')
    print(tabela)
    print('\nTaxa única da carteira (% a.a.)')
    print(carteira.round(2))

    with pd.ExcelWriter(ARQUIVO_SAIDA) as w:
        diario.to_excel(w, sheet_name='Linhas do boletim', index=False)
        dia.to_excel(w, sheet_name='Diário', index=False)
        por_ano.to_excel(w, sheet_name='Por ano', index=False)
        carteira.to_excel(w, sheet_name='Carteira', index=False)
    print(f'\nSalvo em {ARQUIVO_SAIDA}')
