"""
planilhas.py
Gravação das tabelas de resultados em Excel, com a formatação padrão do TCC
(baseada no arquivo formatado pelo autor em 27/10/2026):

- cada aba é uma Tabela do Excel (com filtro), no estilo "Estilo TCC":
  cabeçalho azul-escuro com texto branco em negrito e linhas alternadas em cinza claro;
- cabeçalho centralizado e com bordas finas;
- 1ª coluna em negrito e centralizada (estratégia ou data); na coluna de estratégia,
  cores por modelo (Markowitz, Trend Following, 1/N, oráculo e Ibovespa);
- formatos numéricos por coluna: retornos, volatilidade, drawdown, VaR e pesos em %;
  Sharpe, beta, correlação e giro com 2 casas; valores em R$ (colunas '... (R$)') com
  separador de milhar, 2 casas e negativos em vermelho; n com separador de milhar; datas mmm-aa
  (dd/mm/aa quando há mais de uma data no mesmo mês, como no TF negociando por sinal);
- largura das colunas ajustada ao conteúdo.

Só formatação: não altera nenhum valor calculado.
"""

import os
import re

import pandas as pd
from openpyxl.formatting.rule import Rule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.styles.differential import DifferentialStyle
from openpyxl.styles.table import TableStyle, TableStyleElement
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo


# ---------------------------------------------------------------- padrões de formatação

NOME_ESTILO = 'Estilo TCC'
COR_CABECALHO = '215968'   # azul-escuro (tema "Ênfase 5, mais escuro 50%")
COR_LISTRA = 'ECECEC'      # cinza claro das linhas alternadas
COR_TEXTO_CABECALHO = 'FFFFFF'

# Cor de fundo da célula da estratégia (regras condicionais pelo nome)
CORES_ESTRATEGIA = [
    ('endsWith', 'Markowitz', 'FDE9D9'),
    ('containsText', 'Trend', 'E4DFEC'),
    ('endsWith', '1/N', 'DAEEF3'),
    ('containsText', 'Oráculo', 'EBF1DE'),
    ('containsText', 'Ibovespa', 'F2DCDB'),
]

PERCENTUAL = '0.0%'
PERCENTUAL_2 = '0.00%'
DUAS_CASAS = '#,##0.00'
MILHAR = '#,##0'
DATA = r'[$-416]mmm\-yy;@'
DATA_DIARIA = 'dd/mm/yy'   # quando há várias datas no mesmo mês (TF com negociação por sinal)
MOEDA = '#,##0.00;[Red]-#,##0.00'   # valores em R$ (colunas terminadas em '(R$)'); negativos em vermelho

# Formato por nome de coluna (colunas não listadas: 2 casas se forem números decimais)
FORMATOS_COLUNA = {
    'Retorno acumulado': PERCENTUAL,
    'Retorno anualizado': PERCENTUAL,
    'Volatilidade anualizada': PERCENTUAL,
    'Máx. drawdown': PERCENTUAL,
    'Alfa (excesso sobre o CDI, a.a.)': PERCENTUAL,
    'VaR 95% (diário)': PERCENTUAL,
    'VaR 99% (diário)': PERCENTUAL,
    'Custo de transação anual': PERCENTUAL_2,
    'Custo total na janela': PERCENTUAL_2,
    'Presença nos pregões': PERCENTUAL,
    'Volume financeiro médio (R$ milhões)': DUAS_CASAS,
    'Posição no ranking': 'General',
    'n': MILHAR,
    'de n': MILHAR,
    'para n': MILHAR,
    'k (carteiras no topo)': 'General',
    'Rebalanceamentos': 'General',
    'Data': DATA,
}

BORDA_FINA = Side(style='thin')
BORDAS = Border(left=BORDA_FINA, right=BORDA_FINA, top=BORDA_FINA, bottom=BORDA_FINA)
CENTRO_TOPO = Alignment(horizontal='center', vertical='top')


# ---------------------------------------------------------------- funções

def registrar_estilo_tabela(livro):
    """
    Cria no arquivo o estilo de tabela "Estilo TCC" (cabeçalho e linhas alternadas).
    O openpyxl não tem função pública para estilos de tabela personalizados, por
    isso o estilo é acrescentado diretamente à lista de estilos do arquivo.
    """
    if any(e.name == NOME_ESTILO for e in livro._table_styles.tableStyle):
        return
    cabecalho = DifferentialStyle(font=Font(color=COR_TEXTO_CABECALHO),
                                  fill=PatternFill(bgColor=COR_CABECALHO))
    listra = DifferentialStyle(fill=PatternFill(bgColor=COR_LISTRA))
    livro._differential_styles.append(cabecalho)
    id_cabecalho = len(livro._differential_styles.styles) - 1
    livro._differential_styles.append(listra)
    id_listra = len(livro._differential_styles.styles) - 1
    estilo = TableStyle(name=NOME_ESTILO, pivot=False, count=2, tableStyleElement=[
        TableStyleElement(type='headerRow', dxfId=id_cabecalho),
        TableStyleElement(type='firstRowStripe', dxfId=id_listra),
    ])
    livro._table_styles.tableStyle.append(estilo)


def nome_tabela(nome_aba, usados):
    """Nome válido e único para a Tabela do Excel (sem espaços nem símbolos)."""
    nome = re.sub(r'\W', '_', nome_aba).strip('_') or 'Tabela'
    if nome[0].isdigit():
        nome = 'T_' + nome
    base, i = nome, 2
    while nome in usados:
        nome, i = f'{base}_{i}', i + 1
    usados.add(nome)
    return nome


def formatar_aba(ws, df, formato_padrao, nome_da_tabela):
    """Aplica a formatação padrão a uma aba já preenchida com `df` (sem índice)."""
    n_linhas, n_colunas = len(df) + 1, len(df.columns)
    ultima_coluna = get_column_letter(n_colunas)

    # Tabela do Excel com o estilo do TCC (filtro e linhas alternadas)
    tabela = Table(displayName=nome_da_tabela, ref=f'A1:{ultima_coluna}{max(n_linhas, 2)}')
    tabela.tableStyleInfo = TableStyleInfo(name=NOME_ESTILO, showRowStripes=True,
                                           showColumnStripes=False, showFirstColumn=False,
                                           showLastColumn=False)
    ws.add_table(tabela)

    # Cabeçalho: negrito, branco, fundo azul-escuro, centralizado, bordas finas
    for j in range(1, n_colunas + 1):
        c = ws.cell(1, j)
        c.font = Font(bold=True, color=COR_TEXTO_CABECALHO)
        c.fill = PatternFill('solid', fgColor=COR_CABECALHO)
        c.alignment = CENTRO_TOPO
        c.border = BORDAS

    # Formatos numéricos por coluna
    for j, coluna in enumerate(df.columns, start=1):
        serie = df[coluna]
        if pd.api.types.is_datetime64_any_dtype(serie):
            # mmm-aa (padrão do autor); dia/mês/ano se houver datas diferentes no mesmo mês
            datas = serie.dropna().drop_duplicates()
            formato = DATA_DIARIA if datas.dt.to_period('M').duplicated().any() else DATA
        elif coluna in FORMATOS_COLUNA:
            formato = FORMATOS_COLUNA[coluna]
        elif coluna.endswith('(R$)') and pd.api.types.is_numeric_dtype(serie):
            formato = MOEDA
        elif pd.api.types.is_bool_dtype(serie) or not pd.api.types.is_numeric_dtype(serie):
            formato = None
        elif formato_padrao is not None:
            formato = formato_padrao
        elif pd.api.types.is_integer_dtype(serie):
            formato = 'General'
        else:
            formato = DUAS_CASAS
        if formato:
            for i in range(2, n_linhas + 1):
                ws.cell(i, j).number_format = formato

    # 1ª coluna: estratégia ou data em negrito e centralizada
    primeira = df.columns[0]
    if primeira in ('Estratégia', 'Data'):
        for i in range(2, n_linhas + 1):
            c = ws.cell(i, 1)
            c.font = Font(bold=True)
            c.alignment = CENTRO_TOPO
            if primeira == 'Estratégia':
                c.border = BORDAS

    # Cores por estratégia (regras condicionais, como no arquivo do autor)
    if primeira == 'Estratégia' and n_linhas > 1:
        intervalo = f'A2:A{n_linhas}'
        for tipo, texto, cor in CORES_ESTRATEGIA:
            if tipo == 'endsWith':
                formula = f'RIGHT(A2,LEN("{texto}"))="{texto}"'
            else:
                formula = f'NOT(ISERROR(SEARCH("{texto}",A2)))'
            regra = Rule(type=tipo, operator=tipo, text=texto, formula=[formula],
                         dxf=DifferentialStyle(fill=PatternFill(bgColor=cor)))
            ws.conditional_formatting.add(intervalo, regra)

    # Largura das colunas: cabeçalho (+ espaço do botão de filtro) ou maior conteúdo
    for j, coluna in enumerate(df.columns, start=1):
        serie = df[coluna]
        if pd.api.types.is_datetime64_any_dtype(serie):
            conteudo = 8
        elif coluna.endswith('(R$)') and pd.api.types.is_numeric_dtype(serie) and serie.notna().any():
            conteudo = len(f'{serie.abs().max():,.2f}') + 1   # valores em R$ (milhares e milhões)
        elif pd.api.types.is_float_dtype(serie):
            conteudo = 8
        else:
            conteudo = serie.astype(str).str.len().max() if len(serie) else 0
        ws.column_dimensions[get_column_letter(j)].width = max(len(str(coluna)) + 5, conteudo + 3, 10)


def salvar_excel(caminho, abas):
    """
    Salva as tabelas em um arquivo Excel com a formatação padrão do TCC.

    Parâmetros
    ----------
    caminho : str — arquivo de saída (a pasta é criada se não existir).
    abas : list de (nome_da_aba, DataFrame, formato_padrao)
        - o índice do DataFrame vira a 1ª coluna, com o nome do índice
          ('Estratégia' quando o índice não tem nome; 'Data' para datas);
          índice numérico (0, 1, 2...) não é gravado;
        - formato_padrao: formato das colunas numéricas não listadas em
          FORMATOS_COLUNA (ex.: '0.0%' para pesos); None = automático.
    """
    pasta = os.path.dirname(caminho)
    if pasta:
        os.makedirs(pasta, exist_ok=True)

    usados = set()
    with pd.ExcelWriter(caminho, engine='openpyxl') as writer:
        registrar_estilo_tabela(writer.book)
        for nome_aba, df, formato_padrao in abas:
            nome_aba = nome_aba[:31]   # limite do Excel
            df = df.copy()
            if isinstance(df.index, pd.RangeIndex):
                df = df.reset_index(drop=True)   # índice numérico (0, 1, 2...) não é gravado
            else:
                if df.index.name is None:
                    df.index.name = 'Data' if isinstance(df.index, pd.DatetimeIndex) else 'Estratégia'
                df = df.reset_index()
            df.columns = [str(c) for c in df.columns]
            df.to_excel(writer, sheet_name=nome_aba, index=False)
            formatar_aba(writer.sheets[nome_aba], df, formato_padrao, nome_tabela(nome_aba, usados))
