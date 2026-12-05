"""
graficos.py
Funções de visualização. Recebem resultados já calculados e apenas desenham.
Para exibir as figuras, chame plt.show() (feito ao final do main.py).

Padrão visual do TCC (definido em 27/10/2026)
---------------------------------------------
Todos os gráficos usam o mesmo estilo (aplicado ao importar este módulo):
- fundo branco, só os eixos esquerdo e inferior, grade horizontal clara;
- linhas finas (1,8 pt), títulos curtos alinhados à esquerda;
- legenda sem moldura, abaixo da área do gráfico;
- eixos de retorno, drawdown e volatilidade em %; datas em mm/aa ou aaaa
  (independente do idioma do sistema).

Paleta (azul-marinho/azul como base; âmbar, verde-escuro e cinza para separar):
cada série tem uma cor FIXA, a mesma em todas as janelas, para o leitor
reconhecer a estratégia de um gráfico para o outro. A paleta foi conferida
com um validador de cores (contraste e separação inclusive para daltonismo
protan/deutan).

Revisão de 15/11/2026: fontes maiores; eixos, valores e rótulos em preto (contraste);
sem título dentro do gráfico (o título vai no TCC). O título passa a ser o nome da
janela do plt.show() e o nome do arquivo PNG salvo por salvar_figuras().

Impressão em preto e branco (decisão de 12/11/2026): a versão digital continua
colorida, mas cada série também tem traço, marcador e espessura próprios
(ESTILO_SERIES, ESTILO_JANELA), de modo que os gráficos continuam legíveis numa
impressão sem cor. Os marcadores são esparsos (markevery), para não poluir as linhas.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from Auxiliares.metricas import volatilidade_ativo


# =============================================================================
# Paleta e estilo
# =============================================================================

MARINHO = '#2B5094'   # azul-marinho
AZUL = '#3E95E6'      # azul médio
AMBAR = '#D98E04'
VERDE = '#1F7A4D'     # verde-escuro
CINZA = '#A3A8AE'
GRAFITE = '#2B2F36'

COR_TEXTO = '#1F2328'
COR_TEXTO_SECUNDARIO = '#5B6370'
COR_EIXO = '#9AA0A6'
COR_GRADE = '#E6E9EE'

# Estratégias e referências: (cor, traço, espessura, marcador). A busca é por trecho
# do nome, na ordem abaixo (o oráculo vem antes do Markowitz, pois contém a palavra).
# Traço + marcador distinguem as séries mesmo sem cor (impressão em preto e branco).
ESTILO_SERIES = [
    ('Oráculo',         VERDE,   (0, (5, 2)),                1.6, 'D'),   # Markowitz ex post (hipotético)
    ('Markowitz',       MARINHO, '-',                        2.0, 'o'),
    ('Trend',           AZUL,    '-',                        2.4, 's'),
    ('1/N',             AMBAR,   (0, (6, 2, 1, 2)),          1.8, '^'),   # traço-ponto
    ('Ibovespa',        CINZA,   (0, (3, 1, 1, 1, 1, 1)),    1.8, None),  # traço-ponto-ponto
    ('CDI',             GRAFITE, (0, (1, 2)),                1.4, None),  # pontilhado (livre de risco)
]

# Marcadores esparsos: fração da diagonal do gráfico entre dois marcadores
ESPACAMENTO_MARCADORES = 0.08
TAMANHO_MARCADOR = 7

# Janelas de avaliação (gráfico de convergência): marcador e traço próprios
ESTILO_JANELA = {
    '1 ano': ('o', '-'),
    '3 anos': ('s', (0, (5, 2))),
    '5 anos': ('^', (0, (6, 2, 1, 2))),
    'Covid': ('D', (0, (1, 2))),
    'Bull market': ('v', (0, (3, 1, 1, 1, 1, 1))),
}

# Janelas de avaliação (gráfico de convergência): crise em âmbar, crescimento em verde
CORES_JANELA = {
    '1 ano': AZUL,
    '3 anos': MARINHO,
    '5 anos': GRAFITE,
    'Covid': AMBAR,
    'Bull market': VERDE,
}

# Ordem de reserva para séries sem cor definida (nunca gera cores novas)
CORES_RESERVA = [MARINHO, AZUL, AMBAR, VERDE, CINZA, GRAFITE]

# Gradiente sequencial (uma só matiz, claro -> escuro) para valores contínuos, como o Sharpe
GRADIENTE_AZUL = mcolors.LinearSegmentedColormap.from_list(
    'tcc_azul', ['#C9DDF3', AZUL, '#1B3566'])

ESTILO = {
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'figure.dpi': 110,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'figure.constrained_layout.use': True,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 12,
    'text.color': 'black',
    'axes.labelcolor': 'black',
    'axes.labelsize': 13,
    'axes.titlesize': 12,
    'axes.titleweight': 'semibold',
    'axes.titlelocation': 'left',
    'axes.titlepad': 10,
    'axes.edgecolor': 'black',
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'axes.grid.axis': 'y',
    'axes.axisbelow': True,
    'grid.color': COR_GRADE,
    'grid.linewidth': 0.8,
    'xtick.color': 'black',
    'ytick.color': 'black',
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'xtick.major.size': 3,
    'ytick.major.size': 0,
    'lines.linewidth': 1.8,
    'lines.solid_capstyle': 'round',
    'legend.frameon': False,
    'legend.fontsize': 12,
    'axes.prop_cycle': plt.cycler(color=CORES_RESERVA),
}


def aplicar_estilo():
    """Aplica o padrão visual do TCC a todos os gráficos criados depois da chamada."""
    plt.rcParams.update(ESTILO)


aplicar_estilo()   # vale para qualquer script que importe este módulo


# =============================================================================
# Registro e gravação das figuras (15/11/2026)
# =============================================================================
# Cada função de gráfico registra a figura com um nome (o antigo título) e uma subpasta.
# salvar_figuras() grava todas em <pasta>/<subpasta>/<nome>.png; o plt.show() continua
# exibindo as mesmas figuras, com o nome na barra da janela.

FIGURAS = []   # (figura, subpasta, nome)


def _registrar(fig, nome, subpasta):
    """Guarda a figura para salvar_figuras() e usa o nome como título da janela do plt.show()."""
    FIGURAS.append((fig, subpasta, nome))
    try:
        fig.canvas.manager.set_window_title(nome)
    except AttributeError:   # backends sem janela (ex.: Agg)
        pass


def _nome_arquivo(nome):
    """Nome de arquivo válido no Windows: troca \\ / : * ? " < > | por hífen."""
    limpo = ''.join('-' if c in '<>:"/\\|?*' else c for c in str(nome)).strip().rstrip('.')
    return limpo or 'figura'


def salvar_figuras(pasta, formato='png'):
    """
    Salva as figuras registradas em pasta/<subpasta>/<nome>.<formato> (300 dpi, do estilo).
    Chamar ANTES do plt.show(). Uma nova execução sobrescreve os arquivos de mesmo nome;
    nomes repetidos na mesma execução ganham ' (2)', ' (3)'...

    Retorna a lista de caminhos gravados.
    """
    contagem, salvos = {}, []
    for fig, subpasta, nome in FIGURAS:
        destino = os.path.join(pasta, subpasta)
        os.makedirs(destino, exist_ok=True)
        base = _nome_arquivo(nome)
        contagem[(subpasta, base)] = contagem.get((subpasta, base), 0) + 1
        if contagem[(subpasta, base)] > 1:
            base = f'{base} ({contagem[(subpasta, base)]})'
        caminho = os.path.join(destino, f'{base}.{formato}')
        fig.savefig(caminho)
        salvos.append(caminho)
    return salvos


# =============================================================================
# Utilitários de formatação
# =============================================================================

def estilo_serie(nome, posicao=0):
    """Cor, traço, espessura e marcador de uma série pelo nome (ex.: 'Trend Following', 'CDI')."""
    for trecho, cor, traco, espessura, marcador in ESTILO_SERIES:
        if trecho.lower() in str(nome).lower():
            estilo = dict(color=cor, linestyle=traco, linewidth=espessura)
            if marcador:
                estilo.update(marker=marcador, markersize=TAMANHO_MARCADOR,
                              markevery=ESPACAMENTO_MARCADORES, markeredgecolor='white',
                              markeredgewidth=0.8)
            return estilo
    # Séries sem estilo definido: cor de reserva e um marcador por posição
    marcadores = ['o', 's', '^', 'D', 'v', 'P']
    return dict(color=CORES_RESERVA[posicao % len(CORES_RESERVA)], linestyle='-', linewidth=1.8,
                marker=marcadores[posicao % len(marcadores)], markersize=TAMANHO_MARCADOR,
                markevery=ESPACAMENTO_MARCADORES)


def rotulo_ativo(ticker):
    """'PETR4.SA' -> 'PETR4'."""
    return str(ticker).replace('.SA', '')


def formatar_eixo_datas(ax, indice):
    """
    Marcas do eixo de datas conforme a extensão do período, sem depender do
    idioma do sistema: anos (aaaa) acima de 3 anos; senão, meses (mm/aa);
    abaixo de 2 meses, dias (dd/mm).
    """
    indice = pd.DatetimeIndex(indice)
    dias = (indice.max() - indice.min()).days if len(indice) else 0
    if dias > 3 * 365:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    elif dias > 60:
        passo = 1 if dias <= 200 else 2 if dias <= 400 else 3 if dias <= 800 else 6
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=passo))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%y'))
    else:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d/%m'))
    ax.set_xlim(indice.min(), indice.max())
    ax.set_xlabel('')


def numero_br(valor, casas=None):
    """Número com vírgula decimal (padrão brasileiro); casas=None tira zeros à direita."""
    texto = f'{valor:.{casas}f}' if casas is not None else f'{valor:.4f}'.rstrip('0').rstrip('.')
    texto = '0' if texto in ('-0', '') else texto
    return texto.replace('-', '\u2212').replace('.', ',')


FORMATO_BR = FuncFormatter(lambda v, _: numero_br(v))


def formatar_eixo_percentual(ax, eixo='y'):
    """
    Eixo em % com vírgula decimal (os dados estão em fração: 0,15 -> 15%).
    As marcas caem em passos de 1, 2 ou 5 (em %), para não haver rótulos arredondados.
    """
    alvo = ax.yaxis if eixo == 'y' else ax.xaxis
    alvo.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
    alvo.set_major_formatter(FuncFormatter(lambda v, _: numero_br(100 * v) + '%'))


def linha_zero(ax):
    """Linha de referência em zero, mais marcada que a grade."""
    ax.axhline(0, color='black', linewidth=0.8, zorder=1)


def legenda_abaixo(fig, ax=None, ncol=3, **kwargs):
    """Legenda única, sem moldura, abaixo da(s) área(s) do gráfico."""
    origem = ax if ax is not None else fig.axes[0]
    handles, labels = origem.get_legend_handles_labels()
    return fig.legend(handles, labels, loc='outside lower center', ncol=ncol,
                      handlelength=2.6, columnspacing=1.6, **kwargs)


# =============================================================================
# Trend Following (análise exploratória por ativo)
# =============================================================================
# Um gráfico por ativo da carteira. Ficam DORMENTES por padrão: só rodam com
# PLOTAR_TF_POR_ATIVO = True no main.py.

def _plotar_medias_um_ativo(precos, curta, longa, ticker, titulo):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(precos.index, precos, color=MARINHO, linewidth=1.8, label='Preço')
    ax.plot(curta.index, curta, color=AMBAR, linewidth=1.6, linestyle=(0, (5, 2)), label='Média móvel curta')
    ax.plot(longa.index, longa, color=VERDE, linewidth=1.6, linestyle=(0, (6, 2, 1, 2)),
            label='Média móvel longa')
    _registrar(fig, titulo, 'Trend Following')
    ax.set_ylabel('Preço (R$)')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: numero_br(v, 2)))
    formatar_eixo_datas(ax, precos.index)
    legenda_abaixo(fig, ax)
    return fig, ax


def plotar_medias_moveis(cotaçao, short_rol, long_rol, tickers):
    """Um gráfico por ativo: preço e médias móveis curta e longa no período inteiro."""
    for etf in tickers:
        _plotar_medias_um_ativo(cotaçao[etf], short_rol[etf], long_rol[etf], etf,
                                f'{rotulo_ativo(etf)} — preço e médias móveis')


def plotar_medias_moveis_recentes(cotaçao, short_rol, long_rol, tickers, dias=22):
    """Análise gráfica de um mês: preço e médias móveis nos últimos `dias` pregões."""
    for etf in tickers:
        _plotar_medias_um_ativo(cotaçao[etf].tail(dias), short_rol[etf].tail(dias),
                                long_rol[etf].tail(dias), etf,
                                f'{rotulo_ativo(etf)} — últimos {dias} pregões')


# =============================================================================
# Backtest (uma figura por janela de avaliação)
# =============================================================================

def _marcar_datas(ax, marcos, embaixo=False):
    """
    Linhas verticais tracejadas em datas de referência, com o rótulo no alto do gráfico.
    Uso: no horizonte de 5 anos, marca o fim dos horizontes de 1 e 3 anos, que são o
    começo da mesma trajetória (mesmo universo, semente e carteira inicial).
    marcos : dict {rótulo: data}.
    embaixo : rótulo no pé do gráfico (no drawdown, as séries se concentram perto de 0%, no alto).
    """
    y, va = (0.02, 'bottom') if embaixo else (0.98, 'top')
    for rotulo, data in marcos.items():
        ax.axvline(data, color=COR_TEXTO_SECUNDARIO, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        ax.text(data, y, f' {rotulo} ', transform=ax.get_xaxis_transform(), ha='left', va=va,
                fontsize=11, color='black', zorder=5,
                bbox=dict(facecolor='white', edgecolor='none', pad=1.5, alpha=0.9))


def _plotar_series(dados, titulo, ylabel, figsize, marcos=None, marcos_embaixo=False):
    fig, ax = plt.subplots(figsize=figsize)
    for i, coluna in enumerate(dados.columns):
        estilo = estilo_serie(coluna, i)
        if 'markevery' in estilo:
            # Séries diárias: ~12 marcadores por linha, em datas igualmente espaçadas e
            # defasadas entre as séries, para os marcadores não se sobreporem
            passo = max(1, len(dados) // 12)
            estilo['markevery'] = (int(passo * (i % 4) / 4), passo)
        ax.plot(dados.index, dados[coluna], label=coluna, **estilo)
    linha_zero(ax)
    if marcos:
        _marcar_datas(ax, marcos, marcos_embaixo)
    formatar_eixo_percentual(ax)
    formatar_eixo_datas(ax, dados.index)
    ax.set_ylabel(ylabel)
    _registrar(fig, titulo or ylabel, 'Backtest')
    legenda_abaixo(fig, ax, ncol=min(3, len(dados.columns)))
    return fig, ax


def plotar_retornos_acumulados(comparativo, titulo=None, marcos=None):
    """
    Retorno acumulado das estratégias e referências em uma janela de avaliação.
    marcos : dict {rótulo: data} opcional, desenhado como linhas verticais tracejadas.
    """
    return _plotar_series(comparativo, titulo, 'Retorno acumulado', (10, 5.6), marcos)


def plotar_drawdown(drawdowns, titulo=None, marcos=None):
    """
    Drawdown (queda em relação ao pico anterior) de cada estratégia ao longo da janela.
    marcos : dict {rótulo: data} opcional, desenhado como linhas verticais tracejadas.
    """
    return _plotar_series(drawdowns, titulo, 'Drawdown', (10, 4.6), marcos, marcos_embaixo=True)


# =============================================================================
# Markowitz
# =============================================================================

def plotar_fronteira_eficiente(resultado, rotular_ativos=False, max_pontos=150_000, semente=0,
                               titulo='Fronteira eficiente — carteiras simuladas'):
    """
    Gráfico risco x retorno das carteiras simuladas, coloridas pelo Sharpe
    (gradiente azul), com a carteira ótima em destaque (âmbar).

    Parâmetros
    ----------
    resultado : dict retornado por markowitz.markowitz().
    rotular_ativos : se True, plota e rotula cada ativo individual.
    max_pontos : nº máximo de carteiras desenhadas. Com n = 1.000.000, desenhar
        todas só deixa o gráfico lento, sem mudar a forma da nuvem; por isso é
        desenhada uma amostra aleatória (semente fixa) mais as carteiras do topo,
        para a borda da fronteira continuar visível. Só afeta o desenho: a
        carteira ótima é sempre a calculada em markowitz.py. None = todas.
    """
    df_std = np.asarray(resultado['df_std'])
    df_rets = np.asarray(resultado['df_rets'])
    df_sharpe = np.asarray(resultado['df_sharpe'])

    idx = np.arange(len(df_sharpe))
    if max_pontos is not None and len(idx) > max_pontos:
        amostra = np.random.default_rng(semente).choice(idx, max_pontos, replace=False)
        melhores = np.argpartition(-df_sharpe, 2000)[:2000]
        idx = np.union1d(amostra, melhores)
    idx = idx[np.argsort(df_sharpe[idx])]   # maiores Sharpes desenhados por cima

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.grid(axis='both')
    sc = ax.scatter(df_std[idx], df_rets[idx], c=df_sharpe[idx], cmap=GRADIENTE_AZUL,
                    s=3, linewidths=0, rasterized=True)
    # Marcador de legenda legível (o ponto real, de 3 px, sumiria na legenda)
    ax.plot([], [], linestyle='none', marker='o', markersize=6, color=AZUL,
            label='Carteiras simuladas (cor = Sharpe)')
    barra = fig.colorbar(sc, ax=ax, pad=0.02, aspect=30)
    barra.set_label('Índice de Sharpe')
    barra.ax.yaxis.set_major_formatter(FORMATO_BR)
    barra.outline.set_visible(False)

    # Carteira ótima (média do topo, se disponível; senão, a de maior Sharpe)
    if 'vol_otima' in resultado:
        x_ot, y_ot = resultado['vol_otima'], resultado['ret_otima']
    else:
        x_ot, y_ot = df_std[resultado['sharpe_max']], df_rets[resultado['sharpe_max']]
    ax.scatter(x_ot, y_ot, marker='*', s=260, color=AMBAR, edgecolors='white',
               linewidths=1.2, zorder=4, label='Carteira ótima')

    if rotular_ativos:
        cov, cum_ret = resultado['cov'], resultado['cum_ret']
        for i, ticker in enumerate(resultado['assets']):
            x, y = volatilidade_ativo(cov, ticker), cum_ret[ticker]
            ax.scatter(x, y, s=28, color=GRAFITE, edgecolors='white', linewidths=0.8,
                       zorder=3, label='Ativos individuais' if i == 0 else None)
            ax.annotate(rotulo_ativo(ticker), (x, y), xytext=(5, 4), textcoords='offset points',
                        fontsize=11, color='black')

    formatar_eixo_percentual(ax, 'x')
    formatar_eixo_percentual(ax, 'y')
    ax.set_xlabel('Volatilidade anualizada')
    ax.set_ylabel('Retorno esperado (média diária × 252)')
    _registrar(fig, titulo, 'Markowitz')
    legenda_abaixo(fig, ax, ncol=3, markerscale=1.0)
    return fig, ax


# =============================================================================
# Convergência (número de simulações)
# =============================================================================

def plotar_convergencia(tabela, tolerancia=None, titulo='Convergência do número de carteiras simuladas'):
    """
    Dois painéis em função de n (escala log), uma linha por janela de avaliação
    (na primeira data de decisão da janela):
    (1) Sharpe da carteira escolhida (média ± desvio padrão entre sementes),
        com o ótimo exato pontilhado na mesma cor;
    (2) desvio padrão entre sementes dos pesos escolhidos (média entre ativos, p.p.),
        com a tolerância adotada.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    chave = 'Janela' if 'Janela' in tabela else 'Data'
    for i, grupo in enumerate(pd.unique(tabela[chave])):
        t = tabela[tabela[chave] == grupo]
        cor = CORES_JANELA.get(grupo, CORES_RESERVA[i % len(CORES_RESERVA)])
        # Marcador e traço próprios por janela (legível sem cor); horizontes que dividem a
        # mesma decisão inicial aparecem com o rótulo combinado (ex.: '1 ano / 3 anos / 5 anos')
        marcador, traco = ESTILO_JANELA.get(str(grupo).split(' / ')[0], ('o', '-'))
        if chave == 'Janela' and 'Data' in t:
            rotulo = f"{grupo} ({pd.Timestamp(t['Data'].iloc[0]):%d/%m/%y})"
        else:
            rotulo = str(pd.Timestamp(grupo).date())
        ax1.errorbar(t['n'], t['Sharpe médio'], yerr=t['Sharpe dp'], color=cor, marker=marcador,
                     markersize=5, capsize=3, elinewidth=1, linewidth=1.6, linestyle=traco, label=rotulo)
        ax2.plot(t['n'], 100 * t['dp pesos (média)'], color=cor, marker=marcador,
                 markersize=5, linewidth=1.6, linestyle=traco, label=rotulo)
        if 'Sharpe ótimo exato' in t:
            ax1.axhline(t['Sharpe ótimo exato'].iloc[0], color=cor, linestyle=(0, (1, 2)),
                        linewidth=1)
    if tolerancia is not None:
        ax2.axhline(100 * tolerancia, color=COR_TEXTO_SECUNDARIO, linestyle=(0, (5, 2)),
                    linewidth=1)
        ax2.annotate(f'tolerância ({100 * tolerancia:g} p.p.)', xy=(1, 100 * tolerancia),
                     xycoords=('axes fraction', 'data'), xytext=(0, 4),
                     textcoords='offset points', ha='right', va='bottom',
                     fontsize=11, color='black')
    for ax in (ax1, ax2):
        ax.set_xscale('log')
        ax.set_xlabel('n (carteiras simuladas)')
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'.replace(',', '.')))
    ax2.set_yscale('log')
    ax2.yaxis.set_major_formatter(FORMATO_BR)
    ax2.yaxis.set_minor_formatter(FORMATO_BR)   # marcas secundárias do eixo log sem notação 4×10⁰
    ax1.yaxis.set_major_formatter(FORMATO_BR)
    ax1.set_ylabel('Índice de Sharpe (média ± 1 desvio padrão)')
    ax2.set_ylabel('Desvio padrão dos pesos (p.p.)')
    _registrar(fig, titulo, 'Convergência')
    handles, labels = ax1.get_legend_handles_labels()
    if 'Sharpe ótimo exato' in tabela:
        handles.append(Line2D([], [], color=COR_TEXTO_SECUNDARIO, linestyle=(0, (1, 2)), linewidth=1))
        labels.append('Sharpe ótimo exato')
    fig.legend(handles, labels, loc='outside lower center', ncol=3, handlelength=2.6,
               columnspacing=1.6)
    return fig
