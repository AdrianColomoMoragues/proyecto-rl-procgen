"""
    Figuras y tabla para la memoria (PDF para LaTeX y PNG para verlas).
    Lee los CSV de results/ y escribe en docs/figuras/:

        fig1_dqn_vs_ppo.pdf       DQN frente a PPO en 10 niveles (éxito en entrenamiento)
        fig2_colapso.pdf          PPO en el nivel 5 con y sin normalizar ventajas (éxito y entropía)
        fig3_barrido.pdf          barrido lr × entropía (dos mapas de calor)
        fig4_brecha.pdf           niveles de entrenamiento frente a laberintos nuevos (1/10/200/ilimitados)
        fig5_penalizacion.pdf     PPO con y sin penalización por paso
        tabla_resumen.tex         tabla de resultados para \\input{} en LaTeX

    Uso:  python plot_memoria.py
"""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

R = Path('results')
OUT = Path('docs/figuras')

# Ejecuciones que entran en la memoria
RUNS = {
    'dqn_10': R / 'dqn_impala_10niveles/20261128-131053',
    'ddqn3_10': R / 'ddqn3_impala_10niveles_1200k/20261128-171919',
    'ddqn5_10': R / 'ddqn5_impala_10niveles_explora/20261130-190320',
    'ppo_10': R / 'ppo_10niveles/20261208-211922',
    'ppo_10_mejor': R / 'ppo_10niveles_mejor/20261210-181947',
    'ppo_10_pen': R / 'ppo_10niveles_penalizacion/20261210-211922',
    'ppo_n5_norm': R / 'ppo_nivel5/20261208-191144',
    'ppo_n5': R / 'ppo_nivel5_sin_norm/20261208-210017',
    'ppo_200': R / 'ppo_200niveles/20261209-052440',
    'ppo_inf': R / 'ppo_ilimitados/20261211-063704',
    'ppo_inf_ajuste': R / 'ppo_ilimitados_ajuste/20261213-131303',
    'barrido': R / 'ppo_barrido/20261209-185644',
}
AZAR_NUEVOS = 0.574     # agente aleatorio en laberintos nuevos (results/random_maze, 5 semillas)

# Colores (paleta categórica de referencia, en orden fijo) y tintas de texto
C1, C2, C3, C4 = '#257de0', '#f47230', '#00b894', '#6a4ce2'
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
SEQ = LinearSegmentedColormap.from_list('azul', ['#f2f7fd', '#a9cbf2', '#257de0', '#0b3a73'])

plt.rcParams.update({
    'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5, 'legend.fontsize': 7.5,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.edgecolor': '#bbbbbb',
    'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2, 'text.color': TEXT,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'lines.linewidth': 1.6, 'legend.frameon': False,
    'figure.dpi': 150, 'savefig.bbox': 'tight', 'pdf.fonttype': 42,
})
PCT = matplotlib.ticker.PercentFormatter(1.0, decimals=0)


def read(run, name):
    return pd.read_csv(RUNS[run] / name)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=200)
    plt.close(fig)
    print('  ', OUT / f'{name}.pdf')


def binned(train, edges, col='success'):
    """Media de una columna de train.csv por tramos de pasos (centro del tramo, media)."""
    idx = np.digitize(train['step'], edges)
    g = train.groupby(idx)[col].mean()
    keep = [i for i in g.index if 1 <= i < len(edges)]
    centers = np.sqrt(edges[:-1] * edges[1:])           # centro geométrico (eje logarítmico)
    return centers[np.array(keep) - 1], g.loc[keep].values


def eval_rate(run, split, policy, seeds=None):
    """Éxito en la evaluación por semilla (array)."""
    e = read(run, 'eval.csv')
    if 'policy' in e.columns:
        e = e[e['policy'] == policy]
    e = e[e['split'] == split]
    if seeds is not None:
        e = e[e['seed'].isin(seeds)]
    return e.groupby('seed')['success'].mean().values


def eval_steps_success(run, split, policy, seeds=None):
    e = read(run, 'eval.csv')
    e = e[(e['split'] == split) & (e['policy'] == policy) & (e['success'] == 1)]
    if seeds is not None:
        e = e[e['seed'].isin(seeds)]
    return e.groupby('seed')['steps'].mean().values


# ----------------------------------------------------------------------------- figura 1
def fig_dqn_vs_ppo():
    # desde 1e5 pasos: al principio PPO solo registra los episodios cortos (con queso) de su primer rollout
    edges = np.logspace(np.log10(1e5), np.log10(5.0e6), 22)
    fig, ax = plt.subplots(figsize=(6.3, 3.1))
    series = [
        ('ddqn3_10', 'Double DQN + multi-step (n = 3) · 3,5 h', C2, '--'),
        ('ddqn5_10', 'Double DQN + multi-step (n = 5), más exploración · 11,4 h', C2, '-'),
        ('ppo_10', 'PPO, lr 5e-4 (paper) · 54 min', C1, '--'),
    ]
    for run, label, color, ls in series:
        x, y = binned(read(run, 'train.csv'), edges)
        ax.plot(x, y, color=color, ls=ls, label=label)
    # PPO mejor: media de 3 semillas con banda mín–máx
    t = read('ppo_10_mejor', 'train.csv')
    curves = [binned(t[t['seed'] == s], edges) for s in sorted(t['seed'].unique())]
    x = curves[0][0]
    ys = np.vstack([c[1] for c in curves])
    ax.fill_between(x, ys.min(0), ys.max(0), color=C1, alpha=0.15, lw=0)
    ax.plot(x, ys.mean(0), color=C1, label='PPO, lr 1e-3 (mejor del barrido) · 3 semillas · ~55 min cada una')
    ax.set_xscale('log')
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel('Pasos de entorno (escala logarítmica)')
    ax.set_ylabel('Éxito en entrenamiento')
    ax.set_title('DQN frente a PPO · 10 niveles (0–9)', loc='left')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2)
    save(fig, 'fig1_dqn_vs_ppo')


# ----------------------------------------------------------------------------- figura 2
def fig_colapso():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.4), sharex=True)
    for run, label, color in [('ppo_n5_norm', 'Normalizando ventajas', C2),
                              ('ppo_n5', 'Sin normalizar', C1)]:
        t = read(run, 'train.csv')
        u = read(run, 'updates.csv')
        t['update'] = (t['step'] - 1) // 16384 + 1
        u = u[u['update'] > 1]      # en la 1.ª solo terminan los episodios cortos (con queso)
        succ = t.groupby('update')['success'].mean().reindex(u['update'])
        a1.plot(u['step'] / 1e3, succ.values, color=color, label=label)
        a2.plot(u['step'] / 1e3, u['entropy'], color=color, label=label)
    a1.set_ylim(-0.02, 1.05)
    a1.yaxis.set_major_formatter(PCT)
    a1.set_ylabel('Éxito en entrenamiento')
    a1.set_title('a) Éxito por actualización', loc='left')
    a2.axhline(np.log(4), color=TEXT2, lw=0.8, ls=':')
    a2.text(1000, np.log(4) + 0.04, 'máximo (política uniforme) = ln 4', color=TEXT2, fontsize=7, ha='right')
    a2.set_ylim(-0.05, 1.62)
    a2.set_ylabel('Entropía de la política')
    a2.set_title('b) Entropía', loc='left')
    for a in (a1, a2):
        a.set_xlabel('Pasos de entorno (miles)')
    a1.legend(loc='center left')
    fig.suptitle('PPO en el nivel 5: el colapso al normalizar ventajas casi constantes',
                 x=0.01, ha='left', fontsize=9.5)
    fig.tight_layout()
    save(fig, 'fig2_colapso')


# ----------------------------------------------------------------------------- figura 3
def fig_barrido():
    s = read('barrido', 'sweep.csv')
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9))
    titles = ['a) Éxito en la evaluación', 'b) Éxito medio durante el entrenamiento']
    for ax, metric, title in zip(axes, ['success_eval', 'success_mean_train'], titles):
        tab = s.pivot_table(index='learning_rate', columns='entropy_coef', values=metric)
        tab = tab.sort_index(ascending=False)
        im = ax.imshow(tab.values, cmap=SEQ, vmin=0, vmax=1, aspect='auto')
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                v = tab.values[i, j]
                ax.text(j, i, f'{v:.0%}', ha='center', va='center', fontsize=7.5,
                        color='white' if v > 0.62 else TEXT)
        ax.set_xticks(range(tab.shape[1]), [f'{c:g}' for c in tab.columns])
        ax.set_yticks(range(tab.shape[0]),
                      [f'{r:g}' for r in tab.index] if metric == 'success_eval' else [])
        ax.set_xlabel('entropy_coef')
        if metric == 'success_eval':
            ax.set_ylabel('learning_rate')
        ax.set_title(title, loc='left')
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(top=0.80, wspace=0.12)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, format=PCT)
    fig.suptitle('Barrido de PPO · 10 niveles · 1,5 M pasos por combinación · semilla 0',
                 x=0.01, y=0.98, ha='left', fontsize=9.5)
    save(fig, 'fig3_barrido')


# ----------------------------------------------------------------------------- figura 4
def gap_data():
    rows = [
        ('1', eval_rate('ppo_n5', 'train', 'sample'), eval_rate('ppo_n5', 'test', 'sample')),
        ('10', eval_rate('ppo_10_mejor', 'train', 'sample'), eval_rate('ppo_10_mejor', 'test', 'sample')),
        ('200', eval_rate('ppo_200', 'train', 'sample'), eval_rate('ppo_200', 'test', 'sample')),
        ('Ilimitados', eval_rate('ppo_inf', 'train', 'sample'), eval_rate('ppo_inf', 'test', 'sample')),
    ]
    return rows


def fig_brecha():
    rows = gap_data()
    x = np.arange(len(rows))
    w = 0.36
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for k, (label, color, off) in enumerate([('Niveles de entrenamiento', C1, -w / 2 - 0.01),
                                             ('Laberintos nuevos', C2, w / 2 + 0.01)]):
        means = [r[1 + k].mean() for r in rows]
        stds = [r[1 + k].std() if len(r[1 + k]) > 1 else 0 for r in rows]
        bars = ax.bar(x + off, means, w, color=color, label=label,
                      yerr=[s if s > 0 else np.nan for s in stds], capsize=2,
                      error_kw={'elinewidth': 0.8, 'ecolor': TEXT2})
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.065, f'{m:.0%}', ha='center',
                    va='bottom', fontsize=7, color=TEXT)
    ax.axhline(AZAR_NUEVOS, color=TEXT2, lw=0.8, ls=':', label=f'Aleatorio en laberintos nuevos ({AZAR_NUEVOS:.0%})')
    ax.set_xticks(x, [r[0] for r in rows])
    ax.set_xlabel('Niveles distintos en el entrenamiento')
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel('Éxito (sorteando con π)')
    ax.set_title('Brecha de generalización de PPO', loc='left')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.grid(axis='x', visible=False)
    save(fig, 'fig4_brecha')


# ----------------------------------------------------------------------------- figura 5
def fig_penalizacion():
    seeds = [0, 1]       # las dos semillas con penalización que terminaron
    runs = [('ppo_10_mejor', 'Sin penalización', C1), ('ppo_10_pen', 'Penalización 0,01 por paso', C2)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.4), gridspec_kw={'width_ratios': [1.4, 1]})
    groups = ['Niveles de\nentrenamiento', 'Laberintos\nnuevos']
    x = np.arange(len(groups))
    w = 0.36
    for k, (run, label, color) in enumerate(runs):
        vals = [eval_rate(run, 'train', 'sample', seeds), eval_rate(run, 'test', 'sample', seeds)]
        off = (k - 0.5) * (w + 0.02)
        a1.bar(x + off, [v.mean() for v in vals], w, color=color, label=label)
        for i, v in enumerate(vals):
            a1.scatter([x[i] + off] * len(v), v, s=10, color=TEXT, zorder=3)
            a1.text(x[i] + off, v.max() + 0.04, f'{v.mean():.0%}', ha='center', fontsize=7)
        st = eval_steps_success(run, 'train', 'sample', seeds)
        a2.bar(k, st.mean(), 0.6, color=color)
        a2.scatter([k] * len(st), st, s=10, color=TEXT, zorder=3)
        a2.text(k, st.max() + 1.5, f'{st.mean():.0f}', ha='center', fontsize=7)
    a1.set_xticks(x, groups)
    a1.set_ylim(0, 1.12)
    a1.yaxis.set_major_formatter(PCT)
    a1.set_ylabel('Éxito (sorteando con π)')
    a1.set_title('a) Éxito', loc='left')
    fig.legend(*a1.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=2)
    a2.set_xticks([0, 1], ['Sin\npenalización', 'Con\npenalización'])
    a2.set_ylabel('Pasos hasta el queso')
    a2.set_ylim(0, 45)
    a2.set_title('b) Pasos en los éxitos (entrenamiento)', loc='left')
    for a in (a1, a2):
        a.grid(axis='x', visible=False)
    fig.suptitle('Penalización por paso · 10 niveles · semillas 0 y 1 (puntos: cada semilla)',
                 x=0.01, ha='left', fontsize=9.5)
    fig.tight_layout()
    save(fig, 'fig5_penalizacion')


# ----------------------------------------------------------------------------- tabla
def summary_row(run, seeds=None, train_policy=('sample', 'greedy')):
    out = {}
    for split in ('train', 'test'):
        for pol in train_policy:
            v = eval_rate(run, split, pol, seeds)
            out[(split, pol)] = (v.mean(), v.std() if len(v) > 1 else None)
    return out


def fmt(cell):
    m, s = cell
    return f'{100 * m:.0f}' if s is None else f'{100 * m:.0f} $\\pm$ {100 * s:.0f}'


def tabla_resumen():
    def dqn_row(run):
        e = read(run, 'eval.csv')
        out = {}
        for split in ('train', 'test'):
            for eps, pol in ((0.0, 'greedy'), (0.05, 'sample')):
                v = e[(e['split'] == split) & (np.isclose(e['epsilon'], eps))]['success'].mean()
                out[(split, pol)] = (v, None)
        return out

    lines = [
        ('DQN · IMPALA', '10', dqn_row('dqn_10')),
        ('Double DQN + multi-step ($n=3$), 1,2 M', '10', dqn_row('ddqn3_10')),
        ('Double DQN + multi-step ($n=5$), más exploración', '10', dqn_row('ddqn5_10')),
        ('PPO, lr $5\\cdot10^{-4}$', '10', summary_row('ppo_10')),
        ('PPO, lr $10^{-3}$ (3 semillas)', '10', summary_row('ppo_10_mejor')),
        ('PPO, lr $10^{-3}$ + penalización (2 semillas)', '10', summary_row('ppo_10_pen', [0, 1])),
        ('PPO, 25 M', '200', summary_row('ppo_200')),
        ('PPO, 25 M', '$\\infty^{*}$', summary_row('ppo_inf')),
        ('PPO, 25 M + 10 M con $\\gamma=0{,}99$, $c_H=0{,}001$', '$\\infty^{*}$', summary_row('ppo_inf_ajuste')),
    ]
    tex = ['% Generado por plot_memoria.py',
           '\\begin{tabular}{llcccc}',
           '\\hline',
           ' & & \\multicolumn{2}{c}{Niveles de entrenamiento} & \\multicolumn{2}{c}{Laberintos nuevos} \\\\',
           'Agente & Niveles & voraz & con azar & voraz & con azar \\\\',
           '\\hline']
    for name, lv, r in lines:
        tex.append(f"{name} & {lv} & {fmt(r[('train', 'greedy')])} & {fmt(r[('train', 'sample')])} & "
                   f"{fmt(r[('test', 'greedy')])} & {fmt(r[('test', 'sample')])} \\\\")
    tex += ['\\hline', '\\end{tabular}', '',
            '% Éxito en la evaluación (%, 100 episodios). Voraz: DQN con ε = 0 y PPO con la acción más probable;',
            '% con azar: DQN con ε = 0,05 y PPO sorteando con π. *Con niveles ilimitados, la columna',
            '% "niveles de entrenamiento" es la evaluación en los niveles 0-199, que este agente no ha visto.', '']
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'tabla_resumen.tex').write_text('\n'.join(tex), encoding='utf-8')
    print('  ', OUT / 'tabla_resumen.tex')
    print('\n'.join(tex))


if __name__ == '__main__':
    print('Figuras en', OUT)
    fig_dqn_vs_ppo()
    fig_colapso()
    fig_barrido()
    fig_brecha()
    fig_penalizacion()
    tabla_resumen()
