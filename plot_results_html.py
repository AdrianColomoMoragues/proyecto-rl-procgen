"""
    Tabla y gráficas de los entrenamientos de DQN (como plot_results_html.py de la práctica 2).
    Lee todas las ejecuciones de results/*/<fecha-hora>/ que tengan train.csv y genera
    results/dqn_experiments.html con:
        1) una tabla con los hiperparámetros y el resultado de la evaluación voraz,
        2) el éxito en el entrenamiento (media móvil) frente a los pasos,
        3) los pasos por episodio (media móvil) frente a los pasos.

    Uso:  python plot_results_html.py
          python plot_results_html.py --min-steps 100000     (solo entrenamientos largos)
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

RESULTS = Path('results')
AVG_WINDOW = 50   # episodios de la media móvil (avg_window en la práctica)


def load_runs(min_steps=0):
    """Una entrada por ejecución de DQN: nombre, configuración, resumen y train.csv."""
    runs = []
    for train_file in sorted(RESULTS.glob('*/*/train.csv')):
        run_dir = train_file.parent
        train = pd.read_csv(train_file)
        if train.empty or train['step'].max() < min_steps:
            continue                     # pruebas cortas (--steps 3000)
        config = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))['config']
        summary_file = run_dir / 'summary.json'
        summary = json.loads(summary_file.read_text(encoding='utf-8')) if summary_file.exists() else {}
        runs.append({'name': f'{run_dir.parent.name}/{run_dir.name}', 'config': config,
                     'summary': summary, 'train': train})
    return runs


def random_baseline():
    """Éxito del agente aleatorio (última ejecución de maze_random_test.py), o None."""
    files = sorted(RESULTS.glob('random_maze/*/summary.json'))
    if not files:
        return None
    s = json.loads(files[-1].read_text(encoding='utf-8'))
    return {'train': s['train']['success_rate']['mean'], 'test': s['test']['success_rate']['mean']}


def metric(summary, split, name):
    """Media de una métrica del summary.json, o '-' si no existe."""
    try:
        value = summary[split][name]['mean']
        return '-' if value is None else round(value, 3)
    except KeyError:
        return '-'


def build_results_table(fig, runs):
    rows = {'Ejecución': [], 'Red': [], 'Double': [], 'Niveles': [], 'Pasos': [],
            'Batch / freq': [], 'ε decay': [], 'Episodios': [],
            'Éxito voraz train': [], 'Pasos voraz train': [], 'Éxito voraz test': [], 'Tiempo (min)': []}
    for run in runs:
        p, c, s = run['config']['agent']['params'], run['config'], run['summary']
        levels = c['train']['levels']
        rows['Ejecución'].append(run['name'])
        rows['Red'].append(p.get('network', 'nature'))
        rows['Double'].append(p.get('double_dqn', False))
        rows['Niveles'].append(f"{levels['num_levels']} (desde {levels['start_level']})")
        rows['Pasos'].append(f"{run['train']['step'].max():,}")
        rows['Batch / freq'].append(f"{p.get('batch_size')} / {p.get('train_freq')}")
        rows['ε decay'].append(p.get('epsilon_decay_steps'))
        rows['Episodios'].append(len(run['train']))
        rows['Éxito voraz train'].append(metric(s, 'train', 'success_rate'))
        rows['Pasos voraz train'].append(metric(s, 'train', 'mean_steps'))
        rows['Éxito voraz test'].append(metric(s, 'test', 'success_rate'))
        rows['Tiempo (min)'].append(round(s['tiempo_s'] / 60, 1) if 'tiempo_s' in s else '-')

    fig.add_trace(go.Table(
        columnwidth=[3.2, 0.9, 0.8, 1.2, 1, 1, 0.9, 1, 1, 1, 1, 0.9],   # nombre de la ejecución más ancho
        header=dict(values=[f'<b>{k}</b>' for k in rows], fill_color='paleturquoise', align='left'),
        cells=dict(values=list(rows.values()), fill_color='lavender', align='left', height=28)),
        row=1, col=1)


def build_results_graph(fig, runs, baseline):
    for i, run in enumerate(runs):
        train = run['train']
        color = f'hsl({(i * 67) % 360}, 70%, 45%)'
        success = train['success'].rolling(AVG_WINDOW, min_periods=1).mean()
        steps = train['steps'].rolling(AVG_WINDOW, min_periods=1).mean()
        fig.add_trace(go.Scatter(x=train['step'], y=success, mode='lines', name=run['name'],
                                 legendgroup=run['name'], line=dict(color=color),
                                 hovertemplate='Paso %{x}<br>Éxito %{y:.2f}'), row=2, col=1)
        fig.add_trace(go.Scatter(x=train['step'], y=steps, mode='lines', name=run['name'],
                                 legendgroup=run['name'], showlegend=False, line=dict(color=color),
                                 hovertemplate='Paso %{x}<br>Pasos %{y:.0f}'), row=3, col=1)
    if baseline:
        fig.add_hline(y=baseline['train'], line_dash='dash', line_color='gray', row=2, col=1,
                      annotation_text=f"aleatorio, 200 niveles ({baseline['train']:.0%})")

    fig.update_yaxes(title_text=f'Éxito (media de {AVG_WINDOW} episodios)', range=[0, 1.05], row=2, col=1)
    fig.update_yaxes(title_text=f'Pasos por episodio (media de {AVG_WINDOW})', range=[0, 510], row=3, col=1)
    fig.update_xaxes(title_text='Pasos de entorno', row=3, col=1)
    fig.update_layout(title='DQN en Procgen Maze · entrenamiento', width=1600,
                      height=1100 + 45 * len(runs), font=dict(size=14))


def build_results_html(min_steps=0):
    runs = load_runs(min_steps)
    if not runs:
        print('No hay ejecuciones de DQN con train.csv en results/')
        return
    table_share = min(0.45, 0.08 + 0.045 * len(runs))   # la tabla crece con el número de ejecuciones
    fig = make_subplots(rows=3, cols=1, vertical_spacing=0.06,
                        row_heights=[table_share, (1 - table_share) / 2, (1 - table_share) / 2],
                        specs=[[{'type': 'table'}], [{'type': 'scatter'}], [{'type': 'scatter'}]])
    build_results_table(fig, runs)
    build_results_graph(fig, runs, random_baseline())
    out = RESULTS / 'dqn_experiments.html'
    fig.write_html(out, include_plotlyjs='cdn')   # plotly se carga de internet: archivo ligero
    print(f'{len(runs)} ejecuciones -> {out}')
    fig.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--min-steps', type=int, default=10000,
                        help='ignorar ejecuciones más cortas (pruebas con --steps)')
    args = parser.parse_args()
    build_results_html(args.min_steps)
