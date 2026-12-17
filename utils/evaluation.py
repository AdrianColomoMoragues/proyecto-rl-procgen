"""
    Resumen de resultados de evaluación.
    Sirve para cualquier agente cuyo test() devuelva una lista de diccionarios
    con 'reward', 'steps' y 'success' (agente aleatorio, DQN, ...).
"""
import numpy as np

def summarize(results):
    """Métricas de los episodios de UNA semilla."""
    rewards = np.array([r['reward'] for r in results])
    steps = np.array([r['steps'] for r in results])
    success = np.array([r['success'] for r in results])
    return {
        'success_rate': float(success.mean()),
        'mean_reward': float(rewards.mean()),
        'mean_steps': float(steps.mean()),
        # pasos medios solo en los episodios con éxito (NaN si no hay ninguno)
        'mean_steps_success': float(steps[success == 1].mean()) if success.any() else float('nan'),
    }

def mean_std(values):
    """Media y desviación típica ENTRE semillas, ignorando los NaN."""
    values = np.asarray(values, dtype=float)
    if np.all(np.isnan(values)):
        return {'mean': None, 'std': None}
    return {'mean': float(np.nanmean(values)), 'std': float(np.nanstd(values))}

def summarize_seeds(per_seed):
    """Junta los resúmenes de varias semillas: media ± desviación de cada métrica."""
    metrics = per_seed[0].keys()
    return {m: mean_std([s[m] for s in per_seed]) for m in metrics}