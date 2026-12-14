# Otros juegos de Procgen (fuera del proyecto principal)

Ampliación **fuera del código principal** y de la memoria: el mismo PPO del laberinto
entrenado en otros juegos de Procgen, un modelo por juego. No modifica ningún archivo
del proyecto: importa `agents/ppo_agent.py`, `envs/procgen_vec_env.py`,
`envs/procgen_wrapper.py` y `train_ppo()` de `maze_ppo_train.py`.

| Archivo | Qué hace |
|---|---|
| `configs/<juego>.yaml` | Configuración por juego: la de PPO del laberinto (P7) con `env_name` del juego y `action_set: full` (15 acciones) |
| `train.py` | Entrena con `train_ppo()` y añade la recompensa media al resumen |
| `test.py` | Ver jugar al modelo entrenado (como `maze_ppo_test.py`) |
| `tests/test_otros_juegos.py` | YAML válidos, los 16 juegos funcionan con el wrapper y PPO entrena en CoinRun |

Los resultados van a `results/otros_juegos/<juego>/<fecha-hora>/`, con los mismos
archivos que el laberinto (`config.json`, `train.csv`, `updates.csv`, `eval.csv`,
`summary.json`, `models/`).

## Uso (desde la carpeta del proyecto)

```powershell
pytest otros_juegos -v
python -m otros_juegos.train --juego coinrun --steps 50000      # prueba corta
python -m otros_juegos.train --juego coinrun                    # 25 M pasos (~4,5 h)
python -m otros_juegos.test --juego coinrun
```

Para otro juego, copia un YAML de `configs/` y cambia el nombre del archivo,
`experiment` y `env_name`. Juegos: bigfish, bossfight, caveflyer, chaser, climber,
coinrun, dodgeball, fruitbot, heist, jumper, leaper, maze, miner, ninja, plunder, starpilot.

## Qué cambia respecto al laberinto

- **Acciones:** `action_set: full` (saltar, disparar, combinaciones), no los 4 movimientos.
- **Fin del episodio:** el wrapper marca `terminated` solo si el juego da el nivel por
  completado y `truncated` en cualquier otro final (morir o agotar el tiempo). PPO trata
  los dos finales igual, así que no afecta al entrenamiento.
- **Métrica:** "éxito" = nivel completado. En juegos de puntuación (StarPilot, FruitBot,
  BigFish, BossFight, Plunder...) la métrica que importa es la **recompensa media**.
- **Escala de recompensas:** distinta en cada juego; el paper normaliza las recompensas
  y aquí no. Si un juego no aprende, es lo primero que habría que probar.
