# Aprender a salir del laberinto: DQN y PPO en Procgen Maze

Proyecto final de **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, UMH, curso 2026/27).
Autor: Adrián Colomo Moragues.

Implementación propia (PyTorch, sin Stable-Baselines3) de **DQN** (con Double DQN y retorno a *n* pasos) y **PPO** (con GAE) para el juego *Maze* de [Procgen](https://github.com/openai/procgen) (Cobbe et al., 2020): un ratón debe llegar al queso a partir de la imagen de 64 × 64 píxeles. Se estudia si el agente aprende los laberintos y si generaliza a laberintos que no ha visto según el número de niveles de entrenamiento (1, 10, 200 o ilimitados).

- 📄 Memoria: [`memoria/main.pdf`](memoria/main.pdf)
- 🔁 Cómo volver a entrenar cada modelo (comandos, tiempos y carpetas): [`reproducir_modelos.txt`](reproducir_modelos.txt)

## Resultados principales

Éxito en la evaluación (100 episodios, % de laberintos en los que el ratón llega al queso). *Con azar*: DQN con ε = 0,05 y PPO sorteando con su política.

| Agente | Niveles de entrenamiento | Éxito en niveles vistos | Éxito en laberintos nuevos |
|---|---|---|---|
| Aleatorio | — | 54 % (niveles 0–199) | 57 % |
| Double DQN + multi-step (n = 5) | 10 | 74 % | 20 % |
| PPO, lr 1e-3 (3 semillas) | 10 | 97 ± 5 % | 40 ± 6 % |
| PPO, 25 M pasos | 200 | 97 % | 64 % |
| PPO, 25 M pasos | ilimitados | 81 % (niveles 0–199, no vistos) | 86 % |
| **PPO, 25 M + 10 M con γ = 0,99 y menos entropía (modelo final)** | ilimitados | **93 %** (niveles 0–199, no vistos) | **96 %** |

- La red de DQN de Atari no localiza al ratón y no aprende ni un nivel; con la red **IMPALA** aprenden los dos métodos.
- **PPO supera a DQN**: con 10 niveles resuelve 9 o 10 de ellos en menos de 1 h, mientras que DQN resuelve como mucho 8 y tarda varias horas.
- La **brecha de generalización** baja de 70 puntos (1 nivel) a 57 (10), 33 (200) y prácticamente 0 (ilimitados).
- Continuando el agente de niveles ilimitados con **γ = 0,99 y menos entropía**, los recorridos se acortan a un tercio (38 pasos de media frente a 119, contando los fallos como 500, en 300 laberintos nuevos) y la acción más probable pasa de resolver el 45 % de los laberintos al 82 %.

## Instalación

Requisitos: **Python 3.10** (Procgen 0.10.7 no tiene versiones para Python más nuevos) y Windows o Linux.

> ⚠️ La ruta del proyecto **no puede tener tildes ni caracteres especiales**: Procgen no consigue cargar sus imágenes (por ejemplo, `C:\proyectos\proyecto-rl-procgen` funciona).

```powershell
git clone https://github.com/AdrianColomoMoragues/proyecto-rl-procgen.git
cd proyecto-rl-procgen
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# PyTorch con CUDA 12.8 (GPU NVIDIA serie 50); sin GPU basta con: pip install torch==2.11.0
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Comprobar que todo funciona:

```powershell
python -m pytest                              # 89 tests (entorno, agentes y utilidades)
python -m scripts.probar_entorno --ver        # ver 5 episodios aleatorios en una ventana
```

## Estructura del repositorio

```
envs/
  procgen_wrapper.py     ProcgenEnv: Procgen con la API de Gymnasium (registrado como "Procgen-v0"), 4 acciones
  procgen_vec_env.py     ProcgenVecEnv: N laberintos en paralelo, para PPO
agents/
  random_agent.py        agente aleatorio (baseline)
  replay_buffer.py       memoria de repetición de DQN (con retorno a n pasos)
  networks.py            redes convolucionales (Atari "nature" e IMPALA), comunes a DQN y PPO
  dqn_agent.py           DQNAgent (Double DQN, multi-step)
  ppo_agent.py           PPOAgent: actor y crítico, GAE y objetivo recortado
utils/                   lectura de YAML, guardado de resultados (CSV/JSON) y resúmenes
configs/                 un YAML por experimento (hiperparámetros, niveles, semillas y evaluación)
tests/                   pruebas con pytest
scripts/                 probar el entorno, medir la velocidad y la figura de los laberintos (figura_niveles.py)
maze_random_test.py      baseline aleatorio
maze_dqn_train.py        entrenar y evaluar DQN         maze_dqn_test.py   ver jugar a un modelo de DQN
maze_ppo_train.py        entrenar y evaluar PPO         maze_ppo_test.py   ver jugar a un modelo de PPO
maze_ppo_sweep.py        barrido de hiperparámetros de PPO (rejilla 5 × 5)
plot_memoria.py          figuras y tabla de la memoria (docs/figuras/)
plot_results_html.py     curvas interactivas de los entrenamientos (plotly)
results/                 resultados en crudo de cada ejecución
memoria/                 memoria en LaTeX
docs/figuras/            figuras de la memoria
```

## Cómo se ejecuta un experimento

Cada experimento es un YAML de `configs/`:

```powershell
python maze_random_test.py                                          # baseline aleatorio
python maze_dqn_train.py --config configs/ddqn3_impala_10niveles.yaml
python maze_ppo_train.py --config configs/ppo_10niveles_mejor.yaml
python maze_ppo_train.py --config configs/ppo_nivel5.yaml --steps 50000   # prueba corta
python maze_ppo_sweep.py                                            # barrido (~7 h)
python plot_memoria.py                                              # figuras de la memoria
```

Cada ejecución crea `results/<experimento>/<fecha-hora>/` con:

| Archivo | Contenido |
|---|---|
| `config.json` | el YAML usado, la fecha, el commit de git, las versiones, la GPU y el comando |
| `train.csv` | una fila por episodio de entrenamiento |
| `updates.csv` | (PPO) una fila por actualización: pérdidas y entropía |
| `eval.csv` | una fila por episodio de evaluación (niveles vistos y nuevos) |
| `summary.json` | resumen: media ± desviación entre semillas |

Se incluyen tres modelos entrenados para ver jugar a los agentes sin entrenarlos (el resto de `models/*.pt` no se sube por su tamaño):

| Modelo | Comando |
|---|---|
| DQN (IMPALA), nivel 5 | `python maze_dqn_test.py --experimento dqn_impala_nivel5` |
| PPO, 10 niveles (P4, semilla 0) | `python maze_ppo_test.py --experimento ppo_10niveles_mejor --episodios 10` |
| PPO, niveles ilimitados (P9, **modelo final**) | `python maze_ppo_test.py --experimento ppo_ilimitados_ajuste --niveles test --episodios 10` |

Para entrenar los demás, ver [`reproducir_modelos.txt`](reproducir_modelos.txt).

## Experimentos de la memoria

Identificadores como en la memoria (Anexo A). En todos: Maze en modo `easy`, evaluación en los niveles de entrenamiento y en niveles ilimitados (laberintos nuevos).

| Id | Descripción | Configuración | Resultados |
|---|---|---|---|
| A1 | Agente aleatorio, 5 semillas | `random.yaml` | `random_maze/20261126-195927` |
| D1 | DQN, red de Atari, nivel 5 | `dqn_maze.yaml` | `dqn_maze_nivel5/20261126-212425` |
| D2 | DQN, red IMPALA, nivel 5 | `dqn_maze_impala.yaml` | `dqn_impala_nivel5/20261127-062342` |
| D3 | DQN, 200 niveles | `dqn_maze_impala_200.yaml` | `dqn_impala_200niveles/20261128-080959` |
| D4 | DQN, 10 niveles | `dqn_impala_10niveles.yaml` | `dqn_impala_10niveles/20261128-131053` |
| D5 | Double DQN + n = 3, 10 niveles, 400 k pasos | `ddqn3_impala_10niveles.yaml` | `ddqn3_impala_10niveles/20261128-144729` |
| D6 | Double DQN + n = 3, 10 niveles, 1,2 M pasos | `ddqn3_impala_10niveles_1200k.yaml` | `ddqn3_impala_10niveles_1200k/20261128-171919` |
| D7 | Double DQN + n = 5, más exploración | `ddqn5_impala_10niveles_explora.yaml` | `ddqn5_impala_10niveles_explora/20261130-190320` |
| P1 | PPO, nivel 5 | `ppo_nivel5.yaml` | `ppo_nivel5_sin_norm/20261208-210017` |
| P2 | PPO, 10 niveles (hiperparámetros del paper) | `ppo_10niveles.yaml` | `ppo_10niveles/20261208-211922` |
| P3 | Barrido lr × coeficiente de entropía | `ppo_barrido.yaml` | `ppo_barrido/20261209-185644` |
| P4 | PPO, 10 niveles, mejor configuración, 3 semillas | `ppo_10niveles_mejor.yaml` | `ppo_10niveles_mejor/20261210-181947` |
| P5 | P4 + penalización por paso (semillas 0 y 1) | `ppo_10niveles_penalizacion.yaml` | `ppo_10niveles_penalizacion/20261210-211922` |
| P6 | PPO, 200 niveles, 25 M pasos | `ppo_200niveles.yaml` | `ppo_200niveles/20261209-052440` |
| P7 | PPO, niveles ilimitados, 25 M pasos | `ppo_ilimitados.yaml` | `ppo_ilimitados/20261211-063704` |
| P8 | P7 + 10 M pasos sin cambios (control) | `ppo_ilimitados_control.yaml` | `ppo_ilimitados_control/20261213-112506` |
| P9 | P7 + 10 M pasos con γ = 0,99 y entropía 0,001 (**modelo final**) | `ppo_ilimitados_ajuste.yaml` | `ppo_ilimitados_ajuste/20261213-131303` |

Hardware: portátil con GPU NVIDIA RTX 5080 Laptop, Windows 11. Velocidad orientativa: DQN 30–180 pasos/s y PPO ~1 500–2 000 pasos/s.

## Referencias principales

- K. Cobbe, C. Hesse, J. Hilton y J. Schulman. *Leveraging Procedural Generation to Benchmark Reinforcement Learning*. ICML 2020. Código: [openai/procgen](https://github.com/openai/procgen).
- V. Mnih et al. *Human-level control through deep reinforcement learning*. Nature, 2015.
- J. Schulman et al. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347, 2017.
- L. Espeholt et al. *IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures*. ICML 2018.
- Apuntes de la asignatura: Tema 6 (MDP y aprendizaje por refuerzo) y Tema 7 (Deep Q-Networks; gradiente de política).

La lista completa está en la memoria.

## Uso de IA

Durante el proyecto he usado el asistente Claude (Anthropic) como apoyo en la planificación, la explicación de conceptos, el código, la depuración y la memoria. El detalle está en la declaración de uso de IA de la memoria.