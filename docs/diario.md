# Diario del proyecto · RL en Procgen Maze

Proyecto final de Introducción a la IA (UMH). Agente propio de aprendizaje por refuerzo para el juego **maze** de Procgen (Cobbe et al., 2020).

Formato de cada día: **Qué hemos hecho · Decisiones · Problemas y soluciones · Siguiente paso**. Al final, la documentación técnica de cada archivo y las referencias.

---

## Semana 3

### Miércoles 25 nov · Cambio de entorno e instalación de Procgen

**Qué hemos hecho**

1. **Replanteamiento del proyecto.** Para acortar tiempos, el trabajo se centra en programar un agente que resuelva el laberinto. Se pasa de nuestro entorno propio (ProcMaze, carpeta `proyecto-rl-procmaze`) al **Procgen original de OpenAI** (`procgen-maze-v0`), que es el entorno del paper en el que se basa el trabajo. ProcMaze se conserva sin tocar como segunda opción.
2. **Descartado el "ProcMaze" de Perli** (Univ. de Tartu, 2019, `github.com/MeelisPerli/ProcMaze`): es un juego de Unity 2018.3 en C# sin interfaz de RL (no hay Python, ni Gym, ni forma de controlar al jugador desde código). Se puede citar como generador alternativo (Wave Function Collapse).
3. **Revisados otros entornos con enemigos o vista isométrica** (Griddly, MiniHack): ninguno se instala directamente en nuestro equipo (Windows, Python 3.15). Se queda Procgen.
4. **Instalación** en una carpeta nueva, con Python 3.10 (Procgen solo publica versiones hasta 3.10).
5. **Prueba del entorno:** observación `Box(0, 255, (64, 64, 3), uint8)`, 15 acciones (`Discrete(15)`), recompensa 10 al llegar al queso.

**Comandos**

```powershell
py install 3.10
mkdir C:\proyectos\proyecto-rl-procgen
cd C:\proyectos\proyecto-rl-procgen
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install procgen==0.10.7 gym==0.26.2
python -c "import gym; env = gym.make('procgen:procgen-maze-v0', distribution_mode='easy'); print(env.observation_space, env.action_space); print(env.reset().shape)"
pip install gym3
python -m procgen.interactive --env-name maze --distribution-mode easy
```

**Decisiones**

| Decisión | Motivo |
|---|---|
| Entorno: Procgen maze, modo `easy` | Es el benchmark del paper; la guía pide "evitar programar tu propio entorno"; `easy` es el modo de bajo cómputo del paper |
| Carpeta nueva `C:\proyectos\proyecto-rl-procgen`, fuera de OneDrive | Ruta sin caracteres especiales (ver problemas) y sin sincronizar el `.venv` |
| `.venv` propio con Python 3.10 | Procgen 0.10.7 solo tiene versiones instalables hasta Python 3.10 |
| No reutilizar código de ProcMaze de momento | Empezar limpio a partir del entorno |
| Q-learning con tabla no aplica | La observación es una imagen: no hay tabla posible; el agente será DQN con red convolucional (Tema 7) |

**Problemas y soluciones**

| Problema | Causa | Solución |
|---|---|---|
| `No runtime installed that matches 3.10` | Solo estaba instalado Python 3.15 | `py install 3.10` |
| `fatal: failed to load image ...planetCorner_left.png` | La parte en C++ de Procgen no admite rutas con caracteres no ASCII (`3º`, `Introducción`) | Proyecto movido a `C:\proyectos\proyecto-rl-procgen` y `.venv` creado de nuevo |
| Avisos `Gym has been unmaintained...` y `UserWarning` de `reset` | Procgen usa la API antigua de `gym` (reset sin `seed`, step con 4 valores) | No son errores; se resuelven con nuestro wrapper (26 nov) |

---

### Jueves 26 nov · Wrapper, infraestructura y baseline aleatorio

**Qué hemos hecho** (en orden de implementación)

#### 1. Wrapper de Procgen a la API de Gymnasium (`envs/`)

Procgen da la API antigua: `reset()` devuelve solo la imagen, `step()` devuelve 4 valores y **`reset()` a mitad de episodio no reinicia nada** (gym3 imprime "early reset ignored"). Nuestra clase `ProcgenEnv` habla directamente con el motor (`ProcgenGym3Env`) y ofrece la API moderna, la misma que en las prácticas:

```python
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(action)
```

- **4 acciones** en lugar de 15: `MOVE_ACTIONS = (5, 7, 3, 1)` = ↑ → ↓ ←, el mismo orden que CliffWalking en el Tema 6.
- **Observación `(3, 64, 64)` en `uint8`**: canales primero (como espera `Conv2d` de PyTorch); se normaliza (/255) dentro de la red, y en memoria ocupa 4 veces menos que en `float32`.
- **`terminated` / `truncated` separados**: en maze el episodio solo acaba al llegar al queso (`terminated`, +10) o al agotar los **500 pasos** (`truncated`).
- **Semillas:** `reset(seed=s)` da siempre el mismo nivel; `num_levels` y `start_level` eligen el conjunto de niveles (como en el paper).
- **`render_mode`**: `None`, `"rgb_array"` (imagen 512 × 512) o `"human"` (ventana, como en las prácticas).
- Registro `Procgen-v0` para usar `gym.make("Procgen-v0", env_name="maze")`.

```powershell
pip install gymnasium pytest
pytest
```
→ **26 passed**.

#### 2. Infraestructura de experimentos (`utils/`, `configs/`)

Lo que pide la guía: configuración en YAML, varias semillas y resultados en crudo en CSV/JSON.

- `utils/config.py` → `load_config`: lee el YAML y comprueba las claves obligatorias.
- `utils/results.py` → `make_run_dir`, `save_config`, `save_json` y `CSVLogger`: cada ejecución en `results/<experimento>/<fecha-hora>/`.
- `configs/random.yaml`: maze `easy`, semillas 0–4, 100 episodios; **200 niveles de entrenamiento** y **test en niveles ilimitados** (protocolo del paper).

```powershell
pip install pyyaml matplotlib pandas
pytest
```
→ **36 passed**. Versiones compatibles con numpy 1.26.4 (Procgen y gym no funcionan con numpy 2): matplotlib 3.10.9, pandas 2.3.3.

#### 3. Probar el entorno (`scripts/probar_entorno.py`)

Antes de programar el agente: imprime qué devuelven `reset` y `step`, juega episodios al azar y los muestra en pantalla (`--ver`) o los guarda en un GIF.

```powershell
python -m scripts.probar_entorno --ver
python -m scripts.probar_entorno --ver --fps 5
python -m scripts.probar_entorno --ver --num-levels 1 --start-level 7 --episodios 3
python -m scripts.probar_entorno                  # sin ventana: GIF en results/gifs/
```

Teclas de la ventana: **P** pausa, **S** paso a paso, **F** rápido, **O** oculta la ayuda.

Observaciones: en `easy` hay laberintos diminutos (un episodio se resolvió en 1 paso) y otros grandes; en el **nivel 7** el aleatorio no llega nunca en 500 pasos.

#### 4. Baseline aleatorio

Primer resultado del proyecto: la referencia mínima que debe superar DQN. Se hizo en 4 pasos siguiendo la estructura de la práctica de Q-learning.

| Paso | Archivo | Equivale en la práctica a |
|---|---|---|
| 2.2 | `agents/random_agent.py` → clase `RandomAgent(environment, params)` con `act` y `test` | `qlearning/qlearning.py` → clase `QLearning(environment, params)` con `test` |
| 2.3 | `utils/evaluation.py` → `summarize`, `mean_std`, `summarize_seeds` | `np.mean(results)` del barrido y `mean_reward` / `mean_variance` del JSON de la práctica 2 |
| 2.4 | `maze_random_test.py` → función `test_random()` | `taxi_q_learning_test.py` → función `test_qlearning()` |
| 2.5 | `tests/test_random_agent.py` | (la práctica no tenía tests) |

```powershell
python maze_random_test.py
pytest
```
→ **48 passed** (26 wrapper + 10 utils + 12 agente).

**Resultados del baseline aleatorio** (`results/random_maze/<fecha-hora>/summary.json`; 5 semillas × 100 episodios; media ± desviación típica entre semillas; ~30 s)

| Niveles | Éxito | Recompensa media | Pasos medios | Pasos en los éxitos |
|---|---|---|---|---|
| Entrenamiento (200 niveles) | 54,0 % ± 4,4 | 5,40 ± 0,44 | 290 ± 24 | 112 ± 17 |
| Test (ilimitados) | 57,4 % ± 3,8 | 5,74 ± 0,38 | 285 ± 17 | 126 ± 12 |

Lectura: el aleatorio llega en algo más de la mitad de los episodios porque en `easy` hay laberintos pequeños, pero tarda mucho (más de 100 pasos incluso cuando llega). Train y test son parecidos porque el azar no memoriza niveles. **DQN tendrá que superar ese 54–57 % y, sobre todo, llegar en muchos menos pasos, también en niveles nuevos.**

**Decisiones**

| Decisión | Motivo |
|---|---|
| Wrapper sobre `ProcgenGym3Env` y no sobre el `gym` antiguo | `reset()` del gym antiguo no reinicia a mitad de episodio |
| 4 acciones de movimiento | En maze el resto de las 15 no hace nada; un espacio más pequeño facilita aprender |
| Imagen en `uint8`, canales primero | Memoria de repetición 4 veces más pequeña; formato de PyTorch |
| Protocolo del paper: 200 niveles de train, test ilimitado, modo `easy` | Comparable con Cobbe et al. (2020) |
| 5 semillas, media ± desviación | Requisito de la guía |
| Estructura de clases y scripts como en la práctica | Que el código siga la asignatura |
| Métrica principal: tasa de éxito; además, pasos en los éxitos | Éxito = métrica del paper para maze; los pasos miden la eficiencia |
| Semilla solo en el primer `reset` de cada evaluación | Si se pasa en todos, se repite siempre el mismo nivel |

**Problemas y soluciones**

| Problema | Causa | Solución |
|---|---|---|
| `ModuleNotFoundError: No module named 'scripts'` | La carpeta `scripts/` no existía | Crearla como paquete (New → Python Package) |
| `check_env` fallaba al añadir `render_mode="human"` | El comprobador intentaba abrir la ventana | Un único `check_env` con `skip_render_check=True` y un test aparte para la ventana |
| GIF de 24 MB | Fotogramas de 512 × 512 | Reducidos a 256 × 256 y uno de cada dos |
| Versión de procgen con `"\n"` en `config.json` | `procgen.__version__` trae un salto de línea | `str(version).strip()` |

**Siguiente paso**

- Fin de semana: repositorio nuevo en GitHub (`.gitignore`, `requirements.txt`, `README.md`) y correo al profesor sobre el cambio a Procgen.
- **DQN con red convolucional** (Tema 7): memoria de repetición, red objetivo y entrenamiento en **1 nivel** (el 7) → punto de control del **lunes 30 nov**.

---

## Documentación · `envs/procgen_wrapper.py`

**Base:** Tema 6, apartado 01 (piezas del MDP) y ciclo agente–entorno; diap. 63–66 (CliffWalking: acciones 0 ↑ 1 → 2 ↓ 3 ←). API de `gymnasium.Env`. Código de Procgen: `procgen/env.py` (`get_combos`) y `gym3/interop.py` (`ToGymEnv`).

**Comparación con la práctica:** en la práctica el entorno venía hecho (`gym.make('CliffWalking-v1')`). Aquí Procgen no tiene la API de Gymnasium, así que la construimos; a cambio, el resto del código usa el entorno exactamente igual que en la práctica (`reset`, `step`, `terminated`, `truncated`, `render_mode`).

| Elemento | Qué hace |
|---|---|
| `MOVE_ACTIONS = (5, 7, 3, 1)` | Índices de Procgen para ↑ → ↓ ← |
| `ProcgenEnv(env_name, num_levels, start_level, distribution_mode, action_set, render_mode, render_fps, **procgen_kwargs)` | Constructor con validación de parámetros |
| `action_space`, `observation_space` | `Discrete(4)` y `Box(0, 255, (3, 64, 64), uint8)` |
| `_make_procgen(rand_seed)` | Crea el motor; con `"human"` lo envuelve en la ventana de gym3 (una sola ventana) |
| `_observe()` | Lee recompensa, imagen (pasa de 64×64×3 a 3×64×64) y si el episodio empezó |
| `reset(seed, options)` | Recrea el motor si hay semilla o el episodio está a medias; si acaba de terminar, usa el nivel siguiente que Procgen ya ha generado |
| `step(action)` | Traduce la acción, avanza, cuenta pasos; al terminar: `terminated = prev_level_complete`, `truncated` = no completado (500 pasos) y exige `reset()` |
| `render()` | Imagen 512 × 512 con `"rgb_array"`; con `"human"` la ventana se actualiza sola |
| `close()` | Cierra el motor y la ventana |

**Tests** (`tests/test_procgen_wrapper.py`, 26): registro y `check_env`, espacios, parámetros inválidos, misma semilla → mismo nivel, `num_levels=1` y rangos de niveles, errores (step antes de reset, acción inválida), episodios aleatorios (llegar = `terminated` y +10; tiempo = `truncated` a los 500 pasos), render y ventana.

## Documentación · infraestructura (`utils/config.py`, `utils/results.py`, `configs/`)

**Base:** guía del trabajo (YAML, semillas, resultados en crudo). **Práctica:** los hiperparámetros iban en el diccionario `params` del script y los resultados de la práctica 2 en un JSON por ejecución (`results/test/<fecha>.json`); aquí el `params` sale del YAML y cada ejecución tiene su carpeta con configuración, CSV y resumen.

| Función | Qué hace |
|---|---|
| `load_config(path)` | `yaml.safe_load` (solo datos, no ejecuta código) + comprueba `experiment`, `agent`, `env`, `seeds`, `eval` |
| `make_run_dir(experiment)` | Crea `results/<experimento>/<AAAAmmdd-HHMMSS>/` sin pisar ejecuciones anteriores |
| `save_config(run_dir, config)` | `config.json` = configuración + metadatos (fecha, versiones, GPU, comando, commit) |
| `save_json(path, data)` | JSON legible en UTF-8 |
| `CSVLogger(path)` | Una fila por episodio; cabecera automática; `flush` en cada fila |

## Documentación · baseline aleatorio

### `agents/random_agent.py` · `RandomAgent`

**Base:** Tema 6, apartado 02 (la política π(s) → a), apartado 03 (rollout y utilidad), diap. 68 (`env.action_space.sample()`); Tema 7 parte 1, panel 2 (la política aleatoria como referencia en CartPole).

| Método | Qué hace | Comparación con `QLearning` de la práctica |
|---|---|---|
| `__init__(environment, params={})` | Guarda el entorno, `action_size`, una **copia** sembrada del espacio de acciones (`params.get('seed')`) y `results` | Mismo constructor y misma lectura de `params.get(...)` |
| `act(state)` | Ignora el estado y devuelve `int(action_space.sample())` | En la práctica la decisión está dentro de `train`/`test` (`np.argmax(q_table[state])`); aquí es un método para que DQN tenga la misma interfaz |
| `test(total_episodes, save_results=False)` | Juega episodios y devuelve una lista de diccionarios (`episode`, `level_seed`, `reward`, `steps`, `success`) | Mismo bucle `reset` → `while True` → `step` → `break`, mismo `sleep` con `"human"` y mismo `print(..., end='\r')` |

Cambios respecto a la práctica:
1. `total_reward += reward` **antes** del `break`. En la práctica 2 (parte A) iba después y no contaba la última recompensa; aquí la última es el +10 del queso.
2. La semilla solo en el primer `reset`, para fijar la secuencia de niveles sin repetir siempre el mismo.
3. Se guarda más que la recompensa: nivel, pasos y éxito (`success = terminated`).

### `utils/evaluation.py`

**Base:** Tema 6, apartado 04, "Evaluación Monte Carlo" (panel 5: jugar muchas veces y promediar).

| Función | Qué hace |
|---|---|
| `summarize(results)` | Métricas de una semilla: `success_rate`, `mean_reward`, `mean_steps`, `mean_steps_success` (NaN si no hay éxitos) |
| `mean_std(values)` | Media y desviación típica entre semillas con `nanmean`/`nanstd` (ignora NaN) |
| `summarize_seeds(per_seed)` | Aplica `mean_std` a cada métrica de las 5 semillas |

Comparación: en la práctica 2 el JSON guardaba `mean_reward` y `mean_variance`, que en realidad era la desviación típica (`np.std`); aquí se llama `std`.

### `maze_random_test.py`

**Estructura igual que `taxi_q_learning_test.py`:** una función (`test_random`) y `if __name__ == '__main__'`; entorno con `gym.make(...)` pasado al agente. Como en `taxi_q_learning_train_opt.py`, se crea un objeto nuevo en cada combinación (conjunto × semilla).

Flujo: `load_config` → `make_run_dir` → `save_config` → para `train` y `test`, para cada semilla: `gym.make('Procgen-v0', ...)` → `RandomAgent(...).test(100)` → filas al CSV → `summarize` → al final `summarize_seeds` y `summary.json`.

Salida en `results/random_maze/<fecha-hora>/`: `config.json`, `episodes.csv` (1000 filas: `split, seed, episode, level_seed, reward, steps, success`) y `summary.json`.

### `tests/test_random_agent.py` (12 tests)

Acciones válidas (los 4 movimientos), reproducibilidad con la misma semilla, copia del espacio de acciones, parámetros por defecto, formato de `test()` con `reward == 10 × success` (detecta el fallo de la práctica), reproducibilidad de `test()` y niveles en [0, 200), nivel 7 imposible para el aleatorio, `save_results`, y las tres funciones de `evaluation.py` con un ejemplo calculado a mano (éxito 2/3, 30 pasos en los éxitos).

<!-- PARTE A · pegar en docs/diario.md justo DESPUÉS del bloque del jueves 26 nov (antes de "## Documentación · envs/procgen_wrapper.py") -->

### Jueves 26 nov (noche) · Repositorio en GitHub y primera versión de DQN

**Qué hemos hecho** (en orden de implementación)

#### 1. Repositorio nuevo en GitHub

Repositorio propio para el proyecto Procgen (el de ProcMaze se conserva aparte): https://github.com/AdrianColomoMoragues/proyecto-rl-procgen

- `.gitignore`: fuera `.venv/`, cachés de Python y pytest, `.idea/`, modelos entrenados (`*.pt`, `*.pth`, `*.pkl`, `*.npy`) y los GIF de prueba. **`results/` sí se sube**: la guía pide los resultados en crudo en el repositorio.
- `requirements.txt` con las versiones fijadas (Python 3.10, numpy 1.26.4) y PyTorch 2.11.0 + CUDA 12.8 en un comentario aparte.
- `README.md` con instalación, uso, estado y el resultado del baseline.
- `maze_random_test.py` movido de `tests/` a la raíz: pytest ejecuta como test todo archivo que acabe en `_test.py`, así que lanzaba el baseline entero en cada `pytest`.
- Quitadas del repositorio las carpetas `__pycache__` que se habían subido en un commit anterior.

```powershell
Move-Item tests\maze_random_test.py .
git rm -r --cached envs/__pycache__ scripts/__pycache__
git add .gitignore requirements.txt README.md pytest.ini
git commit -m "Estructura del proyecto: .gitignore, requirements y README; quitar cachés de Python"
git add utils/__init__.py utils/config.py utils/results.py configs/ tests/test_utils.py
git commit -m "Infraestructura de experimentos: YAML, CSV y JSON"
git add agents/ utils/evaluation.py maze_random_test.py tests/test_random_agent.py results/ docs/
git commit -m "Baseline aleatorio: agente, evaluación, resultados y diario"
git push -u origin main
```

#### 2. DQN (paso 3), siguiendo la práctica 2 y el Tema 7

| Paso | Archivo | Qué hace | En la práctica 2 |
|---|---|---|---|
| 3.1 | `agents/replay_buffer.py` → `ReplayBuffer` | Memoria de repetición: `push`, `sample`, `__len__` | `ReplayBuffer` |
| 3.2 | `agents/dqn_agent.py` → `QNetwork` | Red convolucional de Mnih et al. (2015) adaptada a 3 × 64 × 64 | `MLPRegressor(32, 32)` |
| 3.3 | `agents/dqn_agent.py` → `DQNAgent` | `epsilon`, `act`, `update`, `sync_target_network`, `train`, `test`, `save_model`, `read_model` | `QLearningDQN` |
| 3.4 | `configs/dqn_maze.yaml` | Hiperparámetros y protocolo | `params` de `lunar_lander_train.py` |
| 3.5 | `maze_dqn_train.py` | Entrenar, guardar el modelo, evaluar en modo voraz | `lunar_lander_train.py` + `lunar_lander_test.py` |

Comprobaciones de cada paso:

```powershell
# 3.1 memoria: capacidad 3 con 5 transiciones -> quedan las 3 últimas
python -c "import numpy as np; from agents.replay_buffer import ReplayBuffer; b = ReplayBuffer(capacity=3, seed=0); [b.push(np.full((3,64,64), i, np.uint8), i % 4, float(i), np.full((3,64,64), i+1, np.uint8), i == 4) for i in range(5)]; print(len(b), [t[1] for t in b.buffer])"
# 3.2 red: 602 788 parámetros, salida (1, 4), GPU disponible
python -c "import torch; from agents.dqn_agent import QNetwork; net = QNetwork(4); print(sum(p.numel() for p in net.parameters()), torch.cuda.is_available())"
# 3.3 agente: 3000 pasos en el nivel 5 (funciona; no aprende todavía)
python -c "from envs.procgen_wrapper import ProcgenEnv; from agents.dqn_agent import DQNAgent; env = ProcgenEnv(env_name='maze', num_levels=1, start_level=5); agent = DQNAgent(env, {'seed': 0}); print(agent.device); res = agent.train(3000); print(len(res), res[-1])"
# 3.4 configuración
python -c "from utils.config import load_config; import pprint; pprint.pprint(load_config('configs/dqn_maze.yaml'))"
# 3.5 prueba corta y entrenamiento completo
python maze_dqn_train.py --steps 3000
python maze_dqn_train.py
```

Resultado de 3.3: `cuda`; 6 episodios en 2597 pasos (uno llega al queso por azar); ε = 0,884; pérdida 0,0053; test voraz 0/2.

#### 3. Elección del nivel para el punto de control

Antes de pedir generalización, comprobamos que DQN aprende **un** laberinto. Éxito del agente aleatorio por nivel (20 episodios, semilla 0):

| Nivel | Éxito aleatorio | Pasos en los éxitos |
|---|---|---|
| 0, 11, 14, 17, 24, 25 | 100 % | 4–100 (demasiado fáciles) |
| **5** | **40 %** | **263** |
| 7 | 5 % | 342 (casi nunca ve la recompensa) |
| 4, 6, 10, 18, 19, 26, 28 | 0 % | — |

Se elige el **nivel 5**: el aleatorio llega a veces (DQN verá la recompensa) pero tarda mucho (hay margen para mejorar). Se descarta el 7, propuesto al principio.

#### 4. Primer entrenamiento de DQN: **no aprende**

`python maze_dqn_train.py` con `configs/dqn_maze.yaml` (nivel 5, 200 000 pasos, `train_freq` 1, minilote 32, C = 1000, ε de 1 a 0,05 con decaimiento 50 000, lr 1e-4, semilla 0), en la RTX 5080:

| | Resultado |
|---|---|
| Episodios de entrenamiento | 449 |
| Tiempo | 1762 s (≈ 29 min, ≈ 113 pasos/s) |
| Evaluación voraz en el nivel 5 | **0 % de éxito** (10/10 episodios agotan los 500 pasos) |
| Evaluación voraz en niveles nuevos | 10 % (1 de 10: un laberinto con el queso a 2 pasos; casualidad) |
| Agente aleatorio en el nivel 5 (referencia) | 40 % de éxito, 263 pasos |

**DQN no ha aprendido nada de momento**: su política voraz es peor que el azar en el nivel que ha entrenado.

**Diagnóstico** (pruebas complementarias en CPU con la misma clase, 30 000 – 120 000 pasos, `train_freq` 4):

1. **La red predice los mismos Q-valores en todos los estados** (desviación típica 0 entre 2000 estados de la memoria; Q ≈ 0,05 para las 4 acciones). Ha aprendido una constante, "esto vale 0,05 esté donde esté el ratón", en vez de una función del estado.
2. Por eso la política voraz repite siempre la misma acción (→): avanza 4 casillas, choca con una pared y se queda empujando los 500 pasos.
3. **Causa de fondo: entre un estado y otro solo cambia un 3 % de los píxeles.** Laberinto, queso y fondo son fijos durante el episodio; solo se mueve el ratón, de unos pocos píxeles. La red sin entrenar ya da Q casi idénticos en todos los estados (desviación ≈ 0,0002), y con una recompensa escasa (10 solo al final, 0 en todo lo demás) lo más fácil para ella es ignorar la imagen. La opción `center_agent` de Procgen no cambia nada en maze.
4. Tampoco aprende con **penalización de 0,01 por paso** (100 000 pasos) ni con **multi-step de 10 pasos** (100 000 pasos).
5. No es un fallo de implementación: memoria, objetivo con `(1 − terminated)`, `gather`, red objetivo y evaluación funcionan como en los apuntes y lo comprueban los tests. Es la dificultad real de aprender desde imágenes con recompensa escasa: el paper de Procgen entrena maze con millones de pasos y otra arquitectura.
6. **Velocidad:** 113 pasos/s es lento. Con un minilote de 32 en cada paso, la GPU está casi parada y el cuello de botella es preparar el minilote en Python.

**Decisiones**

| Decisión | Motivo |
|---|---|
| Repositorio nuevo para Procgen; el de ProcMaze se conserva | Poder retomar y modificar ProcMaze más adelante |
| `results/` se sube al repositorio | La guía pide los resultados en crudo |
| Estructura de DQN como la práctica 2 (`ReplayBuffer`, clase del agente con `train`/`test`/`save_model`/`read_model`) | Que el código siga la asignatura |
| Red y entrenamiento en PyTorch, no `MLPRegressor` | El estado es una imagen: hace falta una red convolucional, y además controlar la pérdida, la red objetivo y la GPU |
| ε por pasos (exponencial) y no por episodios | Como en el Tema 7; en maze los episodios duran de 1 a 500 pasos |
| Guardar `terminated`, no `done` | Llegar al queso es un final real; agotar el tiempo no |
| Pérdida de Huber y recorte del gradiente a ±100 | Como en los apuntes ("Código de DQN, 5 de 5"); la práctica usaba MSE sin recorte |
| Punto de control en un solo nivel (el 5) | Comprobar que aprende antes de pedir que generalice |

**Problemas y soluciones**

| Problema | Causa | Solución |
|---|---|---|
| `git remote add origin` → `remote origin already exists` | PyCharm ya había inicializado el repositorio | Comprobar con `git remote -v`; no hacía falta añadirlo |
| `.venv/`, `.idea/`, `__pycache__` aparecían en `git status` | Faltaba el `.gitignore` | Añadir `.gitignore`; `git rm -r --cached` de los `__pycache__` ya subidos |
| `maze_random_test.py` dentro de `tests/` | pytest lo recogía como test (`*_test.py`) | Moverlo a la raíz |
| **DQN no aprende en el nivel 5** | La red ignora la imagen: los estados se diferencian en un 3 % de píxeles y la recompensa es escasa | Pendiente: ver "Siguiente paso" |
| Entrenamiento lento (113 pasos/s) | Un minilote pequeño en cada paso | Pendiente: `train_freq` 4 y minilote 128 |

**Siguiente paso**

1. **Red del paper de Procgen (IMPALA CNN)**: paso 1, *max-pooling* y bloques residuales; conserva detalles pequeños como el ratón (Cobbe et al., 2020; Espeholt et al., 2018).
2. **Acelerar**: `train_freq: 4` y `batch_size: 128` (mismas transiciones vistas por paso, cuatro veces menos llamadas).
3. Si no basta: **multi-step** (n = 3–5), variante de DQN del Tema 7.
4. **Punto de control del lunes 30 nov**: si DQN sigue sin aprender un nivel, plan B = volver a **ProcMaze** como entorno principal (observación en rejilla, donde Q-learning ya funciona) y presentar Procgen como el intento con imágenes y su diagnóstico.

<!-- PARTE B · pegar en docs/diario.md después de "### tests/test_random_agent.py (12 tests)" y antes de "## Referencias" -->

## Documentación · DQN

### `agents/replay_buffer.py` · `ReplayBuffer`

**Base:** Tema 7 parte 1, "Memoria de repetición": guardar experiencias y entrenar con minilotes sorteados rompe la correlación entre pasos seguidos y reutiliza los datos; es válido porque Q-learning es *off-policy*. Tabla "Hiperparámetros de la memoria de repetición" (péndulo 10 000 / Atari 1 000 000).

| Método | Qué hace | Comparación con la práctica 2 |
|---|---|---|
| `__init__(capacity=50000, seed=None)` | `deque(maxlen=capacity)` (al llenarse, expulsa la más antigua) + `random.Random(seed)` propio | Igual, pero con generador propio en lugar de `random` global: minilotes reproducibles |
| `push(state, action, reward, next_state, terminated)` | Guarda la transición (s, a, r, s', terminated) | La práctica la llamaba `done`, pero guardaba `terminated`; aquí se llama por su nombre |
| `sample(batch_size)` | Sortea sin repetición, `zip(*samples)` y arrays: imágenes `uint8`, acciones `int64` (lo exige `gather`), recompensas y `terminated` `float32` | Misma estructura |
| `__len__()` | Número de transiciones guardadas (para `learning_starts`) | Igual |

Las imágenes se guardan en `uint8`: 50 000 transiciones × 2 imágenes × 12 288 bytes ≈ **1,2 GB** (en `float32` serían 4,9 GB).

### `agents/dqn_agent.py` · `QNetwork`

**Base:** Tema 7 parte 1, "La red convolucional de DQN" (Mnih et al., 2015), "Pesos y sesgo en una capa convolucional" y "Propiedades de la capa convolucional".

| Capa | Salida | Parámetros |
|---|---|---|
| Entrada (imagen `uint8` → `/255` dentro de `forward`) | 3 × 64 × 64 | — |
| Conv 32 filtros 8×8, paso 4 + ReLU | 32 × 15 × 15 | 6 176 |
| Conv 64 filtros 4×4, paso 2 + ReLU | 64 × 6 × 6 | 32 832 |
| Conv 64 filtros 3×3, paso 1 + ReLU + Flatten | 1024 | 36 928 |
| Densa 512 + ReLU | 512 | 524 800 |
| Densa de salida, sin activación | 4 Q-valores (↑ → ↓ ←) | 2 052 |
| **Total** | | **602 788** |

Tamaño de cada capa: `(entrada − kernel) / paso + 1`. Diferencia con Atari: una imagen en color en vez de 4 fotogramas en gris, porque en maze solo se mueve el ratón y la imagen actual ya es un estado de Markov.

### `agents/dqn_agent.py` · `DQNAgent`

**Base:** Tema 7 parte 1, pseudocódigo de DQN (Mnih et al., 2015) y algoritmo versión 2 (pasos a–i); función de pérdida término a término; política ε-greedy sobre la salida de la red; "Código de DQN" 1 a 5.

| Método | Qué hace | Comparación con `QLearningDQN` |
|---|---|---|
| `__init__(environment, params={})` | Hiperparámetros con `params.get`; semillas (numpy y torch); dispositivo `cuda`/`cpu`; red principal Q_θ y red objetivo Q_θ̄ sincronizadas; Adam; Huber (`SmoothL1Loss`); memoria | Misma estructura; red en PyTorch; la tasa de aprendizaje es un hiperparámetro (en la práctica estaba fija) |
| `epsilon(step)` | ε = ε_end + (ε_start − ε_end)·e^(−step/decay) | La práctica usaba `EpsilonGreedyGeom` por episodio |
| `act(state, epsilon=0.0)` | ε-voraz: al azar con probabilidad ε; si no, `argmax` de la red. `@torch.no_grad()` | `exploration_exploitation` |
| `update()` | d) minilote → e) objetivo y = r + γ·max Q_θ̄(s')·(1 − terminated) sin gradiente, predicción con `gather` → f) Huber → g) `zero_grad`, `backward`, `clip_grad_value_(100)`, `step` | `train_networks` (con `partial_fit` y MSE) |
| `sync_target_network()` | h) θ̄ ← θ con `load_state_dict` | `copy.deepcopy` |
| `train(total_steps)` | Bucle por pasos a)–i) de la diap. "Código de DQN (1 de 5)"; una fila de resultados por episodio (recompensa, pasos, éxito, ε, pérdida media) | `train(total_episodes)` |
| `test(total_episodes, seed=None)` | Evaluación voraz (ε = 0), mismo formato que el agente aleatorio | `test` |
| `save_model` / `read_model` | Pesos en `.pt` (`state_dict`) | `pickle` |

### `configs/dqn_maze.yaml`

| Parámetro | Valor | Origen / motivo |
|---|---|---|
| `gamma` | 0,99 | Tema 7 (péndulo) y Mnih et al. |
| `learning_rate` | 1e-4 | Calibrado en CartPole en ProcMaze; Atari 2,5e-4 |
| `batch_size` | 32 | Atari (tabla de hiperparámetros de la memoria) |
| `buffer_capacity` | 50 000 | Entre péndulo y Atari; ~1,2 GB |
| `learning_starts` | 1000 | ~2 episodios al azar antes de aprender |
| `train_freq` | 1 | Como el péndulo |
| `target_update_freq` (C) | 1000 | Episodios de hasta 500 pasos |
| ε | 1 → 0,05, decaimiento 50 000 | Más exploración por la recompensa escasa |
| Entrenamiento | 200 000 pasos, solo el nivel 5, semilla 0 | Punto de control |
| Evaluación | 10 episodios voraces en el nivel 5 y en niveles nuevos | Evaluación voraz separada (guía) |

### `maze_dqn_train.py`

**Estructura igual que `lunar_lander_train.py`:** función `train_dqn(config_file, total_steps=None)` + `if __name__ == '__main__'`, con `--config` y `--steps` (prueba corta).

Flujo para cada semilla: `gym.make('Procgen-v0', ...)` con los niveles de entrenamiento → `DQNAgent(environment, params + seed)` → `train(total_steps)` → `train.csv` y `models/dqn_seed<s>.pt` → éxito en el último 10 % de episodios → para `train` y `test`: `agent.env = gym.make(...)` y `test(episodes)` voraz → `eval.csv` → `summary.json` (`train_final`, `train`, `test`, `tiempo_s`).

Salida en `results/dqn_maze_nivel5/<fecha-hora>/`: `config.json`, `train.csv` (`seed, episode, step, reward, steps, success, epsilon, loss`), `eval.csv` (mismo formato que el baseline), `summary.json` y `models/`.

Curva de aprendizaje rápida (éxito y pasos medios cada 20 000 pasos):

```powershell
python -c "import pandas as pd; d = pd.read_csv(r'results\dqn_maze_nivel5\<carpeta>\train.csv'); d['bloque'] = d['step'] // 20000; print(d.groupby('bloque')[['success', 'steps', 'epsilon']].mean().round(2))"
```

<!-- PARTE C · añadir a "## Referencias" -->

- Mnih, V. et al. (2015). *Human-level control through deep reinforcement learning*. Nature, 518, 529–533.
- Espeholt, L. et al. (2018). *IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures*. ICML (red IMPALA CNN, usada en Procgen).
- Tema 7 parte 1 (Deep Q-Networks): memoria de repetición y sus hiperparámetros, red objetivo, pseudocódigo de DQN, Código de DQN 1–5, DQN a partir de imágenes, variantes de DQN (multi-step, Double DQN).
- Práctica Q-learning 2, parte B: `QLearningDQN`, `ReplayBuffer`, `lunar_lander_train.py`, `lunar_lander_test.py`.
- Documentación de PyTorch: `nn.Module`, `nn.Conv2d`, `nn.Linear`, `torch.optim.Adam`, `nn.SmoothL1Loss`, `Tensor.gather`, `nn.utils.clip_grad_value_`, `state_dict`.
- Documentación de Python: `collections.deque`, `random.Random`, `argparse`.

---

## Referencias

- Cobbe, K., Hesse, C., Hilton, J. y Schulman, J. (2020). *Leveraging Procedural Generation to Benchmark Reinforcement Learning*. ICML. arXiv:1912.01588.
- Procgen (OpenAI): https://github.com/openai/procgen — `procgen/env.py` (`ProcgenGym3Env`, `get_combos`).
- gym3 (OpenAI): `gym3/interop.py` (`ToGymEnv`), `gym3/viewer.py` (`ViewerWrapper`).
- Gymnasium (Farama Foundation): API de `Env`, `spaces`, `utils.env_checker.check_env`, registro de entornos.
- Perli, M. (2019). *ProcMaze* (Univ. de Tartu): https://github.com/MeelisPerli/ProcMaze — descartado; generador por Wave Function Collapse.
- Apuntes de la asignatura: Tema 6 (MDP y aprendizaje por refuerzo: apartados 02, 03, 04, diap. 63–66 y 68); Tema 7 parte 1 (Deep Q-Networks: política aleatoria como referencia, DQN a partir de imágenes).
- Prácticas de la asignatura: Q-learning 1 (CliffWalking/Taxi: clase `QLearning`, `test`, scripts y barrido) y Q-learning 2 (LunarLander: resultados en JSON, fallos de la recompensa tras el `break`).
- Documentación de PyYAML (`safe_load`), NumPy (`nanmean`, `nanstd`), pytest (fixtures, `approx`) y los módulos `csv`, `json` y `pathlib` de Python.