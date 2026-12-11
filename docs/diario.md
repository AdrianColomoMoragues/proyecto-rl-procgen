# Diario del proyecto · RL en Procgen Maze

Proyecto final de Introducción a la IA (UMH). Agente propio de aprendizaje por refuerzo para el juego **maze** de Procgen (Cobbe et al., 2020): un ratón tiene que llegar al queso en laberintos generados proceduralmente.

Formato de cada día: **Qué hemos hecho · Decisiones · Problemas y soluciones · Siguiente paso**. Después, la documentación técnica de cada archivo y las referencias.

| Día | Contenido |
|---|---|
| Miércoles 25 nov | Cambio de entorno a Procgen e instalación |
| Jueves 26 nov (mañana y tarde) | Wrapper a Gymnasium, infraestructura de experimentos y baseline aleatorio |
| Jueves 26 nov (noche) | Repositorio en GitHub y DQN con la red de Atari: **no aprende** |
| Viernes 27 nov (mañana) | DQN con la red IMPALA: **aprende el nivel 5** (punto de control superado) |
| Viernes 27 nov (resto) | Ver jugar al agente (`maze_dqn_test.py`) y configuración de 200 niveles |
| Sábado 28 nov | 200 niveles (**no generaliza**), gráficas, Double DQN, multi-step, evaluación con ε y comparación con 10 niveles |
| Sábado 28 nov (tarde y noche) | Velocidad del entrenamiento, Double DQN + multi-step con 1,2 M de pasos y cierre del ajuste |
| Lunes 30 nov | Opción A: multi-step de 5 pasos, más exploración y memoria de 200 000 (solo YAML) |
| Martes 1 dic | Resultado de la opción A (**8 de 10 niveles con ε = 0,05**) y plan de PER (paso 1: `SumTree`) |
| Lunes 7 dic | Cambio de plan: **PPO** (Tema 7 parte 2) en lugar de PER, como segundo método propio |
| Martes 8 dic | PPO paso a paso (entornos en paralelo, GAE, actor-crítico, K pasadas), **colapso** en el nivel 5 y su arreglo, y **10 niveles: 9 de 10** |
| Miércoles 9 dic | PPO con 200 niveles: **97 % en los vistos, 64 % en los nuevos**, y la brecha según el número de niveles. Por la tarde, preparar el barrido |
| Jueves 10 dic | **Barrido 5 × 5** (lr × entropía), mejor configuración con **3 semillas (96,7 % ± 4,7; nivel 6 resuelto)**, código de la penalización por paso y YAML de niveles ilimitados |
| Viernes 11 dic | **Penalización por paso** (más directo, pero explora menos) y **niveles ilimitados: 86 % en laberintos nuevos** |
| Chuleta de comandos | Todos los comandos del proyecto y para qué sirve cada uno |

**Estado al 11 dic**

En PPO, "voraz" es la acción más probable y "con azar" es sortear con π (en DQN, ε = 0,05).

| Agente | Niveles de entrenamiento | Éxito voraz (vistos) | Pasos en los éxitos | Éxito voraz (nuevos) | Éxito con azar (nuevos) |
|---|---|---|---|---|---|
| Aleatorio | 200 | 54,0 % ± 4,4 | 112 | 57,4 % ± 3,8 | — |
| DQN · red de Atari | 1 (nivel 5) | 0 % | — | — | — |
| **DQN · red IMPALA** | 1 (nivel 5) | **100 %** | **20** | 0 % | — |
| DQN · IMPALA | 10 | 46 % (4 de 10 niveles) | 16 | 1 % | 16 % |
| Double DQN + multi-step (n = 3) · IMPALA, 400 000 pasos | 10 | 43 % (5 de 10 niveles) | 12 | 7 % | 22 % |
| Double DQN + multi-step (n = 3) · IMPALA, 1,2 M pasos | 10 | 67 % (6 de 10 niveles) | 14 | 4 % | 19 % |
| Double DQN + multi-step (n = 5), más exploración, memoria 200 000 · 1,2 M pasos (opción A) | 10 | 48 % voraz / 74 % con ε = 0,05 (8 de 10 niveles) | 16 | 5 % | 20 % |
| DQN · IMPALA | 200 | 29 % | 2,6 | 19 % | — |
| PPO · IMPALA, normalizando ventajas (colapsa) | 1 (nivel 5) | 0 % | — | 10 % | 10 % |
| **PPO · IMPALA** | 1 (nivel 5) | **100 %** | **20** | 20 % | 30 % |
| **PPO · IMPALA · 5 M pasos** | 10 | **92 % (9 de 10 niveles)**, igual con azar | 17 | 6 % | 34 % |
| **PPO · IMPALA · 25 M pasos** | 200 | **97 %**, igual con azar | 13 | 33 % | **64 %** |
| **PPO · lr 1e-3 (mejor del barrido) · 5 M · 3 semillas** | 10 | 79 % ± 29,7 (con azar **96,7 % ± 4,7**; 2 semillas al 10/10) | 18 | 8 % ± 2,9 | 40 % ± 5,9 |
| PPO · lr 1e-3 + penalización 0,01 por paso · semillas 0 y 1 | 10 | 92–93 % (9 de 10), igual con azar | 16 | 9–10 % | 23–33 % |
| **PPO · 25 M · niveles ilimitados** | ∞ | 44 % (niveles 0–199, con azar 81 %) | 4 | 51 % | **86 %** |

Todas las filas de DQN y PPO son de una sola semilla (la 0) salvo las indicadas. El aleatorio, de 5. Las evaluaciones del nivel 5 son de 10 episodios; las demás, de 100.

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

**Siguiente paso**

Wrapper de Procgen a la API de Gymnasium y probar el entorno antes de programar ningún agente.

---

### Jueves 26 nov (mañana y tarde) · Wrapper, infraestructura y baseline aleatorio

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

Observaciones: en `easy` hay laberintos diminutos (un episodio se resolvió en 1 paso) y otros grandes; en el **nivel 7** el aleatorio no llega en 500 pasos en esa prueba.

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

**Resultados del baseline aleatorio** (`results/random_maze/<fecha-hora>/summary.json`; 5 semillas × 100 episodios; media ± desviación típica entre semillas; ~30 s). Las tres ejecuciones guardadas (`20261126-195111`, `-195302`, `-195927`) dan exactamente los mismos números: el baseline es reproducible.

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

- Repositorio nuevo en GitHub (`.gitignore`, `requirements.txt`, `README.md`) y correo al profesor sobre el cambio a Procgen.
- **DQN con red convolucional** (Tema 7): memoria de repetición, red objetivo y entrenamiento en **un solo nivel** como punto de control del **lunes 30 nov**. (Se propuso el nivel 7; por la noche se cambió al nivel 5, ver más abajo.)

---

### Jueves 26 nov (noche) · Repositorio en GitHub y DQN con la red de Atari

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
| 3.2 | `agents/dqn_agent.py` → `QNetwork` | Red convolucional de Atari (Mnih et al., 2015) adaptada a 3 × 64 × 64 | `MLPRegressor(32, 32)` |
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

Salidas: 3.1 → `3 [2, 3, 0]`; 3.2 → `602788 True`; 3.3 → `cuda`, 6 episodios en 2597 pasos (uno llega al queso por azar), ε = 0,884, pérdida 0,0053, test voraz 0/2.

#### 3. Elección del nivel para el punto de control

Antes de pedir generalización, comprobamos que DQN aprende **un** laberinto. Éxito del agente aleatorio por nivel (20 episodios, semilla 0):

| Nivel | Éxito aleatorio | Pasos en los éxitos |
|---|---|---|
| 0, 11, 14, 17, 24, 25 | 100 % | 4–100 (demasiado fáciles) |
| **5** | **40 %** | **263** |
| 7 | 5 % | 342 (casi nunca ve la recompensa) |
| 4, 6, 10, 18, 19, 26, 28 | 0 % | — |

Se elige el **nivel 5**: el aleatorio llega a veces (DQN verá la recompensa) pero tarda mucho (hay margen para mejorar). Se descarta el 7, propuesto al principio.

#### 4. Primer entrenamiento de DQN (red de Atari): **no aprende**

`python maze_dqn_train.py` con `configs/dqn_maze.yaml` (red `nature`, nivel 5, 200 000 pasos, `train_freq` 1, minilote 32, C = 1000, ε de 1 a 0,05 con decaimiento 50 000, lr 1e-4, semilla 0), en la RTX 5080. Resultados en `results/dqn_maze_nivel5/20261126-212425/` (la carpeta `-212325` es la prueba corta de 3000 pasos).

| | Resultado |
|---|---|
| Episodios de entrenamiento | 449 |
| Éxito en el último 10 % de episodios de entrenamiento | 25 % (por debajo del 40 % del aleatorio) |
| Tiempo | 1762 s (≈ 29 min, ≈ 113 pasos/s) |
| Evaluación voraz en el nivel 5 | **0 % de éxito** (10/10 episodios agotan los 500 pasos) |
| Evaluación voraz en niveles nuevos | 10 % (1 de 10: un laberinto con el queso a 2 pasos; casualidad) |

**Diagnóstico** (pruebas complementarias en CPU con la misma clase, 30 000 – 120 000 pasos, `train_freq` 4):

1. **La red predice los mismos Q-valores en todos los estados** (desviación típica 0 entre 2000 estados de la memoria; Q ≈ 0,05 para las 4 acciones). Ha aprendido una constante, "esto vale 0,05 esté donde esté el ratón", en vez de una función del estado.
2. Por eso la política voraz repite siempre la misma acción (→): avanza 4 casillas, choca con una pared y se queda empujando los 500 pasos.
3. **Causa de fondo: entre un estado y otro solo cambia un 3 % de los píxeles.** Laberinto, queso y fondo son fijos durante el episodio; solo se mueve el ratón, de unos pocos píxeles. La red sin entrenar ya da Q casi idénticos en todos los estados (desviación ≈ 0,0002), y con una recompensa escasa (10 solo al final, 0 en todo lo demás) lo más fácil para ella es ignorar la imagen. La opción `center_agent` de Procgen no cambia nada en maze.
4. Tampoco aprende con **penalización de 0,01 por paso** (100 000 pasos) ni con **multi-step de 10 pasos** (100 000 pasos).
5. No es un fallo de implementación: memoria, objetivo con `(1 − terminated)`, `gather`, red objetivo y evaluación funcionan como en los apuntes y lo comprueban los tests. La sospecha es la red (ver 27 nov).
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
| **DQN no aprende en el nivel 5** | La red ignora la imagen: los estados se diferencian en un 3 % de píxeles y la recompensa es escasa | Cambiar la red (27 nov) |
| Entrenamiento lento (113 pasos/s) | Un minilote pequeño en cada paso | `train_freq` 4 y minilote 128 (27 nov) |

**Siguiente paso**

1. **Red del paper de Procgen (IMPALA CNN)** (Cobbe et al., 2020; Espeholt et al., 2018).
2. **Acelerar**: `train_freq: 4` y `batch_size: 128`.
3. Si no basta: **multi-step** (n = 3–5), variante de DQN del Tema 7. Plan B el lunes 30: volver a ProcMaze.

---

### Viernes 27 nov (mañana) · Red IMPALA: DQN aprende el nivel 5

**Qué hemos hecho** (en orden de implementación)

#### 1. Comprobar la hipótesis antes de cambiar nada: ¿la red ve al ratón?

Si el problema es que la red no distingue dónde está el ratón, debería fallar también en una tarea **supervisada** mucho más sencilla: adivinar la posición del ratón a partir de la imagen. Prueba (en CPU): 4000 imágenes del nivel 5 recorridas al azar (48 posiciones distintas), posición del ratón obtenida comparando cada imagen con el fondo (mediana de todas), 3000 para entrenar y 1000 para comprobar, 400 pasos de Adam con minilote 32 y la misma tasa de aprendizaje (1e-4).

| Red | Error en las 1000 imágenes de comprobación (1 = no sabe nada, predice la media) |
|---|---|
| Red de Atari (`QNetwork`) | **0,997** → no encuentra al ratón |
| Red IMPALA (`ImpalaQNetwork`) | **0,02** → lo localiza casi perfectamente |

Conclusión: **el problema era la red, no el algoritmo.** La red de Atari no "ve" al ratón; la IMPALA sí.

#### 2. Por qué la red IMPALA y no la de Atari ⭐

> **Pieza clave del proyecto.** Es lo que separa "no aprende" de "aprende". Revisarla cuando se vea el detalle de las capas convolucionales en el Tema 8 (el Tema 7 lo anuncia en "Propiedades de la capa convolucional"), por si allí toca programarla de otra forma.

Las dos son **redes neuronales convolucionales** (Tema 4: redes multicapa y retropropagación; Tema 7: "DQN a partir de imágenes"). En DQN la red hace el papel de la tabla Q: entra la imagen y salen los 4 Q-valores. Tienen casi el mismo número de pesos (602 788 frente a 623 172); lo que cambia es **cómo están organizadas las capas**:

| | Red de Atari (Mnih et al., 2015; Tema 7) | Red IMPALA (Espeholt et al., 2018; Cobbe et al., 2020) |
|---|---|---|
| Primera capa | 32 filtros **8 × 8 con paso 4** | 16 filtros **3 × 3 con paso 1** |
| Cómo reduce la imagen | Con el paso de las convoluciones: 64 → 15 → 6 → 4 | Con ***max-pooling*** 3 × 3 paso 2: 64 → 32 → 16 → 8 |
| Capas convolucionales | 3 | 15 (3 secuencias × [1 conv + 2 bloques residuales de 2 conv]) |
| Bloques residuales | No | Sí: `x + F(x)` |
| Capa densa | 512 | 256 |
| Parámetros | 602 788 | 623 172 |
| ¿Localiza al ratón? (prueba anterior) | No (0,997) | Sí (0,02) |
| DQN en el nivel 5 | 0 % | **100 %** |

Por qué funciona la IMPALA:

1. **No se salta píxeles.** Los filtros 3 × 3 con paso 1 recorren la imagen entera. Los 8 × 8 con paso 4 de Atari reducen 64 × 64 a 15 × 15 en una sola capa y "emborronan" un objeto de pocos píxeles con el fondo. En Atari funciona porque los objetos importantes son más grandes o se mueven (y usa 4 fotogramas).
2. **El *max-pooling* conserva lo que destaca.** Reduce el tamaño a la mitad quedándose con el **valor máximo** de cada ventana: si un filtro detecta al ratón, esa activación sobrevive a la reducción en lugar de promediarse con el fondo.
3. **Los bloques residuales** (`x + F(x)`, He et al., 2016) permiten más capas sin que el gradiente se pierda: cada bloque aprende solo una corrección sobre lo que ya llega.
4. **Es la red del paper de Procgen**, que la usa en los 16 juegos.

El algoritmo DQN no cambia (memoria, red objetivo, `update`, ε): como dicen los apuntes, "con imágenes el algoritmo no cambia: cambian el estado y la red". Se conservan las dos redes y se elige con `network: nature` o `network: impala` en el YAML, para poder compararlas.

#### 3. Código añadido

**`agents/dqn_agent.py`** (paso 3.6): tres clases nuevas entre `QNetwork` y `DQNAgent`, un diccionario y dos cambios en `DQNAgent.__init__`.

| Elemento | Qué hace |
|---|---|
| `ResidualBlock(channels)` | ReLU → conv 3 × 3 → ReLU → conv 3 × 3 y suma la entrada: `x + out` |
| `ConvSequence(in, out)` | Conv 3 × 3 → `MaxPool2d(3, stride=2, padding=1)` (mitad de tamaño) → 2 `ResidualBlock` |
| `ImpalaQNetwork(n_actions, depths=(16, 32, 32))` | 3 `ConvSequence` (64 → 32 → 16 → 8) → ReLU → Flatten (2048) → densa 256 → ReLU → 4 Q-valores; `/255` dentro de `forward` |
| `NETWORKS = {'nature': QNetwork, 'impala': ImpalaQNetwork}` | Traduce el nombre del YAML en la clase |
| `self.network = params.get('network', 'nature')` | Nuevo hiperparámetro; por defecto la red de Atari, así la configuración antigua sigue funcionando |
| `Network = NETWORKS[self.network]` | Crea la red principal y la objetivo con la clase elegida (tienen que ser iguales) |

**`configs/dqn_maze_impala.yaml`** (paso 3.7): igual que `dqn_maze.yaml` con tres cambios.

| Parámetro | `dqn_maze.yaml` | `dqn_maze_impala.yaml` | Motivo |
|---|---|---|---|
| `network` | `nature` (por defecto) | `impala` | La red que ve al ratón |
| `batch_size` | 32 | 128 | Cuatro veces más grande… |
| `train_freq` | 1 | 4 | …y cuatro veces menos a menudo: se ven las mismas transiciones por paso (128 / 4 = 32), con cuatro veces menos llamadas; la GPU aprovecha mejor los lotes grandes. Atari usa `train_freq` 4 en la tabla de los apuntes |

Comprobaciones:

```powershell
python -c "from envs.procgen_wrapper import ProcgenEnv; from agents.dqn_agent import DQNAgent; env = ProcgenEnv(); print(type(DQNAgent(env, {'network': 'impala'}).q_net).__name__, type(DQNAgent(env, {}).q_net).__name__)"
pytest
python maze_dqn_train.py --config configs/dqn_maze_impala.yaml --steps 3000
python maze_dqn_train.py --config configs/dqn_maze_impala.yaml
```

Salidas: `ImpalaQNetwork QNetwork`; `48 passed`; la prueba corta crea `results/dqn_impala_nivel5/20261127-062243/`.

#### 4. Entrenamiento con la red IMPALA: **aprende**

`configs/dqn_maze_impala.yaml`: red `impala`, nivel 5, 200 000 pasos, minilote 128 cada 4 pasos, resto igual. Resultados en `results/dqn_impala_nivel5/20261127-062342/` (commit `1fbf25b3`, RTX 5080 Laptop, Python 3.10.11, torch 2.11.0+cu128).

Salida del entrenamiento:

```
semilla 0 | dispositivo cuda
Training started!
Step  200000 | Episode  5959 | Reward  10.0 | Steps  25 | eps 0.067 | loss 0.0003
Training finished!
test voraz | train
Episode    9 | Total reward:   10.0 | Steps:  20
test voraz | test
Episode    9 | Total reward:    0.0 | Steps: 500

Resumen de la evaluación voraz (media ± desviación entre semillas)
train: éxito 100.0% ± 0.0% | pasos 20 ± 0
test : éxito 0.0% ± 0.0% | pasos 500 ± 0
Tiempo: 1122.5 s
```

**Comparación en el nivel 5** (mismo algoritmo, mismo nivel, mismos 200 000 pasos):

| | Aleatorio | DQN · red de Atari | **DQN · red IMPALA** |
|---|---|---|---|
| Éxito voraz en el nivel 5 | 40 % | 0 % | **100 %** |
| Pasos | 263 | 500 | **20** |
| Episodios de entrenamiento | — | 449 | 5960 |
| Éxito en el último 10 % del entrenamiento (con exploración) | — | 25 % | 100 % |
| Niveles nuevos (voraz) | — | 10 % (casualidad) | 0 % |
| Tiempo | ~30 s | 1762 s (113 pasos/s) | **1122 s (178 pasos/s)** |

**Curva de aprendizaje** (`train.csv`, media por bloques de 20 000 pasos; el bloque 10 es solo el último paso):

| Pasos | Éxito | Pasos por episodio | ε | Qué pasa |
|---|---|---|---|---|
| 0–20k | 0,41 | 407 | 0,82 | Casi todo al azar: el 40 % del aleatorio |
| 20k–40k | 0,75 | 274 | 0,56 | **Empieza a aprender**: supera al aleatorio aunque explora mucho |
| 40k–60k | **1,00** | 95 | 0,39 | Llega siempre, aun con un 39 % de acciones al azar |
| 60k–80k | 1,00 | 42 | 0,28 | Acorta el camino |
| 80k–100k | 1,00 | 27 | 0,21 | |
| 100k–200k | 1,00 | 22–24 | 0,16 → 0,07 | **Estable**: ya no mejora |

```powershell
python -c "import pandas as pd, glob; f = sorted(glob.glob(r'results\dqn_impala_nivel5\*\train.csv'))[-1]; print(f); d = pd.read_csv(f); d['bloque'] = d['step'] // 20000; print(d.groupby('bloque')[['success', 'steps', 'epsilon']].mean().round(2))"
```

**Qué está pasando**

1. **Ha aprendido el laberinto:** llega siempre y por un camino casi directo (20 pasos frente a los 263 del aleatorio, 13 veces menos).
2. **Primero aprende a llegar y después a llegar rápido.** El éxito llega al 100 % entre los 40 000 y los 60 000 pasos, pero los pasos siguen bajando (95 → 42 → 27 → 22). Es la propagación hacia atrás del valor del queso (ecuación de Bellman, Tema 6): los estados cerca del queso aprenden antes y el camino óptimo se completa desde el final.
3. **Más episodios con los mismos pasos:** 5960 frente a 449, porque al aprender los episodios se acortan (el último, 25 pasos).
4. **En entrenamiento se estabiliza en ~22 pasos** y en la evaluación voraz son 20: la exploración que queda (ε ≈ 0,07) añade algún paso.
5. **Niveles nuevos: 0 %, y es lo esperado.** Solo ha visto un laberinto y se lo ha aprendido de memoria; no ha aprendido a "resolver laberintos". Es la conclusión principal del paper de Procgen (con pocos niveles, sobreajuste) y la misma que obtuvimos con Q-learning en ProcMaze.
6. **Para un nivel, 200 000 pasos sobran:** con ~100 000 bastaría.
7. **Más rápido que con la red de Atari** (178 frente a 113 pasos/s) pese a ser una red más profunda, gracias al minilote de 128 cada 4 pasos.

**Decisiones**

| Decisión | Motivo |
|---|---|
| Comprobar la hipótesis con una prueba supervisada antes de cambiar la red | Saber que el cambio ataca la causa real y poder justificarlo en la memoria |
| Red IMPALA (`network: impala`) para el resto del proyecto | Localiza al ratón (0,02 frente a 0,997) y DQN aprende con ella; es la red del paper de Procgen |
| Conservar la red de Atari (`network: nature`) | Comparación en la memoria: mismo algoritmo, solo cambia la red |
| Minilote 128 cada 4 pasos | Mismas transiciones por paso, más rápido |
| Destacar la red en el diario y en la memoria | Pieza clave; probablemente se trabaje en el Tema 8 |
| Punto de control (aprender un nivel) superado | Se puede pasar a generalización |

**Problemas y soluciones**

| Problema | Causa | Solución |
|---|---|---|
| No estaba claro dónde sustituir las líneas que crean las redes | Las instrucciones decían "sustituid las dos líneas" sin dar el contexto | Van en `DQNAgent.__init__`, bajo el comentario `# Red principal Q_θ y red objetivo Q_θ̄`; `self.network` tiene que definirse antes y `NETWORKS` antes de la clase `DQNAgent` |
| `OSError: [Errno 22] Invalid argument: 'results\\dqn_impala_nivel5\\<carpeta>\\train.csv'` | `<carpeta>` era un hueco para el nombre de la ejecución, no texto literal | Comando con `glob` que coge la última ejecución automáticamente |

**Siguiente paso**

1. **Generalización**: entrenar con **200 niveles** (protocolo del paper) y evaluar en niveles nuevos. Empezar con **1 millón de pasos** (~1,5 h por semilla a 178 pasos/s, para dejar de noche) y ver la curva.
2. **Double DQN** (segundo método propio, Tema 7: variantes de DQN).
3. **5 semillas** y **barrido de hiperparámetros** (requisitos de la guía).
4. Script de gráficas (curvas de aprendizaje) y GIF del agente entrenado.

---

### Viernes 27 nov (resto del día) · Ver jugar al agente y preparar los 200 niveles

**Qué hemos hecho**

#### 1. Ver jugar al agente entrenado (`maze_dqn_test.py`, paso 3.8)

Equivale a `lunar_lander_test.py` de la práctica 2. Carga el modelo de una ejecución (`models/dqn_seed0.pt`) y juega en una ventana (`render_mode="human"`) con la política voraz. No entrena nada. Sirve para comprobar a simple vista que ha aprendido y para enseñarlo en la exposición.

```powershell
python maze_dqn_test.py                                                   # última ejecución de IMPALA, nivel 5: va directo al queso en 20 pasos
python maze_dqn_test.py --niveles test --fps 30                           # laberintos nuevos: se le ve perdido (memorizó el nivel 5)
python maze_dqn_test.py --run results\dqn_maze_nivel5\20261126-212425     # red de Atari: empuja contra la pared
```

Por qué cada uno: el primero confirma el 100 % del nivel 5; el segundo enseña por qué hace falta entrenar con muchos niveles (sobreajuste); el tercero muestra el fallo de la red de Atari que vimos en el diagnóstico.

#### 2. Configuración de generalización: `configs/dqn_maze_impala_200.yaml`

Protocolo del paper en modo `easy`: **200 niveles de entrenamiento**, evaluación en niveles nuevos. Respecto al YAML del nivel 5 cambian:

| Parámetro | Nivel 5 | 200 niveles | Por qué |
|---|---|---|---|
| `total_steps` | 200 000 | **1 000 000** | Hay que aprender 200 laberintos, no uno |
| `buffer_capacity` | 50 000 | **100 000** | Más variedad de laberintos en la memoria (~2,5 GB de RAM) |
| `learning_starts` | 1000 | **5000** | 10–20 episodios al azar en niveles distintos antes de aprender |
| `epsilon_decay_steps` | 50 000 | **200 000** | Explorar más tiempo (ε ≈ 0,40 a los 200 000 pasos) |
| `eval.episodes` | 10 | **100** | Cada episodio es un laberinto distinto: hacen falta más para que la media sea fiable |

```powershell
python maze_dqn_train.py --config configs/dqn_maze_impala_200.yaml --steps 3000   # prueba corta: comprueba que el YAML y las carpetas funcionan
python maze_dqn_train.py --config configs/dqn_maze_impala_200.yaml                # entrenamiento completo (se lanzó el sábado 28 a las 08:10, ~2,5 h)
```

La prueba corta quedó en `results/dqn_impala_200niveles/20261127-071636/`.

#### 3. Repositorio

`requirements.txt` actualizado y subido. Los comandos de Git que usamos (y para qué sirve cada uno) están en la chuleta de comandos, al final de los días.

#### 4. Consulta sobre la red IMPALA y ResNet

- IMPALA **ya es una ResNet pequeña** (6 bloques residuales, ~623 000 parámetros), pensada para imágenes de 64 × 64.
- Una ResNet-18 estándar tiene ~11 millones de parámetros y reduce la imagen a 2 × 2. Sería mucho más lenta y con pocos datos sobreajusta más.
- Si sobra tiempo, la ampliación más barata y con bibliografía detrás es una **IMPALA más ancha** (canales ×2 o ×4). Cobbe et al. (2020) muestran que mejora la generalización en Procgen.

**Decisiones**

| Decisión | Motivo |
|---|---|
| Script aparte para ver al agente (`maze_dqn_test.py`) | Como `lunar_lander_test.py`; separa entrenar de mirar |
| 200 niveles, 1 M de pasos, una semilla de momento | Protocolo del paper; primero ver si aprende antes de gastar 5 semillas |
| Ampliación posible: IMPALA ×2 / ×4 | Experimento barato (un parámetro) y respaldado por el paper |
| Ampliación posible: otro juego de Procgen (heist o chaser) con el mismo agente | Solo cuando todo lo obligatorio esté terminado |

**Siguiente paso**

Lanzar el entrenamiento de 200 niveles y analizarlo.

---

### Sábado 28 nov · 200 niveles, Double DQN, multi-step y comparación con 10 niveles

**Qué hemos hecho** (en orden de implementación)

#### 1. Resultado con 200 niveles: **no generaliza**

`python maze_dqn_train.py --config configs/dqn_maze_impala_200.yaml` → `results/dqn_impala_200niveles/20261128-080959/` (1 000 000 de pasos, 3392 episodios, 8850 s ≈ 2 h 28 min, ≈ 113 pasos/s).

Curva de entrenamiento (`train.csv`, media por bloques de 100 000 pasos):

| Pasos | Éxito | Pasos por episodio | ε |
|---|---|---|---|
| 0–100k | 0,52 | 302 | 0,80 |
| 100k–200k | 0,52 | 281 | 0,50 |
| 200k–300k | 0,48 | 297 | 0,32 |
| 300k–400k | 0,48 | 290 | 0,22 |
| 400k–500k | 0,52 | 268 | 0,15 |
| 500k–600k | 0,44 | 302 | 0,11 |
| 600k–700k | 0,48 | 288 | 0,09 |
| 700k–800k | 0,40 | 318 | 0,07 |
| 800k–900k | 0,44 | 303 | 0,06 |
| 900k–1M | 0,44 | 303 | 0,06 |

Evaluación voraz (`summary.json`, 100 episodios):

| | Éxito | Pasos en los éxitos |
|---|---|---|
| 200 niveles vistos | 29 % | **2,6** |
| Niveles nuevos | 19 % | **2,0** |
| Aleatorio (referencia) | 54 % / 57 % | 112 / 126 |

**Qué está pasando**

1. **Se queda en el nivel del aleatorio** durante todo el millón de pasos (~50 %), y **empeora al bajar ε**: cuanto más usa lo aprendido y menos explora, peor lo hace.
2. **Solo llega cuando el queso está a 2 o 3 pasos.** Lo único que ha aprendido es "si el queso está al lado, ve hacia él". El valor del queso **no se ha propagado** a los estados lejanos.
3. **La política voraz se queda en bucle.** Es determinista en un entorno determinista: si en un estado elige → contra una pared, la imagen no cambia y vuelve a elegir → hasta agotar los 500 pasos.
4. **Por qué en 1 nivel sí y en 200 no:** con un nivel basta memorizar un laberinto; con 200 hay que aprender una regla general desde imágenes y con recompensa escasa. El paper usa 25 millones de pasos y PPO; nosotros, 1 millón con DQN.

```powershell
python -c "import pandas as pd; d = pd.read_csv(r'results\dqn_impala_200niveles\20261128-080959\train.csv'); d['bloque'] = d['step'] // 100000; print(d.groupby('bloque')[['success', 'steps', 'epsilon']].mean().round(2))"
type results\dqn_impala_200niveles\20261128-080959\summary.json
python maze_dqn_test.py --run results\dqn_impala_200niveles\20261128-080959 --episodios 5 --fps 15                  # se ven los bucles
python maze_dqn_test.py --run results\dqn_impala_200niveles\20261128-080959 --niveles test --episodios 5 --fps 15
python -m scripts.probar_entorno --ver --num-levels 200 --start-level 0 --episodios 5 --fps 15                      # el aleatorio en los mismos 200 niveles, para comparar
```

Por qué: la curva por bloques dice si aprende con el tiempo; el `summary.json` da la evaluación voraz; ver los episodios en pantalla confirma el bucle; y el aleatorio en los mismos niveles es la referencia visual.

#### 2. Gráficas como en la práctica 2 (`plot_results_html.py`)

Equivale a `plot_results_html.py` de la práctica 2. Lee **todas** las ejecuciones de `results/*/<fecha-hora>/` que tengan `train.csv` y genera `results/dqn_experiments.html` con:

1. una tabla con los hiperparámetros y la evaluación voraz de cada ejecución;
2. el éxito en el entrenamiento (media móvil de 50 episodios) frente a los pasos, con la línea del aleatorio;
3. los pasos por episodio (media móvil de 50) frente a los pasos.

```powershell
pip install plotly
python plot_results_html.py                         # todas las ejecuciones de más de 10 000 pasos
python plot_results_html.py --min-steps 100000      # solo los entrenamientos largos
```

Por qué `--min-steps`: para no llenar la gráfica con las pruebas cortas de 3000 pasos. Por qué `include_plotlyjs='cdn'`: plotly se descarga de internet al abrir el HTML y el archivo pesa menos de 0,5 MB en lugar de ~4 MB.

Con las tres primeras curvas ya se ve la historia: Atari plana (no ve al ratón), IMPALA en el nivel 5 sube del 40 % al 100 % y IMPALA con 200 niveles se queda pegada al aleatorio.

#### 3. Plan de mejora (todo son variantes de DQN de los apuntes)

| Paso | Mejora | Qué ataca | Base |
|---|---|---|---|
| 5.1 | **Double DQN** | La sobreestimación de Q (el `max` elige valores inflados por el ruido). Además es el **segundo método** que pide la guía | Tema 7, "Variantes de DQN"; van Hasselt et al. (2016) |
| 5.2 | **Multi-step (n pasos)** | Que la recompensa no viaja hacia atrás: con n pasos retrocede n estados por actualización en vez de 1 | Tema 7, "Variantes de DQN"; Hessel et al. (2018); Sutton y Barto (2018), cap. 7 |
| 5.3 | **Evaluación con ε = 0,05** además de la voraz | Los bucles de la política voraz | Mnih et al. (2015) evalúan así en Atari |
| 5.4 | **10 niveles**: DQN frente a Double DQN + multi-step | Comprobar que mejora antes de gastar una noche (~1 h cada uno) | — |
| 5.5 | **200 niveles** con la mejor versión y 2 M de pasos | Generalización | Cobbe et al. (2020) |

#### 4. Paso 5.1 · Double DQN (`agents/dqn_agent.py`)

Un hiperparámetro nuevo, `double_dqn` (por defecto `False`), y un `if` en `update` al calcular el objetivo:

| | Objetivo y |
|---|---|
| DQN | y = r + γ · **max**ₐ' Q_θ̄(s', a') · (1 − terminated): la red objetivo **elige y valora** |
| Double DQN | a* = argmaxₐ' Q_θ(s', a'); y = r + γ · Q_θ̄(s', a*) · (1 − terminated): la red principal **elige** y la objetivo **valora** |

Al separar quién elige de quién valora, el error de una red no se suma al de la otra y se reduce la sobreestimación.

#### 5. Paso 5.2 · Multi-step (`agents/replay_buffer.py`, `agents/dqn_agent.py`)

En vez de guardar (s, a, r, s'), se guarda la suma de las **n recompensas reales** siguientes y el estado **n pasos después**:

y = (r₁ + γ r₂ + … + γⁿ⁻¹ rₙ) + γⁿ · Q(sₙ) · (1 − terminated)

Con n = 1 es exactamente DQN (y el objetivo TD de Q-learning del Tema 6).

| Cambio | Dónde | Qué hace |
|---|---|---|
| `push(..., terminated, n_steps=1)` | `ReplayBuffer` | Guarda también cuántos pasos se sumaron; por defecto 1, así lo anterior sigue funcionando |
| `sample` devuelve 6 arrays | `ReplayBuffer` | El sexto es `n_steps` (`float32`) |
| `self.n_step = params.get('n_step', 1)` | `DQNAgent.__init__` | Nuevo hiperparámetro |
| `window = deque()` en `train` | `DQNAgent.train` | Las últimas n transiciones (s, a, r) que aún no se pueden guardar porque faltan recompensas |
| `_push_from_window(window, next_state, terminated)` | `DQNAgent` | Suma descontada de la ventana, saca la más antigua y la guarda con su `n` |
| Al acabar el episodio, `while window:` | `DQNAgent.train` | Vacía la ventana con transiciones más cortas (n−1, n−2… pasos) para no perder el final del episodio, que es donde está el queso |
| `discounts = γ ** n_steps` | `DQNAgent.update` | Cada fila se descuenta con su propio γⁿ |

Estos cambios en `dqn_agent.py` y `replay_buffer.py` los aplicó Claude directamente en la carpeta, igual que `tests/test_dqn_agent.py` (12 tests con un entorno de juguete, `LineaEnv`: recompensa 1 en cada paso y fin en el paso 5):

- n = 1 → 5 transiciones con recompensa 1, igual que DQN;
- n = 3 con γ = 0,5 → 1 + 0,5 + 0,25 = **1,75** y el estado 3 pasos después; al final, **1,5** (2 pasos) y **1,0** (1 paso);
- si el episodio acaba por tiempo, ninguna transición se marca como `terminated`;
- siempre una transición por paso, sea cual sea n;
- número de parámetros de las dos redes (602 788 y 623 172);
- `update` funciona en las 4 combinaciones (DQN / Double, n = 1 / n = 3).

```powershell
pytest
```
→ **50 passed** (26 wrapper + 12 aleatorio + 12 DQN). Serían 60 con `tests/test_utils.py`, que falta en la carpeta (ver problemas).

#### 6. Paso 5.3 · Evaluación también con ε = 0,05

- `DQNAgent.test(total_episodes, seed=None, epsilon=0.0)`: nuevo argumento `epsilon`. Con 0 es la voraz de siempre.
- `maze_dqn_train.py`: lee `eval.epsilons` del YAML (por defecto `[0.0]`, así los YAML antiguos funcionan igual) y evalúa cada split con cada ε. `eval.csv` lleva una columna `epsilon`; `summary.json` guarda `train` y `test` (voraz) y además `train_eps0.05` y `test_eps0.05`.
- `maze_dqn_test.py`: tres opciones nuevas, `--epsilon`, `--sin-ventana` (solo números, rápido) y `--experimento` (coge la última ejecución de ese experimento).

```powershell
python maze_dqn_test.py --experimento dqn_impala_200niveles --sin-ventana --episodios 100
python maze_dqn_test.py --experimento dqn_impala_200niveles --sin-ventana --episodios 100 --epsilon 0.05
python maze_dqn_test.py --experimento dqn_impala_200niveles --sin-ventana --episodios 100 --niveles test --epsilon 0.05
```

Por qué: comprobar, sin volver a entrenar, si el modelo de 200 niveles había aprendido algo y lo hundían los bucles (si con ε = 0,05 sube claramente) o si de verdad no aprendió. Los números de esta prueba no se guardaron (ver siguiente paso).

#### 7. Paso 5.4 · 10 niveles: DQN frente a Double DQN + multi-step

Dos YAML **idénticos salvo 3 líneas** (`experiment`, `double_dqn`, `n_step`): niveles 0–9, 400 000 pasos, ε con decaimiento 100 000 (≈ 0,40 a los 100 000 pasos y ≈ 0,07 al final), buffer 100 000, `learning_starts` 5000, evaluación con 100 episodios y `epsilons: [0.0, 0.05]`.

```powershell
python maze_dqn_train.py --config configs/dqn_impala_10niveles.yaml; python maze_dqn_train.py --config configs/ddqn3_impala_10niveles.yaml
python plot_results_html.py
```

Por qué así: el `;` encadena los dos entrenamientos para dejarlos solos (portátil enchufado y sin suspensión). Al acabar, la gráfica los pone junto a los anteriores.

**Resultados** (1 semilla, 100 episodios por evaluación):

| | DQN | **Double DQN + multi-step (n = 3)** |
|---|---|---|
| Carpeta | `dqn_impala_10niveles/20261128-131053` | `ddqn3_impala_10niveles/20261128-144729` |
| Episodios de entrenamiento | 1196 | 1479 |
| Éxito en el último 10 % del entrenamiento | 47 % | **64 %** |
| Voraz, 10 niveles vistos | **46 %** | 43 % |
| Voraz, niveles nuevos | 1 % | **7 %** |
| ε = 0,05, 10 niveles vistos | 56 % | 54 % |
| ε = 0,05, niveles nuevos | 16 % | **22 %** |
| Niveles resueltos (voraz) | 4 de 10 (2, 3, 8, 9) | **5 de 10 (0–4)** |
| Niveles resueltos (ε = 0,05) | 5 de 10 (también el 0) | **6 de 10 (también el 5)** |
| Tiempo | 5790 s (97 min, 69 pasos/s) | 4407 s (73 min, 91 pasos/s) |

Éxito voraz por nivel (`eval.csv`, split `train`, entre 7 y 16 episodios por nivel; entre paréntesis, pasos):

| Nivel | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| DQN | 0 | 0 | 1 (3 p.) | 1 (16 p.) | 0 | 0 | 0 | 0 | 1 (21 p.) | 1 (18 p.) |
| Double + n = 3 | 1 (1 p.) | 1 (23 p.) | 1 (3 p.) | 1 (16 p.) | 1 (22 p.) | 0 | 0 | 0 | 0 | 0 |

Curva de entrenamiento (éxito por bloques de 50 000 pasos):

| Pasos (miles) | 0–50 | 50–100 | 100–150 | 150–200 | 200–250 | 250–300 | 300–350 | 350–400 |
|---|---|---|---|---|---|---|---|---|
| DQN | 0,31 | 0,36 | 0,26 | 0,42 | 0,45 | 0,46 | 0,40 | **0,49** (estancado) |
| Double + n = 3 | 0,27 | 0,36 | 0,42 | 0,49 | 0,50 | 0,59 | 0,59 | **0,62** (sigue subiendo) |

```powershell
python -c "import pandas as pd; [print(f, pd.read_csv(f).assign(b=lambda d: d.step // 50000).groupby('b')['success'].mean().round(2).tolist()) for f in [r'results\dqn_impala_10niveles\20261128-131053\train.csv', r'results\ddqn3_impala_10niveles\20261128-144729\train.csv']]"
python -c "import pandas as pd; e = pd.read_csv(r'results\ddqn3_impala_10niveles\20261128-144729\eval.csv'); print(e[e.split == 'train'].groupby(['epsilon', 'level_seed'])['success'].mean().unstack(0))"
```

Por qué: el primero da la curva por bloques de las dos versiones; el segundo, qué niveles resuelve cada una (cambiad la carpeta para ver DQN).

**Qué nos dice esto**

1. **Cada nivel se resuelve al 100 % o al 0 %.** La política es determinista: en los niveles aprendidos llega siempre, y en los demás se queda en bucle. Las medias del 43–46 % no significan que llegue a veces: **domina 4 o 5 laberintos y los demás no**.
2. **Double DQN + multi-step aprende más y no había terminado de aprender**: su curva sigue subiendo a los 400 000 pasos y la de DQN está estancada. En la voraz salen parecidos (43 % frente a 46 %), pero resuelve un nivel más y generaliza algo mejor (7 % y 22 % frente a 1 % y 16 %).
3. **Con ε = 0,05 sube unos 10 puntos.** Los bucles eran parte del problema, pero no todo: aun con ε, la mitad de los niveles no los resuelve.
4. **En niveles nuevos sigue muy por debajo del aleatorio** (7–22 % frente a 57 %). Con 10 niveles memoriza los que ha visto y no aprende a resolver laberintos en general: la conclusión del paper.
5. **Ha ido más lento** (69–91 pasos/s, frente a 178 en el nivel 5 y 113 con 200 niveles). Pendiente de investigar, porque condiciona los entrenamientos largos.

#### 8. Arreglo de la tabla de la gráfica

La tabla de `dqn_experiments.html` salía cortada (solo se veían 2 de las 5 filas). Arreglado en `plot_results_html.py` (lo aplicó Claude): la altura de la tabla crece con el número de ejecuciones (`table_share`), la figura también (`height = 1100 + 45 · ejecuciones`) y la columna del nombre es más ancha (`columnwidth`).

**Decisiones**

| Decisión | Motivo |
|---|---|
| Atacar el fallo de 200 niveles con variantes de DQN de los apuntes (Double, multi-step) | Tienen base en el Tema 7 y Double DQN es el segundo método que pide la guía |
| Probar primero con 10 niveles (~1 h) | Saber si las mejoras funcionan antes de gastar una noche con 200 |
| Evaluar siempre voraz **y** con ε = 0,05 | Separar "no ha aprendido" de "ha aprendido pero se queda en bucle" (como Mnih et al., 2015) |
| `double_dqn` y `n_step` como hiperparámetros con valores por defecto (`False`, 1) | Los YAML antiguos dan el mismo resultado; comparar es cambiar 2 líneas |
| Al final del episodio, guardar las ventanas cortas del multi-step | Si no, se perderían las últimas n−1 transiciones, que son las que llevan el queso |
| La versión que seguimos es **Double DQN + multi-step (n = 3)** | Resuelve más niveles, generaliza algo mejor y su curva aún sube |
| Gráficas en HTML con plotly, como la práctica 2 | Misma forma de presentar resultados que la asignatura; interactivo para la exposición |
| Tabla de resultados por nivel además de las medias | Las medias esconden que cada nivel es 0 o 100 % |

**Problemas y soluciones**

| Problema | Causa | Solución |
|---|---|---|
| **DQN no generaliza con 200 niveles** (29 % voraz, por debajo del aleatorio) | El valor del queso no se propaga lejos y la política voraz entra en bucle | Plan 5.1–5.5: Double DQN, multi-step, evaluación con ε, prueba con 10 niveles |
| `maze_dqn_test.py` no aceptaba `--epsilon`, `--sin-ventana` ni `--experimento` | Claude dijo que enviaba el archivo completo y no llegó a hacerlo | Claude lo escribió directamente en la carpeta |
| Los 12 tests del multi-step no estaban | Se anunciaron y no se enviaron | Claude creó `tests/test_dqn_agent.py` |
| `pytest` da 50 passed y no 60 | Falta `tests/test_utils.py` (los 10 tests de la infraestructura del 26 nov) | Pendiente: recuperarlo de los archivos del paso 1 |
| La tabla de la gráfica salía cortada | Altura fija de la tabla en la figura | Altura y anchos según el número de ejecuciones |
| El entrenamiento va más lento (69–91 pasos/s) | Sin investigar todavía (posibles: memoria más grande, multi-step en Python, el portátil) | Pendiente antes del próximo entrenamiento largo |
| La línea 2 de `configs/dqn_impala_10niveles.yaml` dice "Double DQN + multi-step" | Comentario copiado del otro YAML | Borrar esa línea (los parámetros están bien: `double_dqn: false`, `n_step: 1`) |
| `plotly` no está en `requirements.txt` (solo en un comentario) | Se instaló después | Añadir `plotly==<versión>` (`pip show plotly`) |

**Siguiente paso**

1. Apuntar los números de la prueba con ε = 0,05 del modelo de 200 niveles (los tres comandos del punto 6).
2. Investigar por qué ha bajado la velocidad (de 178 a 69–91 pasos/s).
3. Double DQN + multi-step con los mismos 10 niveles y **más pasos** (~1,2 M, una noche), para ver si llega a dominar los 10 laberintos.
4. Después, 50 y 200 niveles (experimento "número de niveles" del paper) y 5 semillas.
5. Recuperar `tests/test_utils.py`, añadir `plotly` a `requirements.txt` y hacer commit de lo de hoy.

### Sábado 28 nov (tarde y noche) · Velocidad, 1,2 millones de pasos y cierre del ajuste

**Qué hemos hecho** (en orden)

#### 1. Por qué iba más lento el entrenamiento

Con 10 niveles el entrenamiento había bajado a 69–91 pasos/s (frente a 178 con el nivel 5). Antes de lanzar nada largo había que saber si era un fallo del código.

**Primera pista, sin ejecutar nada:** con las horas de los archivos de cada ejecución (`config.json` se escribe al empezar, `train.csv` al acabar el entrenamiento y `summary.json` al acabar la evaluación) se separa el tiempo de entrenamiento del de evaluación.

| Ejecución | Memoria | Pasos/s (solo entrenamiento) |
|---|---|---|
| Nivel 5 | 50 000 | 180 |
| 200 niveles | 100 000 | 117 |
| DQN, 10 niveles | 100 000 | 77 |
| Double + n = 3, 10 niveles | 100 000 | 102 |

La evaluación (unos 145 000 pasos voraces) tarda 8–10 minutos en cada ejecución. **Double + multi-step fue más rápido que DQN aun haciendo más cálculo.** Eso apunta a causas de fuera del código: modo de energía del portátil, temperatura u otros programas abiertos a la vez.

**Segunda prueba: cronometrar cada parte** con un script nuevo, `scripts/medir_velocidad.py` (lo escribió Claude en la carpeta):

```powershell
python -m scripts.medir_velocidad                    # memoria de 100 000, como en los YAML de 10 y 200 niveles
python -m scripts.medir_velocidad --buffer 50000     # memoria de 50 000, como en el nivel 5
python -m scripts.medir_velocidad --double           # con el objetivo de Double DQN
```

Por qué cada uno: el primero da el reparto del tiempo; el segundo comprueba si la memoria más grande es la culpable; el tercero, si lo es Double DQN.

| Parte | Tiempo por llamada (RTX 5080) |
|---|---|
| Entorno (`step`) | 0,06 ms |
| `act` (la red con 1 imagen) | 2,5 ms |
| `sample` (128 de la memoria) | 1,1–1,3 ms, **igual con 50 000 que con 100 000** |
| `update` completo | 21–23 ms (uno cada 4 pasos), **igual con Double DQN** |
| Estimado en régimen | ~120 pasos/s |

**Conclusión:** el tiempo se va en la red (`update` y `act`), no en el entorno, la memoria ni Double DQN. Con la red IMPALA y minilotes de 128, ~120 pasos/s es lo normal. Las diferencias entre ejecuciones vienen del estado del portátil.

**Decisión:** no tocar la velocidad hasta que todo funcione. Hay dos mejoras posibles para más adelante: `torch.backends.cudnn.benchmark = True` y TF32 en `DQNAgent.__init__`.

#### 2. Double DQN + multi-step con 1,2 millones de pasos (10 niveles)

Con 400 000 pasos la curva de Double + multi-step **aún subía**. Para ver si con más entrenamiento llega a dominar los 10 laberintos se creó `configs/ddqn3_impala_10niveles_1200k.yaml`. Es una copia exacta de `ddqn3_impala_10niveles.yaml` con dos cambios: `experiment: ddqn3_impala_10niveles_1200k` y `total_steps: 1200000`. Lo creó Claude en la carpeta.

```powershell
python maze_dqn_train.py --config configs/ddqn3_impala_10niveles_1200k.yaml
```

Por qué solo cambian esas dos líneas: así la única diferencia con la ejecución de 400 000 pasos es la duración, y la comparación es justa.

Resultados en `results/ddqn3_impala_10niveles_1200k/20261128-171919/` (commit `40c5538b`, 5167 episodios, 12 673 s ≈ 3 h 31 min, ≈ 95 pasos/s contando la evaluación).

| | 400 000 pasos | **1 200 000 pasos** |
|---|---|---|
| Éxito en el último 10 % del entrenamiento | 64 % | 57 % |
| Voraz, 10 niveles vistos | 43 % | **67 %** (pasos en los éxitos: 14) |
| ε = 0,05, 10 niveles vistos | 54 % | **67 %** |
| Voraz, niveles nuevos | 7 % | 4 % |
| ε = 0,05, niveles nuevos | 22 % | 19 % |
| Niveles resueltos (voraz) | 5 de 10 (0–4) | **6 de 10 (0, 2, 3, 5, 8, 9)** |

Éxito voraz por nivel (entre paréntesis, pasos):

| Nivel | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 400 000 pasos | 1 (1) | 1 (23) | 1 (3) | 1 (16) | 1 (22) | 0 | 0 | 0 | 0 | 0 |
| **1 200 000 pasos** | 1 (1) | 0 | 1 (3) | 1 (16) | 0 | 1 (20) | 0 | 0 | 1 (21) | 1 (18) |
| Aleatorio (prueba del 26 nov) | 100 % | ? | ? | ? | **0 %** | 40 % | **0 %** | **5 %** | ? | ? |

Curva de entrenamiento (bloques de 100 000 pasos):

| Pasos (miles) | 0–100 | 100–200 | 200–300 | 300–400 | 400–500 | 500–600 | 600–700 | 700–800 | 800–900 | 900–1000 | 1000–1100 | 1100–1200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Éxito | 0,36 | 0,54 | 0,51 | 0,56 | 0,60 | 0,61 | 0,59 | **0,64** | 0,58 | 0,57 | 0,58 | 0,57 |
| Pasos por episodio | 365 | 264 | 261 | 234 | 218 | 207 | 216 | 195 | 221 | 229 | 222 | 223 |
| ε | 0,63 | 0,26 | 0,13 | 0,08 | 0,06 | 0,05 | 0,05 | 0,05 | 0,05 | 0,05 | 0,05 | 0,05 |

```powershell
python -c "import pandas as pd; d = pd.read_csv(r'results\ddqn3_impala_10niveles_1200k\20261128-171919\train.csv'); d['b'] = d.step // 100000; print(d.groupby('b')[['success', 'steps', 'epsilon']].mean().round(2).T)"
python -c "import pandas as pd; e = pd.read_csv(r'results\ddqn3_impala_10niveles_1200k\20261128-171919\eval.csv'); print(e[e.split == 'train'].groupby(['epsilon', 'level_seed'])[['success', 'steps']].mean().unstack(0))"
```

**Qué nos dice**

1. **Los niveles que aprende, los aprende muy bien:** siempre y por caminos casi directos (14 pasos de media en los éxitos).
2. **Se estanca hacia los 400 000–500 000 pasos.** Triplicar el entrenamiento solo ha ganado un nivel neto (de 5 a 6); la curva es plana desde la mitad.
3. **No son los mismos niveles que a los 400 000 pasos.** Ha ganado el 5, el 8 y el 9, pero ha perdido el 1 y el 4. Con una red que comparte pesos entre niveles, aprender unos laberintos puede estropear otros (interferencia u "olvido"). Con una sola semilla no se puede saber cuánto es esto y cuánto es azar; hacen falta más semillas.
4. **Los niveles que nunca resuelve (4, 6, 7) son los difíciles de explorar.** El aleatorio no llega nunca en el 4 ni en el 6, y en el 7 solo el 5 % de las veces. Si explorando al azar casi nunca encuentra el queso, nunca recibe la recompensa y no tiene nada que aprender. **Es un problema de exploración** de ε-greedy (movimientos al azar), no de la red ni del número de pasos.
5. **ε = 0,05 ya no cambia nada en los niveles vistos** (67 % en los dos casos). Los bucles que vimos con 200 niveles no son el problema aquí.
6. **En niveles nuevos sigue muy por debajo del aleatorio** (4–19 % frente a 57 %): memoriza laberintos y no aprende a resolverlos en general.

#### 3. Una ejecución repetida por error

A las 21:25 apareció una segunda carpeta vacía (`20261128-212508`): el entrenamiento se había vuelto a lanzar. Se paró con Ctrl + C y se borró la carpeta, porque eran otras 3 horas de GPU y la carpeta vacía saldría en la gráfica.

```powershell
Remove-Item -Recurse results\ddqn3_impala_10niveles_1200k\20261128-212508
```

#### 4. Gráfica y ver jugar al agente de 1,2 M

```powershell
python plot_results_html.py
python maze_dqn_test.py --experimento ddqn3_impala_10niveles_1200k --episodios 10 --fps 15
python maze_dqn_test.py --experimento ddqn3_impala_10niveles_1200k --niveles test --episodios 5 --fps 30
python maze_dqn_test.py --experimento ddqn3_impala_10niveles_1200k --sin-ventana --episodios 100
```

Por qué cada uno:
- La gráfica pone la ejecución de 1,2 M junto a las demás. Las curvas de 400 000 y 1,2 M deberían ir parecidas al principio, y la de 1,2 M se aplana en torno a 0,6.
- El primer `maze_dqn_test` juega 10 episodios en sus niveles: en los que resuelve va directo al queso, y en el 1, 4, 6 y 7 se ve qué hace cuando no sabe (pared, ida y vuelta o deambular).
- El segundo juega en laberintos nuevos, con `--fps 30` para que cada fallo dure ~17 s y no un minuto.
- El tercero da el número exacto sin ventana.

Queda por apuntar lo que se ve en los niveles que falla.

#### 5. Dónde estamos: dejar de afinar

Quedan **20 días hasta la entrega** (18 dic) y cada experimento cuesta horas. Ya hay una historia completa para la memoria:

1. **La red importa:** la de Atari no ve al ratón y la IMPALA sí (prueba supervisada, y DQN: 0 % frente a 100 % en el nivel 5).
2. **Número de niveles:** con 1 nivel aprende el 100 %; con 10 domina 6 y falla en los difíciles de explorar; con 200 no aprende. En niveles nuevos no generaliza. Es la conclusión del paper de Procgen.
3. **Double DQN + multi-step mejoran a DQN:** más niveles resueltos y aprenden durante más tiempo.
4. **Diagnósticos:** los bucles de la política voraz (ε = 0,05) y el límite de la exploración ε-greedy.

**Decisiones**

| Decisión | Motivo |
|---|---|
| Medir la velocidad por partes antes de optimizar | Saber dónde se va el tiempo en lugar de adivinarlo |
| No optimizar la velocidad todavía (`cudnn.benchmark`, TF32 para más adelante) | ~120 pasos/s es lo normal con IMPALA; primero que todo funcione |
| 1,2 M de pasos cambiando solo `experiment` y `total_steps` | Que la única diferencia con la ejecución de 400 000 sea la duración |
| Dejar de alargar entrenamientos con 10 niveles | La curva se estanca a los 400 000–500 000 pasos; más pasos no arreglan la exploración |
| Explicar los niveles que no resuelve como problema de exploración | Coinciden con los niveles en los que el aleatorio no llega nunca |
| Pasar a cerrar los experimentos de la memoria | 20 días para la entrega y una historia ya completa |

**Problemas y soluciones**

| Problema | Causa | Solución |
|---|---|---|
| El entrenamiento iba a 69–117 pasos/s en lugar de 178 | La red IMPALA con minilote de 128 da ~120 pasos/s; el resto, el estado del portátil (energía, temperatura, otros programas) | Medido con `scripts/medir_velocidad.py`; se acepta tal cual |
| El entrenamiento de 1,2 M se lanzó dos veces | Se repitió el comando | Ctrl + C y borrar la carpeta vacía `20261128-212508` |
| Con más pasos pierde niveles que ya resolvía (1 y 4) | Interferencia entre niveles en una red compartida, o azar de una sola semilla | Pendiente: más semillas |

**Siguiente paso**

1. Apuntar lo que se ve al jugar en los niveles que falla.
2. **Decisión abierta: el barrido de 2 hiperparámetros × 5 valores que pide la guía.** Hay dos opciones:
   - Hacerlo con el Q-learning de ProcMaze (α × penalización por paso, 5 × 5, 5 semillas), que ya está hecho y documentado. Habría que consultar al profesor si lo acepta.
   - Hacer un barrido pequeño de DQN en el nivel 5, a unos 15 minutos por entrenamiento.
3. Varias semillas en los experimentos principales (1, 10 y 200 niveles; DQN frente a Double + multi-step).
4. Empezar la memoria (6 páginas) y la exposición.
5. Pendientes del mediodía: `tests/test_utils.py`, `plotly` en `requirements.txt`, el comentario de `configs/dqn_impala_10niveles.yaml` y los números de ε = 0,05 del modelo de 200 niveles.
6. Commit de lo de hoy:

```powershell
git status
git add docs/diario.md scripts/medir_velocidad.py configs/ddqn3_impala_10niveles_1200k.yaml results/ plot_results_html.py
git commit -m "Medición de velocidad, Double DQN + multi-step con 1,2M pasos y diario del 28 nov"
git push
```

---

### Sábado 28 nov (22:26) · Comprobación del modelo de 1,2 M

```powershell
python maze_dqn_test.py --experimento ddqn3_impala_10niveles_1200k --sin-ventana --episodios 100
```

Confirma el **67 %** de éxito voraz en los 10 niveles que dio `summary.json`. Por qué se repite: la evaluación del entrenamiento y la de este script sortean los niveles por separado. Si dan lo mismo, el resultado no depende de qué laberintos tocaron.

---

## Semana 4

### Lunes 30 nov · Opción A: más exploración y multi-step más largo (solo configuración)

**Qué hemos hecho**

#### 1. Objetivo: acercarse al 100 % en los 10 niveles

Con 1,2 M de pasos el agente resolvía 6 de 10 niveles y fallaba siempre en los difíciles de explorar (4, 6 y 7). Se plantearon tres opciones:

| Opción | Qué es | Pros | Contras |
|---|---|---|---|
| **A. Solo configuración** | Multi-step más largo, más exploración, memoria más grande | No hay que programar nada | Puede no bastar |
| B. *Prioritized Experience Replay* (PER) | Repasar más a menudo las transiciones con más error (Tema 7, variantes de DQN; Schaul et al., 2016) | Ataca el olvido: un acierto raro tiene mucho error y se repasa más | Hay que programar la memoria nueva |
| C. ε*z*-greedy (Dabney et al., 2021) | Al explorar, repetir la acción al azar varias veces seguidas | Recorre pasillos enteros en vez de ir y volver | En una prueba rápida ayudaba en unos niveles y empeoraba otros |

**Decisión: A esta noche**, porque no cuesta nada. Si no llega, se programa B.

Siendo realistas, el 100 % no está garantizado, sobre todo por el nivel 6, en el que ni el aleatorio ni ninguna ejecución han llegado nunca. Un agente con el 100 % ya lo tenemos en el nivel 5. En los 10 niveles, pasar de 6 a 8 o 9 ya es una mejora clara.

#### 2. `configs/ddqn5_impala_10niveles_explora.yaml`

Copia de `ddqn3_impala_10niveles_1200k.yaml` con 4 cambios (lo creó Claude en la carpeta):

| Parámetro | 1,2 M (antes) | **Opción A** | Por qué |
|---|---|---|---|
| `n_step` | 3 | **5** | Un acierto raro propaga su valor 5 casillas hacia atrás por actualización en lugar de 3 |
| `buffer_capacity` | 100 000 | **200 000** | Los aciertos raros (niveles 4, 6, 7) duran el doble en la memoria antes de ser expulsados (~5 GB de RAM) |
| `epsilon_end` | 0,05 | **0,1** | Seguir explorando durante todo el entrenamiento |
| `epsilon_decay_steps` | 100 000 | **300 000** | Explorar más tiempo: ε ≈ 0,75 a los 100 000 pasos, ≈ 0,43 a los 300 000 y ≈ 0,12 al final |
| `total_steps` | 1 200 000 | 1 200 000 | Igual, para comparar |

```powershell
python maze_dqn_train.py --config configs/ddqn5_impala_10niveles_explora.yaml
```

Por qué así: es la misma ejecución que la de 1,2 M salvo esas 4 líneas, así que la diferencia en el resultado se debe a ellas.

---

### Martes 1 dic · Resultado de la opción A y plan de PER

**Qué hemos hecho**

#### 1. Resultado de la opción A

`results/ddqn5_impala_10niveles_explora/20261130-190320/` (commit `83c4031e`, 7906 episodios, **40 933 s ≈ 11 h 22 min**; se esperaban ~3 h).

| | 1,2 M (n = 3) | **Opción A (n = 5, más exploración)** |
|---|---|---|
| Éxito en el último 10 % del entrenamiento (con ε ≈ 0,12) | 57 % | **81 %** |
| Voraz, 10 niveles vistos | **67 %** (6 niveles) | 48 % (5 niveles) |
| ε = 0,05, 10 niveles vistos | 67 % (6 niveles) | **74 % (8 niveles)** |
| Voraz, niveles nuevos | 4 % | 5 % |
| ε = 0,05, niveles nuevos | 19 % | 20 % |
| Tiempo | 3 h 31 min | 11 h 22 min |

Éxito por nivel (`eval.csv`; entre paréntesis, pasos medios):

| Nivel | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1,2 M · voraz | ✅ (1) | ❌ | ✅ (3) | ✅ (16) | ❌ | ✅ (20) | ❌ | ❌ | ✅ (21) | ✅ (18) |
| Opción A · voraz | ✅ (1) | ✅ (23) | ❌ bucle | ✅ (16) | ✅ (22) | ❌ bucle | ❌ | ❌ bucle | ✅ (21) | ❌ |
| **Opción A · ε = 0,05** | ✅ (1) | ✅ (24) | ✅ (105) | ✅ (17) | ✅ (24) | 82 % (283) | ❌ | ✅ (69) | ✅ (22) | ❌ |
| Aleatorio (26 nov) | 100 % | ? | ? | ? | 0 % | 40 % | 0 % | 5 % | ? | ? |

Curva de entrenamiento (bloques de 100 000 pasos):

| Pasos (miles) | 0–100 | 100–200 | 200–300 | 300–400 | 400–500 | 500–600 | 600–700 | 700–800 | 800–900 | 900–1000 | 1000–1100 | 1100–1200 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Éxito | 0,37 | 0,54 | 0,63 | 0,61 | 0,70 | 0,76 | 0,79 | 0,80 | **0,82** | 0,80 | 0,80 | 0,81 |
| Pasos por episodio | 359 | 280 | 226 | 216 | 177 | 145 | 128 | 122 | 108 | 118 | 117 | 114 |
| ε | 0,86 | 0,64 | 0,49 | 0,38 | 0,30 | 0,24 | 0,20 | 0,17 | 0,15 | 0,14 | 0,13 | 0,12 |

```powershell
type results\ddqn5_impala_10niveles_explora\20261130-190320\summary.json
python -c "import pandas as pd; d = pd.read_csv(r'results\ddqn5_impala_10niveles_explora\20261130-190320\train.csv'); d['b'] = d.step // 100000; print(d.groupby('b')[['success', 'steps', 'epsilon']].mean().round(2).T)"
python -c "import pandas as pd; e = pd.read_csv(r'results\ddqn5_impala_10niveles_explora\20261130-190320\eval.csv'); print(e[e.split == 'train'].groupby(['epsilon', 'level_seed'])[['success', 'steps']].mean().round(2).unstack(0))"
python plot_results_html.py
```

Por qué cada uno: el resumen da los números finales; la curva dice si sigue aprendiendo; la tabla por nivel dice qué laberintos domina; y la gráfica la compara con las ejecuciones anteriores.

**Qué está pasando**

1. **Aprende más durante el entrenamiento:** 81 % frente a 57 % al final, y los pasos por episodio bajan hasta ~115 (antes ~220). La curva sube hasta los 800 000 pasos y luego se estabiliza.
2. **Recupera el 1 y el 4 y saca por primera vez el 7**, en el que el aleatorio solo llega un 5 % de las veces. Más exploración y un multi-step más largo funcionan justo en los niveles difíciles de explorar.
3. **Pero en la evaluación voraz pierde el 2, el 5 y el 9.** En el 2, el 5 y el 7 la política voraz se queda en **bucle entre dos casillas** los 500 pasos, y basta un 5 % de acciones al azar para romperlo (el 2 pasa de 0 % a 100 %). Ha entrenado con ε ≈ 0,12 hasta el final, así que nunca ha tenido que funcionar sin azar: en esos estados los Q de dos acciones están casi empatados y la voraz alterna entre ellas.
4. **Resultado justo para la memoria: 8 de 10 niveles con ε = 0,05.** Es como evalúan Mnih et al. (2015) en Atari, y lo decimos explícitamente junto al 48 % voraz.
5. **Sigue olvidando:** el 9, que se resolvía con 1,2 M, ahora no sale ni con ε. Aprender unos laberintos estropea otros (red compartida).
6. **El 6 sigue sin salir nunca.** Ni el aleatorio ni ninguna ejecución han llegado al queso, así que no hay ninguna recompensa de la que aprender.
7. **En niveles nuevos no cambia nada** (5 % / 20 %): es un problema de generalización, no de exploración.
8. **11,4 horas en lugar de 3:** casi seguro por la memoria de 200 000 transiciones (~5 GB). Con el resto de programas, Windows usa el disco como RAM y cada `sample` se hace mucho más lento.

#### 2. Ver jugar al modelo de la opción A

```powershell
python maze_dqn_test.py --experimento ddqn5_impala_10niveles_explora --niveles train --episodios 10 --fps 5
python maze_dqn_test.py --experimento ddqn5_impala_10niveles_explora --niveles train --episodios 10 --fps 5 --epsilon 0.05
python maze_dqn_test.py --experimento ddqn5_impala_10niveles_explora --sin-ventana --episodios 100
python maze_dqn_test.py --experimento ddqn5_impala_10niveles_explora --sin-ventana --episodios 100 --epsilon 0.05
```

Por qué: los dos primeros, con ventana y despacio (`--fps 5`), dejan ver el bucle entre dos casillas de la voraz y cómo lo rompe el 5 % de azar. Los dos últimos confirman sin ventana el ~48 % y el ~74 %. Falta apuntar su salida.

#### 3. Siguiente mejora: *Prioritized Experience Replay* (PER)

**Qué es** (Tema 7, variantes de DQN; Schaul et al., 2016). En lugar de sortear el minilote con la misma probabilidad para todas las transiciones, cada una se sortea con probabilidad proporcional a su **error TD** (lo que la red se ha equivocado con ella) elevado a α. Los aciertos raros, que la red no se esperaba, se repasan muchas más veces. Como esto cambia la distribución de los datos, cada transición se corrige con un peso de *importance sampling*, (N · P(i))^(−β), con β subiendo de 0,4 a 1 durante el entrenamiento.

**Qué puede y qué no puede arreglar:**

| Nivel / problema | ¿PER ayuda? | Por qué |
|---|---|---|
| Olvido (el 9, que salía y se perdió) | **Sí** | Sus aciertos tienen mucho error y se repasan más |
| El nivel 6 | **No** | No hay ningún acierto del 6 en la memoria; PER solo amplifica experiencias que existen. Ahí haría falta exploración (opción C) |
| Niveles nuevos | **No** | La memoria solo tiene los niveles 0–9; es un problema de generalización |

En la memoria se presentará como **mejora en los niveles de entrenamiento**, no como algo que generaliza.

**Plan en 4 pasos**

| Paso | Archivo | Qué hace |
|---|---|---|
| 1 | `agents/sum_tree.py` + `tests/test_sum_tree.py` (5 tests) | Árbol de sumas: guarda las prioridades en las hojas y en cada nodo la suma de sus hijos. Así se sortea con probabilidad proporcional en O(log N) en lugar de recorrer las 200 000 |
| 2 | `agents/prioritized_replay_buffer.py` + tests | Memoria con prioridades: `alpha` 0,6, `eps` (para que ninguna prioridad sea 0), `max_priority` (las nuevas entran con la máxima, para repasarse al menos una vez), `sample(batch, beta)` → los 6 arrays + índices + pesos, `update_priorities(idxs, errores)` |
| 3 | `agents/dqn_agent.py` | Parámetros `per`, `beta_start` 0,4 → 1; pérdida de Huber por elemento multiplicada por los pesos; actualizar las prioridades con los errores TD de cada minilote |
| 4 | `configs/ddqn5_per_...yaml` | La opción A con `per: true` |

**Paso 1 · `SumTree`**

| Método | Qué hace |
|---|---|
| `total()` | Suma de todas las prioridades (la raíz) |
| `update(i, p)` | Cambia la prioridad de la hoja i y actualiza las sumas hasta la raíz |
| `get(i)` | Prioridad de la hoja i |
| `find(v)` | Baja desde la raíz: si v cabe en la suma del hijo izquierdo va a la izquierda; si no, resta y va a la derecha. Devuelve la hoja cuyo intervalo contiene a v |

Traza (la de los tests): prioridades [1, 2, 3, 4] → `total()` = 10; los intervalos son [0, 1) → hoja 0, [1, 3) → hoja 1, [3, 6) → hoja 2, [6, 10) → hoja 3. Si `v` se sortea uniforme en [0, 10), cada hoja sale con probabilidad 0,1 / 0,2 / 0,3 / 0,4.

| Test | Qué comprueba |
|---|---|
| `test_total` | La suma de [1, 2, 3, 4] es 10 |
| `test_find_intervalos` | Los extremos de cada intervalo caen en la hoja correcta |
| `test_update_cambia_total` | Cambiar la hoja 1 a 0,5 deja el total en 8,5 |
| `test_capacidad_impar` | Funciona con una capacidad que no es potencia de 2 (200 000 no lo es) |
| `test_frecuencia_proporcional` | Con 100 000 sorteos, las frecuencias son 0,1 / 0,2 / 0,3 / 0,4 (±0,01) |

```powershell
pytest tests/test_sum_tree.py -v
```
→ **5 passed** en la prueba de referencia. Pendiente de escribirlo en la carpeta (todavía no están `agents/sum_tree.py` ni `tests/test_sum_tree.py`).

#### 4. Plan hasta el final de los experimentos

| Orden | Qué | Para qué |
|---|---|---|
| 1 | **PER** en los 10 niveles | Evitar el olvido; otra variante del Tema 7 |
| 2 | **Entornos en paralelo** (`num_envs` de Procgen) | Recoger experiencia más deprisa: hoy el cuello de botella es el tiempo |
| 3 | **Aumentación de datos** (*random shift* de la imagen) | Mejorar la generalización (DrQ, Kostrikov et al., 2021) |
| 4 | **Barrido del número de niveles** (10 / 50 / 200) con la brecha train–test | El experimento E1 y la figura central del paper de Procgen |
| Al final | **El mismo DQN en otros juegos** de Procgen (un modelo por juego) | Ampliación. Antes hay que revisar el wrapper: `truncated = no completado` solo es válido en maze; en otros juegos `terminated` puede significar perder |

**Decisiones**

| Decisión | Motivo |
|---|---|
| Probar primero la opción A (solo YAML) | Cero código; si funciona, nos ahorramos PER |
| Cambiar 4 parámetros a la vez en la opción A | Una sola noche de GPU; se asume que no se puede separar el efecto de cada uno |
| Dar como resultado principal el de ε = 0,05 (8 de 10), además del voraz | La voraz cae en bucles por empates de Q; es el criterio de Mnih et al. (2015), y se dice explícitamente |
| PER como siguiente mejora | Ataca el olvido (el 9) y es otra variante del temario |
| Presentar PER como mejora en entrenamiento, no en generalización | La memoria solo contiene los niveles 0–9 |
| Primero solo el laberinto; los otros juegos al final | Terminar lo obligatorio antes de ampliar |

**Problemas y soluciones**

| Problema | Causa | Solución |
|---|---|---|
| La opción A tardó 11,4 h en lugar de ~3 h | Memoria de 200 000 transiciones (~5 GB): Windows usa el disco como RAM | Volver a 100 000 o cerrar programas; los entornos en paralelo también ayudarán |
| La voraz se queda en bucle en los niveles 2, 5 y 7 | Q casi empatados en dos acciones; entrenó siempre con ε ≥ 0,12 | Evaluar también con ε = 0,05; opcional: una fase final con ε más bajo |
| Se pierde el nivel 9 | Olvido: la red compartida sobrescribe lo aprendido | PER |
| El nivel 6 nunca se resuelve | Nunca se ha llegado al queso: no hay recompensa que aprender | Solo una mejor exploración (opción C); se asume como límite |
| El comentario de `epsilon_decay_steps` en `ddqn5_impala_10niveles_explora.yaml` dice "ε ≈ 0,40 a los 100 000 pasos" | Comentario copiado del YAML anterior (allí ε_end = 0,05 y decaimiento 100 000) | Cambiarlo por "ε ≈ 0,75 a los 100 000 pasos, ≈ 0,43 a los 300 000 y ≈ 0,12 al final" |

**Siguiente paso**

1. Escribir `agents/sum_tree.py` y `tests/test_sum_tree.py` y comprobar los 5 tests; después, el paso 2 de PER (`prioritized_replay_buffer.py`).
2. Apuntar la salida de los 4 comandos de `maze_dqn_test.py` de la opción A.
3. Pendientes anteriores: `tests/test_utils.py`, `plotly` en `requirements.txt`, comentarios de los YAML y la decisión sobre el barrido de 2 hiperparámetros × 5 valores.
4. Commit:

```powershell
git status
git add configs/ddqn5_impala_10niveles_explora.yaml results/ddqn5_impala_10niveles_explora results/dqn_experiments.html docs/diario.md
git commit -m "Opción A (n=5, más exploración, memoria 200k) y plan de PER"
git push
```

---

## Semana 5

### Lunes 7 dic · Cambio de plan: PPO en lugar de PER

**Qué hemos hecho**

#### 1. Revisión del calendario

Quedan 11 días para la memoria (18 dic) y 15 para la exposición (22 dic). PER (plan del 1 dic) no se llegó a escribir en la carpeta, y faltaban dos requisitos **obligatorios** de la guía: el **barrido de 2 hiperparámetros × 5 valores** y **varias semillas**.

#### 2. ¿Funcionaría mejor PPO?

| Motivo | Detalle |
|---|---|
| Es el algoritmo del paper | Cobbe et al. (2020) usan PPO con la misma red IMPALA en todos los juegos |
| Ataca nuestros dos problemas | **Bucles de la voraz:** PPO aprende una política estocástica, sin Q empatados. **Olvido:** no hay memoria de repetición; cada lote trae episodios recientes de todos los niveles |
| Velocidad | Está pensado para muchos entornos en paralelo, y Procgen los da hechos (`num_envs`). Con DQN, 1,2 M de pasos costaban entre 3,5 y 11 h |
| Está en el temario | **Tema 7 parte 2** (gradiente de política, actor-crítico y PPO), con el código de `CategoricalPolicy`, GAE, `update`, `update_actor` y `update_critic` |
| Segundo método propio | La guía pide dos métodos propios: DQN + PPO es mejor respuesta que DQN + una variante de DQN |

**Decisiones**

| Decisión | Motivo |
|---|---|
| Dejar PER y programar PPO | Ataca los mismos problemas y además da el segundo método propio |
| No **cambiar** DQN por PPO, sino **compararlos** en los mismos experimentos (nivel 5, 10 y 200 niveles) | La comparación entre familias (basada en valor frente a actor-crítico) es un resultado en sí |
| Hacer el barrido y las semillas con PPO | Al ser unas 15 veces más rápido, caben en una noche |

**Siguiente paso:** PPO paso a paso (6.1–6.6), con la lista de archivos primero.

---

### Martes 8 dic · PPO paso a paso (6.1–6.5), el colapso y 10 niveles

**Qué hemos hecho**

#### 1. Plan de archivos

| Archivo | Qué hace | Base |
|---|---|---|
| `envs/procgen_vec_env.py` | N laberintos a la vez | `ProcgenGym3Env(num=N)` |
| `agents/ppo_agent.py` | GAE, pérdida recortada, actor, crítico y `PPOAgent` | Tema 7 parte 2, apartados 6 y 7 |
| `maze_ppo_train.py` / `maze_ppo_test.py` | Entrenar y ver jugar | `maze_dqn_train.py` / `maze_dqn_test.py` (práctica 2) |
| `configs/ppo_*.yaml` | Nivel 5, 10 y 200 niveles | Hiperparámetros del paper de Procgen |
| `tests/test_procgen_vec_env.py`, `tests/test_ppo_agent.py` | Tests | — |

**Las redes no hay que programarlas:** el actor es `ImpalaQNetwork` con 4 salidas (que pasan a ser **logits**) y el crítico es la misma red con **1 salida**, V(s). ⭐ Para el Tema 8: la misma CNN sirve para Q-valores (DQN), para la política (actor) y para el valor (crítico); solo cambia el número de salidas y cómo se interpretan.

#### 2. Paso 6.1 · `ProcgenVecEnv` y arreglo de los tests

`ProcgenGym3Env` ya es vectorizado: una llamada a `act()` mueve los N juegos dentro del motor en C++. No hace falta `gymnasium.vector`, que lanzaría N procesos de Python.

| Juegos a la vez | Pasos por segundo (solo el entorno) |
|---|---|
| 1 | ~6 500 |
| 16 | ~18 600 |
| 64 | **~30 300** |

Lo más importante es el **reinicio automático**. Cuando un juego termina, Procgen pasa solo al nivel siguiente y su fila de `obs` ya es la primera imagen del nivel nuevo. El `info` que se devuelve es del episodio jugado en ese paso (nivel y duración), para poder escribir `train.csv`. `terminated = first & prev_level_complete` (queso) y `truncated = first & ~prev_level_complete` (500 pasos).

**Problema encontrado:** al pasar `pytest` solo salían 31 tests. **`tests/test_procgen_wrapper.py` era una copia de `envs/procgen_wrapper.py`** (idénticos byte a byte, desde el 25–26 nov), así que sus 26 tests llevaban días sin ejecutarse. Se restauró, y se creó `tests/test_utils.py` (10 tests, pendiente desde el 28 nov) → **67 passed**. También se puso `plotly` en `requirements.txt`.

#### 3. Paso 6.2 · GAE

`generalized_advantage_estimation` es la función de la diapositiva "Código de GAE" con los mismos nombres. Solo cambia que `rewards`, `values` y `dones` tienen forma `(T, N)`: NumPy calcula los 64 entornos a la vez y el bucle solo recorre el tiempo hacia atrás.

A_t = δ_t + γλ·A_(t+1), con δ_t = r_(t+1) + γ·V(s_(t+1))·(1 − fin) − V(s_t)

Con el reinicio automático, `values[t+1]` puede ser de **otro laberinto**: `non_terminal = 1 − fin` corta la suma ahí y no mezcla niveles. Se trata igual el fin por queso que el fin por 500 pasos (sin *bootstrapping*), como la implementación de referencia de Procgen.

Tests con γ = 0,5, recompensas 0, 0, 10, V = 1, 2, 3 y V de corte = 4:

| Caso | Ventajas |
|---|---|
| λ = 0 (error TD) | 0 / −0,5 / 9 |
| λ = 1 (G − V) | 2 / 4 / 9 |
| Fin de episodio en t = 1 | −1 / −2 / 9 |

#### 4. Paso 6.3 · Actor, crítico, `act`, `update_actor` y `update_critic`

- `clipped_policy_loss`: ρ = exp(log π_θ − log π_antigua), recorte en [1 − ε, 1 + ε], −min(·).mean(). Se separó en una función para comprobar **los cuatro casos de la diapositiva "El mínimo, caso por caso"** (objetivos 1,2 / 0,6 / −0,8 / −1,5, con y sin gradiente).
- `CategoricalPolicy` (mismo nombre y métodos que en el Tema 7) y `ValueNetwork`.
- `act(state)`: una imagen → `sample()` (sin ε: la exploración es el sorteo). `act_batch(states)`: N imágenes → acciones, log π_antigua y V(s) para el *rollout*.
- **Dos redes y dos optimizadores**, como en las diapositivas.
- **Dos añadidos a las diapositivas** (desactivables desde el YAML): bonus de entropía (0,01, como el paper) y normalizar las ventajas de cada minilote. Además, `clip_grad_norm_(0,5)`.

#### 5. Paso 6.4 · `update` y `train`

- `update(batch)`: GAE una vez, aplanar `(T, N)` → `T·N` muestras, y K pasadas por minilotes barajados con `self.rng` (diapositiva "Código de PPO: K pasadas por minilotes"). Con 64 × 256 = 16 384 muestras, 8 minilotes y K = 3: 24 pasos de gradiente por red y lote.
- `train(total_steps)`: *rollout* de 256 pasos en los 64 entornos (① `act_batch` ② `env.step` ③ guardar, con `log_probs` y `values`), `last_value` del crítico en el estado de corte, `update` y descartar el lote. `total_steps` cuenta los pasos de **todos** los entornos, como los 25 M del paper.
- `results` tiene las mismas filas que DQN (más `env` y `level_seed`) y `updates` guarda una fila por actualización: pérdidas, **entropía** y pasos/s.

**Prueba de que PPO aprende** (`test_train_aprende_el_bandido`): un entorno de juguete de un paso donde solo la acción 2 da recompensa. Empieza acertando ~25 % y tras 15 actualizaciones elige la 2 con probabilidad > 0,5 (con 4 semillas, 100 % de aciertos en todas). Es el equivalente a "comprobar la hipótesis antes de cambiar nada" que hicimos con la red IMPALA.

#### 6. Paso 6.5 · `test`, `save_model`/`read_model`, scripts y YAML del nivel 5

- `test` es una copia de `DQNAgent.test`, en **un** `ProcgenEnv` (se puede abrir la ventana). Hay dos formas de evaluar: `sample` (sortear con π, la política de PPO) y `greedy` (la acción más probable). Equivalen a ε = 0,05 y voraz en DQN.
- `maze_ppo_train.py` es `maze_dqn_train.py` con `ProcgenVecEnv`, `updates.csv` y `eval.policies`.
- Prueba corta en su GPU: **1 698 pasos/s** (DQN: ~120).

`pytest`: **87 passed**.

#### 7. Punto de control (nivel 5): **aprende, pero colapsa al final**

`results/ppo_nivel5/20261208-191144/` (commit base `814e77b4`, 698 s). Evaluación del modelo final: **0 %** en el nivel 5. Pero las curvas de `train.csv` y `updates.csv` muestran otra cosa:

| Actualizaciones (pasos) | Éxito en entrenamiento | Pasos por episodio | Entropía |
|---|---|---|---|
| 1–20 (hasta 330k) | 10–30 % (azar) | ~460 | 1,38 → 1,30 |
| 21–40 (330k–660k) | → 80–100 % | 220 → 50 | 1,30 → 0,83 |
| **45–58 (740k–950k)** | **100 %** | **20** | 0,08 → 0,00 |
| **59–61 (final)** | **0 %** | **500** | ~0,01; pérdida del crítico 2,2 |

Es el **colapso del rendimiento** de la diapositiva "El problema: los datos solo sirven una vez" del Tema 7.

**Hipótesis:** con un solo nivel resuelto siempre en 20 pasos, la entropía cae a 0 y todas las ventajas son casi iguales (ruido alrededor de 0). **Normalizar las ventajas** divide ese ruido por una desviación diminuta y lo convierte en ±1: la política se empuja al azar. Sin entropía no hay exploración para corregirlo, y un cambio en una casilla mete al ratón en un bucle del que no sale.

#### 8. Comprobar la hipótesis: un solo cambio, `normalize_advantages: false`

`configs/ppo_nivel5_sin_norm.yaml` → `results/ppo_nivel5_sin_norm/20261208-210017/` (542 s, 2 057 pasos/s):

| Pasos (miles) | 0 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 |
|---|---|---|---|---|---|---|---|---|---|---|
| Éxito, con normalización | 0,18 | 0,10 | 0,26 | 0,78 | 1,00 | 0,91 | 1,00 | 1,00 | 1,00 | 0,97 → **colapso** |
| Entropía, con normalización | 1,33 | 1,28 | 1,29 | 1,31 | 0,99 | 1,23 | 1,00 | 0,16 | **0,00** | 0,05 |
| **Éxito, sin normalización** | 0,18 | 0,16 | 0,63 | **1,00** | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 | **1,00** |
| **Entropía, sin normalización** | 1,35 | 1,32 | 1,32 | 1,02 | 1,16 | 1,12 | 0,95 | 0,96 | 1,27 | **1,02** |

| Evaluación, nivel 5 (10 episodios) | DQN · IMPALA | PPO con normalización | **PPO sin normalización** |
|---|---|---|---|
| Voraz / más probable | 100 % · 20 pasos | 0 % | **100 % · 20 pasos** |
| Con azar (sortear) | — | 0 % | **100 % · 40 pasos** |
| Niveles nuevos (sortear / más probable) | 0 % | 10 % / 10 % | 30 % / 20 % |

**Hipótesis confirmada.** Sin normalizar, aprende antes (100 % desde 300 000 pasos) y se mantiene; la entropía se queda en ~1 y la pérdida del crítico acaba en 0,03. Cuando todo sale bien las ventajas son ~0 y la política deja de moverse. A partir de aquí todos los YAML de PPO llevan `normalize_advantages: false`.

#### 9. 10 niveles: **9 de 10 niveles al 100 %**

`results/ppo_10niveles/20261208-211922/` (5 M de pasos, 49 609 episodios, 3 252 s ≈ 54 min, 1 640 pasos/s).

| Nivel | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | **Total** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DQN · 1,2 M (voraz) | ✅ | ❌ | ✅ | ✅ | ❌ | ✅ | ❌ | ❌ | ✅ | ✅ | 6/10 |
| DQN · opción A (ε = 0,05) | ✅ | ✅ | ✅ | ✅ | ✅ | 82 % | ❌ | ✅ | ✅ | ❌ | 8/10 |
| **PPO (más probable)** | ✅ 1 | ✅ 23 | ✅ 3 | ✅ 16 | ✅ 22 | ✅ 20 | ❌ | ✅ 27 | ✅ 21 | ✅ 18 | **9/10** |
| **PPO (sortear)** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ | ✅ | **9/10** |

(En PPO, el número es la mediana de pasos con la acción más probable: prácticamente el camino más corto.)

| | DQN, el mejor (opción A) | **PPO** |
|---|---|---|
| Niveles vistos (voraz / con azar) | 48 % / 74 % | **92 % / 92 %** |
| Niveles nuevos (voraz / con azar) | 5 % / 20 % | 6 % / **34 %** |
| Tiempo | 11 h 22 min | **54 min** |

Curva (bloques de 500 000 pasos): éxito 0,48 → 0,85 → **0,90** estable desde ~1 M; entropía ~1,26 todo el entrenamiento.

**Qué está pasando**

1. **No olvida:** llega a 9/10 hacia el primer millón y se queda ahí. Cada lote trae episodios de los 10 laberintos, no una memoria llena de los fáciles.
2. **No hay bucles:** la acción más probable resuelve lo mismo que sortear (a DQN le fallaban el 2, el 5 y el 7).
3. **Saca el 1, el 4 y el 7** gracias a que la entropía se mantiene alta: sigue explorando.
4. **El nivel 6, 0 de 1 213 episodios.** Tampoco lo resolvieron nunca el aleatorio ni ningún DQN. Pendiente mirarlo con `probar_entorno`.
5. **En niveles nuevos**, sortear (34 %) es mucho mejor que la acción más probable (6 %): con 10 niveles la red se ha aprendido esos caminos, y en un laberinto nuevo lo que ayuda es el azar de la propia política.

**Decisiones**

| Decisión | Motivo |
|---|---|
| Reutilizar `ImpalaQNetwork` para el actor y el crítico | La diapositiva dice que la red de política es "un clasificador" y la de valor "una regresión": misma arquitectura, otras salidas |
| Dos redes y dos optimizadores (no un tronco compartido) | Fidelidad a las diapositivas. Un tronco compartido sería más rápido |
| Hiperparámetros del paper de Procgen (64 entornos, 256 pasos, K = 3, 8 minilotes, γ = 0,999, λ = 0,95, lr = 5e-4, ε = 0,2, entropía 0,01) | Las diapositivas dan K = 10 y minilotes de 64, pero son para el péndulo |
| Evaluar en un solo `ProcgenEnv`, sorteando y con la acción más probable | Misma evaluación que DQN, y se puede ver jugar en la ventana |
| Mismo punto de control que DQN (nivel 5) antes de 10 y 200 niveles | Comprobar que funciona antes de gastar horas |
| Cambiar **una sola cosa** tras el colapso | Para poder atribuir el arreglo a la normalización |
| `normalize_advantages: false` en todos los YAML de PPO | Con un solo nivel provocaba el colapso |

**Problemas y soluciones**

| Problema | Causa | Solución |
|---|---|---|
| `pytest` recogía 31 tests en lugar de 67 | `tests/test_procgen_wrapper.py` era una copia del wrapper; faltaba `tests/test_utils.py` | Restaurar y crear los dos archivos |
| 14 tests en lugar de 15 en el paso 6.3 | Al copiar se cortó el final de `tests/test_ppo_agent.py` | Claude escribió el archivo completo |
| `maze_ppo_train.py`, `maze_ppo_test.py` y los YAML ya existían | Estaban creados pero **vacíos** (0 bytes) | Se rellenaron; no se perdió nada |
| PPO colapsa al final en el nivel 5 (evaluación 0 %) | Normalizar ventajas casi constantes amplifica ruido con entropía ≈ 0 | `normalize_advantages: false` |
| El nivel 6 nunca se resuelve | Ni el aleatorio ni ningún agente ha llegado al queso: no hay recompensa que aprender | Pendiente de mirar el laberinto |

---

### Miércoles 9 dic · 200 niveles: PPO aprende los 200, pero generaliza poco

**Qué hemos hecho**

#### 1. Resultado con 200 niveles

`configs/ppo_200niveles.yaml` → `results/ppo_200niveles/20261209-052440/` (25 M de pasos como el paper, 651 763 episodios, 16 407 s ≈ 4 h 33 min, ~1 535 pasos/s).

| | Aleatorio | DQN · 200 niveles | **PPO · 200 niveles** |
|---|---|---|---|
| Niveles vistos (voraz o más probable / con azar) | 54 % | 29 % | **97 % / 97 %** |
| Niveles nuevos, con azar (sortear) | 57 % | — | **64 %** |
| Niveles nuevos, voraz o más probable | 57 % | 19 % | 33 % |
| Pasos en los éxitos (vistos) | ~290 | 2,6 | **13 / 22** |

Curva (bloques de 2,5 M de pasos):

| Pasos (M) | 0 | 2,5 | 5 | 7,5 | 10 | 12,5–25 |
|---|---|---|---|---|---|---|
| Éxito en entrenamiento | 0,59 | 0,75 | 0,91 | 0,97 | 0,98 | **0,99** |
| Pasos por episodio | 259 | 173 | 74 | 39 | 32 | 26–29 |
| Entropía | 1,35 | 1,28 | 1,21 | 1,10 | 1,04 | ~1,0 |

**Qué está pasando**

1. **Aprende los 200 laberintos**, donde DQN se quedaba por debajo del azar. En los últimos 2,5 M, 161 de 200 niveles están al 100 % y solo dos (el 50 y el 129) no se resuelven nunca; son justo los fallos de la evaluación. No colapsa.
2. **En niveles nuevos, sorteando, 64 %:** unos 7 puntos por encima del aleatorio. Generaliza algo, pero poco. Cuando acierta tarda ~91 pasos (22 en los vistos): explora, no va directo.
3. **Con la acción más probable, 33 %:** solo acierta con el queso a 3–4 pasos; en el resto entra en bucle. La red ha aprendido sobre todo **estos 200 caminos**.

#### 2. La brecha entre niveles vistos y nuevos (experimento E1)

| Niveles de entrenamiento | Vistos (sortear) | Nuevos (sortear) | Brecha |
|---|---|---|---|
| 1 (el 5) | 100 % | 30 % (10 episodios) | 70 pp |
| 10 | 92 % | 34 % | 58 pp |
| 200 | 97 % | 64 % | **33 pp** |

Con más niveles, la brecha se reduce: es el resultado central de Cobbe et al. (2020). Con 200 niveles PPO todavía memoriza más de lo que generaliza. Para que la fila del nivel 5 sea comparable, hay que repetir su evaluación con 100 episodios.

#### 3. Ver jugar al modelo de 200 niveles

```powershell
python maze_ppo_test.py --experimento ppo_200niveles --episodios 5
python maze_ppo_test.py --experimento ppo_200niveles --niveles test --episodios 5
python maze_ppo_test.py --experimento ppo_200niveles --niveles test --episodios 5 --greedy
python maze_ppo_test.py --experimento ppo_200niveles --niveles test --episodios 100 --sin-ventana
python maze_ppo_test.py --experimento ppo_200niveles --niveles test --episodios 100 --sin-ventana --greedy
```

Por qué: el primero, que va directo en los niveles vistos; el segundo y el tercero, la diferencia en laberintos nuevos entre sortear (explora) y la acción más probable (bucles); los dos últimos confirman el ~64 % y el ~33 % sin ventana.

#### 4. Dónde se guarda la configuración

- `configs/*.yaml`: la configuración de partida.
- `results/<experimento>/<fecha-hora>/config.json`: la de cada ejecución, con fecha, commit de git, versiones, GPU y comando.

Se suben a GitHub todos los `.yaml`, `config.json`, `summary.json` y `.csv` (el `train.csv` de 200 niveles pesa 22,5 MB; el límite es 100 MB). Los `.pt` no se suben (`.gitignore`). `git status`: *working tree clean*, todo subido.

**Decisiones**

| Decisión | Motivo |
|---|---|
| 25 M de pasos en 200 niveles | El protocolo del paper; a ~1 500 pasos/s cabe en una noche |
| Presentar la brecha con 1, 10 y 200 niveles | Es la figura central del paper y la tenemos sin experimentos extra |
| Dar como resultado en niveles nuevos el de sortear | Es la política que aprende PPO; se dice también el de la acción más probable |

**Problemas y soluciones**

| Problema | Causa | Solución |
|---|---|---|
| En la consola salieron dos líneas de progreso pegadas | La línea con `\r` se sobrescribe y a veces queda texto de la anterior | Solo estético; los CSV están bien |
| Los runs de PPO llevan el commit `814e77b4` | El código de PPO se commiteó después de lanzarlos | Ya está todo subido; apuntado aquí |

**Siguiente paso**

1. **Barrido de 2 × 5** (obligatorio): `maze_ppo_sweep.py` con PPO en 10 niveles, `learning_rate` × `entropy_coef`, ~1,5 M pasos por combinación (una noche).
2. **Semillas 1 y 2** de PPO en 10 niveles; en 200 niveles si da tiempo.
3. **Gráfica:** `plot_results_html.py` con DQN y PPO, y la figura de la brecha.
4. Repetir la evaluación del nivel 5 con 100 episodios y mirar el nivel 6.
5. Memoria (6 páginas) y exposición.

---

### Miércoles 9 dic (tarde) · Preparar el barrido de 2 × 5

**Qué hemos hecho**

#### 1. Propuesta de barrido

Se hace como `taxi_q_learning_train_opt.py` de la práctica 1 (allí α × γ con 10 × 10 valores y un mapa de calor): una **rejilla completa** de dos hiperparámetros, en la que cada combinación se entrena desde cero.

| Hiperparámetro | Valores | Por qué |
|---|---|---|
| `learning_rate` | 1e-4 · 2,5e-4 · **5e-4** · 1e-3 · 2e-3 | El más importante en cualquier método de gradiente; escala logarítmica alrededor del valor del paper |
| `entropy_coef` | 0 · 0,001 · **0,01** · 0,03 · 0,1 | Controla la exploración, el tema central del proyecto (ε de DQN, nivel 6, colapso con entropía 0). Con 0 no hay bonus, como en las diapositivas |

En negrita, los valores que usábamos: nuestra configuración queda en el centro de la rejilla. Condiciones: los 10 niveles, 1,5 M de pasos por combinación (con la configuración base ya estaba en ~85–90 % hacia el primer millón), semilla 0 en todas y evaluación de 100 episodios sorteando. 25 combinaciones × ~17 min ≈ 7 h. Dos mapas de calor: **éxito en la evaluación** (quién aprende) y **éxito medio durante el entrenamiento** (quién aprende antes).

#### 2. `maze_ppo_sweep.py` y `configs/ppo_barrido.yaml`

Doble bucle sobre la rejilla con un `PPOAgent` **nuevo** en cada combinación, como en la práctica ("restart the object so that the Q table and results are reset"). Una fila por combinación en `sweep.csv`, las curvas en `curves.csv` y los mapas en `barrido.html`. Cosas que la práctica no tiene:

- **`--continuar`**: si se corta, salta las combinaciones que ya están en `sweep.csv`. Así un corte no hace perder 7 horas.
- **Liberar la GPU** entre combinaciones (`del agent`, `torch.cuda.empty_cache()`).
- **`--solo-grafica`**, para rehacer los mapas.

#### 3. Prueba corta (`--steps 16384`)

Con una sola actualización por combinación los mapas salen con 26–41 % en la evaluación (la política sigue casi aleatoria: entropía 1,383 de un máximo de 1,386) y **100 % en el entrenamiento en todas**. Lo segundo **no es un error**: en una actualización cada entorno da 256 pasos y un episodio solo acaba sin queso a los 500, así que los únicos episodios que terminan son los que encuentran el queso pronto. Con 1,5 M de pasos no pasa. La prueba sirvió para confirmar que el doble bucle, la evaluación, los CSV y los mapas funcionan en la GPU.

#### 4. Idea para después: penalizar los pasos

Adri propone penalizar que haga más pasos de los necesarios. Es factible (restar una cantidad en cada paso), pero lo esperable es que **cambie poco**: con γ < 1 el queso cerca ya vale más que el queso lejos, así que la política óptima (el camino más corto) es la misma. Solo cambia cómo se aprende. Donde se dan vueltas es en los laberintos nuevos, y ahí el problema es que no sabe dónde está el queso: para eso haría falta una recompensa según la distancia (*potential-based shaping*, Ng et al., 1999), que necesita la posición del queso. Encaja con el temario: el Tema 7 parte 3 es "comparación de familias y diseño de recompensas".

**Decisiones**

| Decisión | Motivo |
|---|---|
| `learning_rate` × `entropy_coef` | La tasa es lo más importante y la entropía es lo que hemos visto que manda en la exploración |
| Rejilla completa 5 × 5 y no dos barridos de 5 | Da mapas de calor que muestran la interacción entre los dos |
| Una semilla en el barrido; las semillas, solo con la mejor | Por tiempo |
| Penalización por paso después del barrido | El barrido es obligatorio |

---

### Jueves 10 dic · Resultado del barrido, mejor configuración con 3 semillas, penalización y niveles ilimitados

**Qué hemos hecho**

#### 1. Barrido completo: `results/ppo_barrido/20261209-185644/`

(La carpeta `20261209-173900` es la prueba corta.)

**Éxito en la evaluación** (100 episodios en los 10 niveles, sorteando):

| `learning_rate` \ `entropy_coef` | 0 | 0,001 | 0,01 | 0,03 | 0,1 |
|---|---|---|---|---|---|
| 2e-3 | 34 % | 75 % | 81 % | 89 % | 45 % |
| 1e-3 | 83 % | 83 % | **92 %** | **92 %** | 65 % |
| 5e-4 (paper) | 32 % | 83 % | 83 % | 84 % | 91 % |
| 2,5e-4 | 63 % | 83 % | **92 %** | **92 %** | 86 % |
| 1e-4 | 45 % | 50 % | 71 % | 62 % | 89 % |

**Éxito medio durante el entrenamiento** (quién aprende antes):

| `learning_rate` \ `entropy_coef` | 0 | 0,001 | 0,01 | 0,03 | 0,1 |
|---|---|---|---|---|---|
| 2e-3 | 63 % | 64 % | 68 % | 59 % | 36 % |
| 1e-3 | 66 % | 65 % | **82 %** | **83 %** | 69 % |
| 5e-4 | 57 % | 69 % | 74 % | 78 % | 75 % |
| 2,5e-4 | 47 % | 67 % | 78 % | 74 % | 73 % |
| 1e-4 | 34 % | 36 % | 42 % | 45 % | 54 % |

**Qué está pasando**

1. **Sin entropía, aprende y luego colapsa.** Con lr 5e-4 y 2e-3 acaba en 32–34 % (el azar). Las curvas suben al 73–82 % a mitad del entrenamiento y después caen al 25–44 %, con la entropía volviendo a subir. Es el mismo colapso del nivel 5: **el bonus de entropía, que no está en las diapositivas, es necesario.**
2. **Demasiada entropía con lr alta no aprende.** lr 2e-3 con entropía 0,1 → 45 %, con entropía final 1,38 = el máximo: la política se queda uniforme y el bonus pesa más que la ventaja.
3. **Con lr baja, aprende despacio** (1e-4: 34–54 % de éxito medio). Ahí la entropía alta compensa (89 % con 0,1).
4. **Techo del 92 %** en cuatro combinaciones: 9 de 10 (el nivel 6).
5. **Más entropía, caminos más largos al sortear:** ~20 pasos con entropía ≤ 0,01; 90–220 con 0,1.

La zona buena es **una diagonal**: con más tasa de aprendizaje, algo de entropía (0,01–0,03); con menos, se tolera más. En los extremos, o colapsa o no se decide.

**Mejor configuración: lr = 1e-3 y entropía = 0,01** (92 %, 82 %, 19 pasos). Llega al techo, aprende de las más rápidas y va por el camino más corto, y solo cambia la tasa respecto al paper.

#### 2. Mejor configuración con 3 semillas: `results/ppo_10niveles_mejor/20261210-181947/`

`configs/ppo_10niveles_mejor.yaml` = `ppo_10niveles.yaml` con `learning_rate: 0.001` y `seeds: [0, 1, 2]` (9 829 s).

| Semilla | Vistos, sortear | Vistos, más probable | Nuevos, sortear | Nuevos, más probable |
|---|---|---|---|---|
| 0 | **100 %** (10/10) | **100 %** | 42 % | 9 % |
| 1 | **100 %** (10/10) | **100 %** | 46 % | 11 % |
| 2 | 90 % (falla el 6; el 7 al 70 %) | 37 % (solo 0, 2 y 5) | 32 % | 4 % |
| **Media ± desv.** | **96,7 % ± 4,7** | 79 % ± 29,7 | **40 % ± 5,9** | 8 % ± 2,9 |

**Dos semillas resuelven los 10 niveles, incluido el nivel 6**, que no había resuelto nadie (ni el aleatorio, ni DQN, ni PPO con la configuración del paper). La semilla 2 tuvo un **bajón parcial** hacia los 3 M de pasos (del 90 % al 76 %, con la entropía subiendo de 1,06 a 1,27): sorteando se recupera, pero la política más probable se queda con bucles. Es el precio de una tasa de aprendizaje alta: aprende más y más rápido, pero es algo menos estable.

Con esto ya están **todos los requisitos obligatorios de la guía** (barrido de 2 × 5 y varias semillas incluidos).

Para verlo se añadió **`--semilla`** a `maze_ppo_test.py` (antes siempre cargaba `ppo_seed0.pt`):

```powershell
python maze_ppo_test.py --experimento ppo_10niveles_mejor --greedy --episodios 10
python maze_ppo_test.py --experimento ppo_10niveles_mejor --semilla 2 --greedy --episodios 5
```

#### 3. Penalización por paso: código

- `ProcgenVecEnv(..., step_penalty=0.0)`: una línea en `step`, `rewards = rewards - self.step_penalty`. Un valor negativo da error.
- `maze_ppo_train.py` la lee de **`train.step_penalty`** (por defecto 0). Va en `train` y no en `env` **a propósito**: la evaluación sigue en `ProcgenEnv` con las recompensas originales, así que el éxito y los pasos se comparan directamente con todo lo anterior. Cambia **cómo aprende**, no **cómo se mide**.
- `configs/ppo_10niveles_penalizacion.yaml` = `ppo_10niveles_mejor.yaml` + `step_penalty: 0.01` (queso en 20 pasos → 9,8; 500 pasos sin queso → −5).
- 2 tests nuevos → `pytest`: **89 passed**.

#### 4. ¿Ajuste fino a 200 niveles desde el modelo de 10? → mejor niveles ilimitados

Adri propone seguir entrenando el modelo de 10 niveles con 200 (*fine-tuning*, un currículo). Es factible, pero:

- con 200 niveles desde cero **ya resuelve el 97 % de sus 200 laberintos**: lo que flojea es el **64 % en laberintos nuevos**;
- partir de una red ya entrenada tiende a **generalizar peor** que entrenar desde cero (Igl et al., 2021, lo estudian en Procgen).

Lo que más ayuda a generalizar, según el paper, es entrenar con **más niveles**. Así que se preparó **`configs/ppo_ilimitados.yaml`**: `ppo_200niveles.yaml` con `num_levels: 0` (cada episodio es un laberinto nuevo; las semillas de nivel van hasta ~2 000 millones). Se deja lr = 5e-4 para compararlo limpiamente con el de 200 niveles, y la misma evaluación (niveles 0–199 y laberintos cualesquiera). Expectativa: ~70–90 % en cualquier laberinto, no 100 %.

**Decisiones**

| Decisión | Motivo |
|---|---|
| Mejor configuración lr = 1e-3, entropía = 0,01 | Techo del barrido, aprende rápido y por el camino más corto |
| Repetir también la semilla 0 en `ppo_10niveles_mejor` | Que las 3 semillas tengan exactamente la misma configuración |
| Penalización solo al entrenar | Las métricas siguen siendo comparables |
| Niveles ilimitados antes que el ajuste fino | Es lo que más mejora la generalización y completa la figura de la brecha |
| lr 5e-4 en ilimitados | Un solo cambio respecto al de 200 niveles |

**Problemas y soluciones**

| Problema | Causa | Solución |
|---|---|---|
| Combinaciones del barrido de **1 h 45 min** en lugar de ~16 min (toda la fila de lr 5e-4) | El portátil iba lento esa mañana (energía, temperatura o terminal sin el `.venv`) | Comprobar enchufado, modo Rendimiento/Turbo y `torch.cuda.is_available()`. No afecta a los resultados |
| Hubo que parar el barrido por la noche | — | `--continuar results\ppo_barrido\20261209-185644` |
| `maze_ppo_test.py` solo cargaba el modelo de la semilla 0 | No tenía opción | `--semilla` |

---

### Viernes 11 dic · Resultado de la penalización y de los niveles ilimitados

**Qué hemos hecho**

#### 1. Penalización por paso: `results/ppo_10niveles_penalizacion/20261210-211922/`

El entrenamiento se cerró por la noche: **las semillas 0 y 1 están completas** (modelo y evaluación) y la 2 se perdió, así que no hay `summary.json`. Como son **las mismas semillas** que en `ppo_10niveles_mejor`, la comparación es directa:

| Semillas 0 y 1 | Sin penalización | **Con penalización (0,01)** |
|---|---|---|
| Niveles vistos, sortear | 100 % / 100 % (10/10) | 92 % / 93 % (**9/10**, nunca el 6) |
| Niveles vistos, más probable | 100 % / 100 % | 92 % / 93 % (sin bucles en los 9) |
| **Pasos hasta el queso, sortear** | 37,5 / 37,5 | **21 / 17** |
| Pasos hasta el queso, más probable | 19 / 18 | 17 / 16 |
| **Laberintos nuevos, sortear** | 42 % / 46 % | **33 % / 23 %** |
| Laberintos nuevos, más probable | 9 % / 11 % | 9 % / 10 % |

Curva: con penalización se queda en el **90 % desde el primer millón de pasos** (sin penalización llegaba al 100 % hacia los 4 M); la entropía es parecida (~1,1).

**Qué está pasando**

1. **Cumple lo que buscábamos:** sorteando va al queso **en casi la mitad de pasos** (de ~37 a ~19). En los laberintos nuevos también da menos rodeos cuando acierta (59–77 pasos frente a 70–101).
2. **Pero explora menos:** **pierde el nivel 6** y acierta menos en laberintos nuevos (28 % de media frente a 44 %). Al castigar cada paso deja de compensar recorrer el laberinto buscando caminos largos, que es justo lo que hace falta para el nivel 6 o para un laberinto desconocido.
3. Confirma lo razonado: la penalización **no cambia la política óptima** (γ ya prefería el camino corto), pero **sí cambia cómo se aprende**: gana eficiencia y pierde exploración. Es el mismo compromiso entre explorar y explotar que con ε en DQN y con la entropía en el barrido.

#### 2. Niveles ilimitados: `results/ppo_ilimitados/20261211-063704/`

25 M de pasos, 121 679 episodios (todos en laberintos distintos), 13 h 34 min.

| | Entrenado con 200 niveles | **Entrenado con ilimitados** |
|---|---|---|
| Niveles 0–199 (sortear) | 97 % (memorizados) | **81 %** (para este son nuevos) |
| **Laberintos cualesquiera (sortear)** | 64 % | **86 %** |
| Laberintos cualesquiera (más probable) | 33 % | 51 % |
| Pasos hasta el queso en nuevos (sortear) | ~91 | **~47** |

Curva (bloques de 2,5 M de pasos):

| Pasos (M) | 0 | 2,5 | 5 | 7,5 | 10 | 12,5 | 15 | 17,5 | 20 | 22,5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Éxito | 0,61 | 0,61 | 0,63 | 0,62 | 0,64 | 0,66 | 0,70 | 0,74 | 0,79 | **0,82** |
| Pasos por episodio | 261 | 252 | 248 | 253 | 244 | 234 | 211 | 181 | 149 | 131 |
| Entropía | 1,34 | 1,31 | 1,31 | 1,31 | 1,32 | 1,30 | 1,25 | 1,23 | 1,20 | 1,18 |

**Qué está pasando**

1. **Es el agente que mejor generaliza: 86 % en laberintos que no ha visto nunca.** No puede memorizar caminos, así que aprende a resolver laberintos en general.
2. **Durante ~12 M de pasos parece que no aprende** (~60 %, el azar). A partir de ahí sube, y **al final sigue subiendo** (0,82): **no ha convergido en 25 M**; con más pasos seguramente mejoraría.
3. **Con la acción más probable, 51 %:** solo acierta con el queso a 4–6 pasos. Sorteando va bastante directo (~47 pasos, la mitad que el de 200 niveles).

#### 3. La brecha entre niveles vistos y nuevos, completa (experimento E1)

| Niveles de entrenamiento | Vistos (sortear) | Nuevos (sortear) | Brecha |
|---|---|---|---|
| 1 (el 5) | 100 % | 30 % (10 episodios) | 70 pp |
| 10 | 96,7 % ± 4,7 (3 semillas) | 40 % ± 5,9 | ~57 pp |
| 200 | 97 % | 64 % | 33 pp |
| **Ilimitados** | 81–86 % | **86 %** | **~0** |

Es el resultado central de Cobbe et al. (2020): con pocos niveles el agente memoriza; con más, la brecha se cierra y el éxito en laberintos nuevos sube.

**Decisiones**

| Decisión | Motivo |
|---|---|
| Analizar la penalización con 2 semillas | Son las mismas semillas que sin penalización y la tendencia es clara; la semilla 2 queda opcional |
| Dar por cerrados los experimentos | Están todos los requisitos y material de sobra para 6 páginas |

**Problemas y soluciones**

| Problema | Causa | Solución |
|---|---|---|
| El entrenamiento con penalización se cerró por la noche | `maze_ppo_train.py` no continúa, pero guarda cada semilla al terminarla | Se conservan las semillas 0 y 1; la 2, con un YAML `seeds: [2]` si da tiempo |
| Ilimitados tardó 13,5 h en lugar de ~4,5 h | La velocidad bajó de ~1 500 a ~400–500 pasos/s desde los 7,5 M (de día: energía o temperatura) | Lanzar los largos de noche, enchufado y en modo Rendimiento |

**Siguiente paso**

1. Gráficas para la memoria: brecha (1 / 10 / 200 / ilimitados), barrido, DQN frente a PPO en 10 niveles, colapso con y sin normalizar, y penalización.
2. Opcional: semilla 2 de la penalización (~1 h).
3. **Memoria** (6 páginas en LaTeX, con la declaración de uso de IA), README y repositorio público.
4. Exposición: diapositivas y vídeo o GIF del agente (el nivel 6 resuelto y el de ilimitados en laberintos nuevos).

---

## Chuleta de comandos

Todos se ejecutan desde la raíz del proyecto (`C:\proyectos\proyecto-rl-procgen`) con el `.venv` activado.

### Entorno y tests

| Comando | Qué hace | Por qué |
|---|---|---|
| `.venv\Scripts\activate` | Activa el entorno de Python 3.10 | Procgen solo funciona con Python ≤ 3.10 |
| `pip install -r requirements.txt` | Instala las versiones fijadas | Que los resultados se puedan reproducir |
| `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128` | PyTorch con CUDA 12.8 | La RTX 5080 necesita CUDA ≥ 12.8 |
| `pytest` | Ejecuta todos los tests (`tests/`): **89** al 11 dic | Comprobar que nada se ha roto antes de entrenar |
| `pytest tests/test_ppo_agent.py -v` | Los 20 tests de PPO | Comprobar cada paso de PPO |
| `python -m scripts.probar_entorno --ver` | 5 episodios al azar en una ventana | Ver el entorno antes de programar nada |
| `python -m scripts.probar_entorno --ver --num-levels 1 --start-level 7 --episodios 3` | Un nivel concreto | Elegir el nivel del punto de control |
| `python -m scripts.probar_entorno --juego heist --ver` | Otro juego de Procgen | Ver los juegos de la posible ampliación |
| `python -m scripts.probar_entorno` | Sin ventana: guarda un GIF en `results/gifs/` | Para la memoria y la exposición |
| `python -m scripts.medir_velocidad` (`--buffer 50000`, `--double`) | Cronometra entorno, `act`, `sample`, `update` y el bucle real | Saber dónde se va el tiempo del entrenamiento |

Teclas de la ventana: **P** pausa, **S** paso a paso, **F** rápido, **O** oculta la ayuda.

### Experimentos

| Comando | Qué hace | Por qué |
|---|---|---|
| `python maze_random_test.py` | Baseline aleatorio (5 semillas × 100 episodios) | La referencia que debe superar DQN |
| `python maze_dqn_train.py --config <yaml> --steps 3000` | Entrenamiento corto | Comprobar el YAML y las carpetas antes de un entrenamiento largo |
| `python maze_dqn_train.py --config configs/dqn_maze.yaml` | DQN, red de Atari, nivel 5 | Comparación: no aprende |
| `python maze_dqn_train.py --config configs/dqn_maze_impala.yaml` | DQN, red IMPALA, nivel 5 | Punto de control: aprende |
| `python maze_dqn_train.py --config configs/dqn_maze_impala_200.yaml` | DQN, 200 niveles, 1 M de pasos | Generalización (protocolo del paper) |
| `python maze_dqn_train.py --config configs/dqn_impala_10niveles.yaml` | DQN, 10 niveles | Comparar con Double + multi-step |
| `python maze_dqn_train.py --config configs/ddqn3_impala_10niveles.yaml` | Double DQN + multi-step, 10 niveles | Comprobar si las mejoras funcionan |
| `python maze_dqn_train.py --config configs/ddqn3_impala_10niveles_1200k.yaml` | Lo mismo con 1,2 M de pasos (~3,5 h) | Ver si con más pasos domina los 10 niveles (no: se estanca) |
| `python maze_dqn_train.py --config configs/ddqn5_impala_10niveles_explora.yaml` | Opción A: n = 5, ε final 0,1, memoria 200 000 (~11 h) | Más exploración para los niveles difíciles |
| `python maze_ppo_train.py --config configs/ppo_nivel5.yaml --steps 50000` | PPO, prueba corta (3 actualizaciones) | Ver los pasos/s antes de un entrenamiento largo |
| `python maze_ppo_train.py --config configs/ppo_nivel5.yaml` | PPO normalizando ventajas, nivel 5 (~12 min) | Punto de control: aprende pero colapsa al final |
| `python maze_ppo_train.py --config configs/ppo_nivel5_sin_norm.yaml` | PPO sin normalizar, nivel 5 (~9 min) | Comprobar la causa del colapso: aprende y se mantiene |
| `python maze_ppo_train.py --config configs/ppo_10niveles.yaml` | PPO, 10 niveles, 5 M pasos (~55 min) | Comparar con los DQN de 10 niveles: 9 de 10 |
| `python maze_ppo_train.py --config configs/ppo_200niveles.yaml` | PPO, 200 niveles, 25 M pasos (~4,5 h) | Generalización (protocolo del paper) |
| `python maze_ppo_sweep.py --steps 16384` | Prueba corta del barrido (1 actualización por combinación) | Ver que todo funciona antes de 7 h |
| `python maze_ppo_sweep.py` | Barrido 5 × 5 lr × entropía en 10 niveles (~7 h) | Requisito de la guía: 2 hiperparámetros × 5 valores |
| `python maze_ppo_sweep.py --continuar results\ppo_barrido\<fecha-hora>` | Continuar un barrido cortado | No perder las combinaciones hechas |
| `python maze_ppo_sweep.py --solo-grafica results\ppo_barrido\<fecha-hora>` | Rehacer `barrido.html` | — |
| `python maze_ppo_train.py --config configs/ppo_10niveles_mejor.yaml` | Mejor configuración, 3 semillas (~3 h) | Requisito de la guía: varias semillas |
| `python maze_ppo_train.py --config configs/ppo_10niveles_penalizacion.yaml` | Con penalización por paso, 3 semillas (~3 h) | Diseño de recompensas |
| `python maze_ppo_train.py --config configs/ppo_ilimitados.yaml` | Niveles ilimitados, 25 M pasos (~4,5 h; 13,5 h si va lento) | Generalización sin nada que memorizar |
| Ctrl + C | Para un entrenamiento en marcha | Si se ha lanzado por error; después, borrar su carpeta vacía con `Remove-Item -Recurse` |
| `comando1; comando2` | Encadena dos entrenamientos | Dejarlos solos (portátil enchufado y sin suspensión) |

### Ver y analizar resultados

| Comando | Qué hace | Por qué |
|---|---|---|
| `python maze_dqn_test.py` | El último modelo de IMPALA juega su nivel en una ventana | Ver que ha aprendido |
| `python maze_dqn_test.py --niveles test --fps 30` | Juega en laberintos nuevos | Ver el sobreajuste |
| `python maze_dqn_test.py --run results\<exp>\<fecha-hora>` | Elegir otra ejecución | Comparar modelos |
| `python maze_dqn_test.py --experimento <exp> --sin-ventana --episodios 100` | Solo números, rápido | Evaluar sin esperar a la ventana |
| `python maze_dqn_test.py ... --epsilon 0.05` | 5 % de acciones al azar | Romper los bucles de la voraz |
| `python maze_ppo_test.py --experimento <exp>` | El último modelo de PPO juega sorteando con π | Ver al agente PPO |
| `python maze_ppo_test.py --experimento <exp> --greedy` | Con la acción más probable | Comparar con la voraz de DQN (bucles en niveles nuevos) |
| `python maze_ppo_test.py --experimento ppo_10niveles_mejor --semilla 2 --greedy` | El modelo de otra semilla | Ver la semilla que falla |
| `python maze_ppo_test.py --experimento <exp> --niveles test --sin-ventana --episodios 100` | Solo números en laberintos nuevos | Medir la generalización |
| `type results\<exp>\<fecha-hora>\summary.json` | Muestra el resumen | Ver los números finales |
| `python plot_results_html.py` | Tabla y curvas de todas las ejecuciones en `results/dqn_experiments.html` | Comparar experimentos de un vistazo (como la práctica 2) |
| `python plot_results_html.py --min-steps 100000` | Solo entrenamientos largos | Quitar las pruebas cortas |

### Git

| Comando | Qué hace | Por qué |
|---|---|---|
| `git status` | Qué ha cambiado y qué está preparado | Mirarlo **siempre** antes de `add`, para no subir `.venv/` ni modelos |
| `git add .` (o `git add <archivo>`) | Prepara los cambios para el commit | Elegir qué entra en el commit |
| `git commit -m "mensaje"` | Guarda una versión con un mensaje | El mensaje dice qué se hizo (sirve de historial) |
| `git push` (la primera vez `git push -u origin main`) | Sube los commits a GitHub | Copia de seguridad y repositorio público (la guía lo pide) |
| `git pull` / `git pull --rebase` | Trae lo que hay en GitHub | Si el `push` da `rejected (fetch first)` |
| `git pull origin main --allow-unrelated-histories --no-edit` | Une el repo local con el de GitHub la primera vez | GitHub ya tenía un README propio |
| `git remote -v` | A qué repositorio apunta `origin` | Si sale `remote origin already exists` |
| `git rm -r --cached .` | Saca todo del índice (sin borrar archivos) | Para que el `.gitignore` se aplique a lo que ya estaba añadido |
| `Remove-Item .git\index.lock -Force` | Borra el bloqueo de Git | Si sale `index.lock: File exists` (un comando anterior se quedó a medias) |
| `git diff <archivo>` | Qué ha cambiado exactamente | Revisar antes de hacer commit (por ejemplo, `requirements.txt`) |
| `git restore <archivo>` | Deshace los cambios de un archivo | Volver a la versión del último commit |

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

**Carpetas de resultados actuales**

| Carpeta | Qué es |
|---|---|
| `results/random_maze/` (3 ejecuciones) | Baseline aleatorio; las tres dan los mismos números |
| `results/dqn_maze_nivel5/20261126-212325` | DQN red de Atari, prueba corta (3000 pasos) |
| `results/dqn_maze_nivel5/20261126-212425` | DQN red de Atari, entrenamiento completo (no aprende) |
| `results/dqn_impala_nivel5/20261127-062243` | DQN red IMPALA, prueba corta (3000 pasos) |
| `results/dqn_impala_nivel5/20261127-062342` | DQN red IMPALA, entrenamiento completo (aprende) |
| `results/gifs/probar_maze.gif` | GIF de `scripts/probar_entorno.py` (excluido del repositorio) |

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
| `summarize_seeds(per_seed)` | Aplica `mean_std` a cada métrica de las semillas |

Comparación: en la práctica 2 el JSON guardaba `mean_reward` y `mean_variance`, que en realidad era la desviación típica (`np.std`); aquí se llama `std`.

### `maze_random_test.py`

**Estructura igual que `taxi_q_learning_test.py`:** una función (`test_random`) y `if __name__ == '__main__'`; entorno con `gym.make(...)` pasado al agente. Como en `taxi_q_learning_train_opt.py`, se crea un objeto nuevo en cada combinación (conjunto × semilla).

Flujo: `load_config` → `make_run_dir` → `save_config` → para `train` y `test`, para cada semilla: `gym.make('Procgen-v0', ...)` → `RandomAgent(...).test(100)` → filas al CSV → `summarize` → al final `summarize_seeds` y `summary.json`.

Salida en `results/random_maze/<fecha-hora>/`: `config.json`, `episodes.csv` (1000 filas: `split, seed, episode, level_seed, reward, steps, success`) y `summary.json`.

### `tests/test_random_agent.py` (12 tests)

Acciones válidas (los 4 movimientos), reproducibilidad con la misma semilla, copia del espacio de acciones, parámetros por defecto, formato de `test()` con `reward == 10 × success` (detecta el fallo de la práctica), reproducibilidad de `test()` y niveles en [0, 200), nivel 7 sin éxito para el aleatorio en 2 episodios, `save_results`, y las tres funciones de `evaluation.py` con un ejemplo calculado a mano (éxito 2/3, 30 pasos en los éxitos).

## Documentación · DQN

### `agents/replay_buffer.py` · `ReplayBuffer`

**Base:** Tema 7 parte 1, "Memoria de repetición": guardar experiencias y entrenar con minilotes sorteados rompe la correlación entre pasos seguidos y reutiliza los datos; es válido porque Q-learning es *off-policy*. Tabla "Hiperparámetros de la memoria de repetición" (péndulo 10 000 / Atari 1 000 000).

| Método | Qué hace | Comparación con la práctica 2 |
|---|---|---|
| `__init__(capacity=50000, seed=None)` | `deque(maxlen=capacity)` (al llenarse, expulsa la más antigua) + `random.Random(seed)` propio | Igual, pero con generador propio en lugar de `random` global: minilotes reproducibles |
| `push(state, action, reward, next_state, terminated, n_steps=1)` | Guarda la transición (s, a, r, s', terminated, n). Con multi-step, `reward` es la suma descontada de n recompensas y `next_state` el estado n pasos después (28 nov) | La práctica la llamaba `done`, pero guardaba `terminated`; aquí se llama por su nombre. `n_steps` es nuevo |
| `sample(batch_size)` | Sortea sin repetición, `zip(*samples)` y **6 arrays**: imágenes `uint8`, acciones `int64` (lo exige `gather`), recompensas, `terminated` y `n_steps` en `float32` | Misma estructura; la práctica devolvía 5 |
| `__len__()` | Número de transiciones guardadas (para `learning_starts`) | Igual |

Las imágenes se guardan en `uint8`: 50 000 transiciones × 2 imágenes × 12 288 bytes ≈ **1,2 GB** (en `float32` serían 4,9 GB).

### `agents/dqn_agent.py` · `QNetwork` (red de Atari, `network: nature`)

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

Tamaño de cada capa: `(entrada − kernel) / paso + 1`. Diferencia con Atari: una imagen en color en vez de 4 fotogramas en gris, porque en maze solo se mueve el ratón y la imagen actual ya es un estado de Markov. **Con esta red DQN no aprende** (no localiza al ratón).

### `agents/dqn_agent.py` · `ImpalaQNetwork` (red IMPALA, `network: impala`) ⭐

**Base:** Espeholt et al. (2018), red IMPALA; Cobbe et al. (2020), la usan en todos los juegos de Procgen; He et al. (2016), bloques residuales; Tema 7 parte 1, "DQN a partir de imágenes". Pendiente de revisar con el Tema 8.

| Capa | Salida | Parámetros |
|---|---|---|
| Entrada (imagen `uint8` → `/255` dentro de `forward`) | 3 × 64 × 64 | — |
| `ConvSequence` 1: conv 16 filtros 3×3 → max-pool 3×3 paso 2 → 2 bloques residuales | 16 × 32 × 32 | 9 728 |
| `ConvSequence` 2: conv 32 → max-pool → 2 bloques residuales | 32 × 16 × 16 | 41 632 |
| `ConvSequence` 3: conv 32 → max-pool → 2 bloques residuales | 32 × 8 × 8 | 46 240 |
| ReLU + Flatten | 2048 | — |
| Densa 256 + ReLU | 256 | 524 544 |
| Densa de salida, sin activación | 4 Q-valores | 1 028 |
| **Total** | | **623 172** |

| Clase | Qué hace |
|---|---|
| `ResidualBlock(channels)` | `out = conv1(relu(conv0(relu(x))))`; devuelve `x + out`. `padding=1` mantiene el tamaño |
| `ConvSequence(in_channels, out_channels)` | `conv` 3 × 3 → `MaxPool2d(3, stride=2, padding=1)` → `res0` → `res1` |
| `ImpalaQNetwork(n_actions, in_channels=3, depths=(16, 32, 32))` | Bucle que encadena las 3 `ConvSequence`; `head` = densa 256 + ReLU + salida |

Por qué esta y no la de Atari: ver "Viernes 27 nov · 2. Por qué la red IMPALA y no la de Atari".

### `agents/dqn_agent.py` · `DQNAgent`

**Base:** Tema 7 parte 1, pseudocódigo de DQN (Mnih et al., 2015) y algoritmo versión 2 (pasos a–i); función de pérdida término a término; política ε-greedy sobre la salida de la red; "Código de DQN" 1 a 5.

| Método | Qué hace | Comparación con `QLearningDQN` |
|---|---|---|
| `__init__(environment, params={})` | Hiperparámetros con `params.get` (incluidos `network`, `double_dqn` y `n_step`); semillas (numpy y torch); dispositivo `cuda`/`cpu`; red principal Q_θ y red objetivo Q_θ̄ de la clase `NETWORKS[network]`, sincronizadas; Adam; Huber (`SmoothL1Loss`); memoria | Misma estructura; red en PyTorch; la tasa de aprendizaje es un hiperparámetro (en la práctica estaba fija) |
| `epsilon(step)` | ε = ε_end + (ε_start − ε_end)·e^(−step/decay) | La práctica usaba `EpsilonGreedyGeom` por episodio |
| `act(state, epsilon=0.0)` | ε-voraz: al azar con probabilidad ε; si no, `argmax` de la red. `@torch.no_grad()` | `exploration_exploitation` |
| `update()` | d) minilote → e) objetivo sin gradiente: DQN y = r + γⁿ·max Q_θ̄(s')·(1 − terminated); Double DQN y = r + γⁿ·Q_θ̄(s', argmax Q_θ(s'))·(1 − terminated); con n = 1 es el DQN original. Predicción con `gather` → f) Huber → g) `zero_grad`, `backward`, `clip_grad_value_(100)`, `step` | `train_networks` (con `partial_fit` y MSE) |
| `_push_from_window(window, next_state, terminated)` | Multi-step: suma descontada Σ γⁱ rᵢ de la ventana, saca la transición más antigua y la guarda con su n | No existe en la práctica |
| `sync_target_network()` | h) θ̄ ← θ con `load_state_dict` | `copy.deepcopy` |
| `train(total_steps)` | Bucle por pasos a)–i) de la diap. "Código de DQN (1 de 5)"; en c) va llenando la ventana de n transiciones y al final del episodio la vacía con ventanas más cortas; una fila de resultados por episodio (recompensa, pasos, éxito, ε, pérdida media) | `train(total_episodes)` |
| `test(total_episodes, seed=None, epsilon=0.0)` | Evaluación ε-voraz: con ε = 0 la voraz; con ε = 0,05 rompe los bucles (Mnih et al., 2015). Mismo formato que el agente aleatorio | `test` |
| `save_model` / `read_model` | Pesos en `.pt` (`state_dict`) | `pickle` |

**Hiperparámetros nuevos del 28 nov**

| Parámetro | Por defecto | Qué hace |
|---|---|---|
| `double_dqn` | `False` | `True`: la red principal elige la acción de s' y la objetivo la valora (van Hasselt et al., 2016) |
| `n_step` | 1 | Número de recompensas reales antes de estimar con la red (Tema 7, multi-step). Con 1 es DQN |

Traza pequeña del multi-step (la del test `test_tres_pasos`): entorno con recompensa 1 en cada paso, fin en el paso 5, γ = 0,5, n = 3.

| Transición guardada | Recompensa | s' | terminated | n |
|---|---|---|---|---|
| desde s₀ | 1 + 0,5 + 0,25 = 1,75 | s₃ | No | 3 |
| desde s₁ | 1,75 | s₄ | No | 3 |
| desde s₂ | 1,75 | s₅ | Sí | 3 |
| desde s₃ (ventana corta) | 1 + 0,5 = 1,5 | s₅ | Sí | 2 |
| desde s₄ (ventana corta) | 1,0 | s₅ | Sí | 1 |

### `configs/dqn_maze.yaml` y `configs/dqn_maze_impala.yaml`

| Parámetro | `dqn_maze.yaml` | `dqn_maze_impala.yaml` | Origen / motivo |
|---|---|---|---|
| `experiment` | `dqn_maze_nivel5` | `dqn_impala_nivel5` | Carpeta de resultados |
| `network` | `nature` (por defecto) | `impala` | Ver 27 nov |
| `gamma` | 0,99 | 0,99 | Tema 7 (péndulo) y Mnih et al. |
| `learning_rate` | 1e-4 | 1e-4 | Calibrado en CartPole en ProcMaze; Atari 2,5e-4 |
| `batch_size` | 32 | 128 | Atari usa 32; con 128 cada 4 pasos se ven las mismas transiciones por paso |
| `buffer_capacity` | 50 000 | 50 000 | Entre péndulo y Atari; ~1,2 GB |
| `learning_starts` | 1000 | 1000 | ~2 episodios al azar antes de aprender |
| `train_freq` | 1 | 4 | Péndulo 1, Atari 4 |
| `target_update_freq` (C) | 1000 | 1000 | Episodios de hasta 500 pasos |
| ε | 1 → 0,05, decaimiento 50 000 | igual | Más exploración por la recompensa escasa |
| Entrenamiento | 200 000 pasos, solo el nivel 5, semilla 0 | igual | Punto de control |
| Evaluación | 10 episodios voraces en el nivel 5 y en niveles nuevos | igual | Evaluación voraz separada (guía) |

### `configs/dqn_maze_impala_200.yaml`, `configs/dqn_impala_10niveles.yaml` y `configs/ddqn3_impala_10niveles.yaml`

| Parámetro | `dqn_maze_impala_200` | `dqn_impala_10niveles` | `ddqn3_impala_10niveles` | Motivo |
|---|---|---|---|---|
| `experiment` | `dqn_impala_200niveles` | `dqn_impala_10niveles` | `ddqn3_impala_10niveles` | Carpeta de resultados |
| `network` | `impala` | `impala` | `impala` | La red que ve al ratón |
| `double_dqn` | (no está: `False`) | `false` | **`true`** | Comparar DQN con Double DQN |
| `n_step` | (no está: 1) | 1 | **3** | Comparar 1 paso con multi-step |
| `batch_size` / `train_freq` | 128 / 4 | 128 / 4 | 128 / 4 | Como el nivel 5 |
| `buffer_capacity` | 100 000 | 100 000 | 100 000 | Más variedad de laberintos (~2,5 GB) |
| `learning_starts` | 5000 | 5000 | 5000 | Episodios al azar en niveles distintos antes de aprender |
| `target_update_freq` (C) | 1000 | 1000 | 1000 | Igual que antes |
| ε | 1 → 0,05, decaimiento 200 000 | 1 → 0,05, decaimiento 100 000 | igual que DQN | Con 10 niveles basta explorar la mitad de tiempo |
| `total_steps` | 1 000 000 | 400 000 | 400 000 | 200 niveles: una noche; 10 niveles: ~1 h |
| Niveles de entrenamiento | 0–199 | 0–9 | 0–9 | Protocolo del paper / prueba barata |
| `eval.episodes` | 100 | 100 | 100 | Muchos laberintos distintos |
| `eval.epsilons` | (no está: solo voraz) | `[0.0, 0.05]` | `[0.0, 0.05]` | Voraz y con un 5 % al azar |
| Niveles de test | ilimitados (`num_levels: 0`) | ilimitados | ilimitados | Laberintos que no ha visto |

### `configs/ddqn3_impala_10niveles_1200k.yaml`

Copia exacta de `ddqn3_impala_10niveles.yaml` con `experiment: ddqn3_impala_10niveles_1200k` y `total_steps: 1200000`. Con el decaimiento de ε en 100 000 pasos, ε ya vale 0,05 desde los ~500 000 pasos: el resto del entrenamiento es casi pura explotación.

### `configs/ddqn5_impala_10niveles_explora.yaml` (opción A)

Igual que `ddqn3_impala_10niveles_1200k.yaml` salvo `n_step` 5, `buffer_capacity` 200 000, `epsilon_end` 0,1 y `epsilon_decay_steps` 300 000 (ver lunes 30 nov). Con estos valores ε = 0,1 + 0,9 · e^(−paso/300 000): ≈ 0,75 a los 100 000 pasos, ≈ 0,43 a los 300 000 y ≈ 0,12 al final.

### `maze_dqn_train.py`

**Estructura igual que `lunar_lander_train.py`:** función `train_dqn(config_file, total_steps=None)` + `if __name__ == '__main__'`, con `--config` y `--steps` (prueba corta).

Flujo para cada semilla: `gym.make('Procgen-v0', ...)` con los niveles de entrenamiento → `DQNAgent(environment, params + seed)` → `train(total_steps)` → `train.csv` y `models/dqn_seed<s>.pt` → éxito en el último 10 % de episodios → para cada ε de `eval.epsilons` (por defecto solo 0) y para `train` y `test`: `agent.env = gym.make(...)` y `test(episodes, epsilon=ε)` → `eval.csv` (con columna `epsilon`) → `summary.json` (`train_final`, `train`, `test` voraces; `train_eps0.05`, `test_eps0.05` si hay ε; `tiempo_s`). La función `eval_key(split, epsilon)` construye esos nombres.

Salida en `results/<experimento>/<fecha-hora>/`: `config.json`, `train.csv` (`seed, episode, step, reward, steps, success, epsilon, loss`), `eval.csv` (mismo formato que el baseline), `summary.json` y `models/` (excluido del repositorio).

```powershell
python maze_dqn_train.py                                            # red de Atari
python maze_dqn_train.py --config configs/dqn_maze_impala.yaml      # red IMPALA
python maze_dqn_train.py --config configs/dqn_maze_impala.yaml --steps 3000   # prueba corta
```

Curva de aprendizaje rápida (éxito y pasos medios cada 20 000 pasos, última ejecución del experimento):

```powershell
python -c "import pandas as pd, glob; f = sorted(glob.glob(r'results\dqn_impala_nivel5\*\train.csv'))[-1]; print(f); d = pd.read_csv(f); d['bloque'] = d['step'] // 20000; print(d.groupby('bloque')[['success', 'steps', 'epsilon']].mean().round(2))"
```

### `scripts/medir_velocidad.py`

Mide por separado dónde se va el tiempo del entrenamiento. Usa `ProcgenEnv` con 10 niveles y un `DQNAgent` con la red IMPALA.

| Elemento | Qué hace |
|---|---|
| `cronometrar(funcion, repeticiones)` | Segundos por llamada con `time.perf_counter`. Llama a `torch.cuda.synchronize()` antes y después, porque la GPU trabaja en paralelo y sin sincronizar se mediría solo el envío de la orden |
| 1) `paso_entorno` | `env.step` con acciones al azar (3000 veces) |
| 2) `act` | La red con una imagen y ε = 0, para que pase siempre por la red (1000 veces) |
| Llenado de la memoria | Repite 2000 imágenes reales hasta `--buffer` transiciones, para medir `sample` con la memoria llena |
| 3) `sample` y 4) `update` | 200 veces cada uno |
| 5) Bucle real | `agent.train(--pasos-train)` con una memoria nueva, como en un entrenamiento de verdad |
| Estimado por paso | entorno + `act` + `update` / 4 (un `update` cada `train_freq` = 4 pasos) |
| Argumentos | `--buffer` (100 000), `--batch` (128), `--double`, `--pasos-train` (6000) |

### `maze_dqn_test.py`

**Estructura igual que `lunar_lander_test.py`** de la práctica 2: carga un modelo entrenado y lo hace jugar. No entrena.

| Elemento | Qué hace |
|---|---|
| `last_run(experiment)` | La carpeta más reciente de `results/<experiment>/` que tenga `models/dqn_seed*.pt` |
| `test_dqn(run_dir, niveles, total_episodes, fps, seed, epsilon, ventana)` | Lee `config.json` de la ejecución (misma red y mismos niveles con los que se entrenó), crea el entorno (con ventana si `ventana`), `DQNAgent` + `read_model`, `test(...)` e imprime los 10 primeros episodios y el resumen (éxito, pasos medios, pasos en los éxitos) |
| `--run` | Carpeta de la ejecución (por defecto, la última de `--experimento`) |
| `--experimento` | Experimento del que coger la última ejecución (por defecto `dqn_impala_nivel5`) |
| `--niveles train/test` | Los niveles con los que se entrenó o niveles nuevos |
| `--episodios`, `--fps` | Cuántos episodios y a qué velocidad en la ventana |
| `--epsilon` | Acciones al azar (0 = voraz) |
| `--sin-ventana` | Solo números: 100 episodios en un par de minutos |

### `plot_results_html.py`

**Estructura igual que `plot_results_html.py`** de la práctica 2 (tabla + gráficas en un HTML con plotly).

| Función | Qué hace |
|---|---|
| `load_runs(min_steps)` | Recorre `results/*/*/train.csv`; descarta las vacías y las de menos de `min_steps` pasos; lee `config.json` y `summary.json` |
| `random_baseline()` | Éxito del aleatorio de la última ejecución de `random_maze` (línea discontinua de la gráfica) |
| `metric(summary, split, name)` | Media de una métrica del `summary.json`, o `-` si no existe |
| `build_results_table(fig, runs)` | Tabla: ejecución, red, Double, niveles, pasos, minilote / frecuencia, decaimiento de ε, episodios, éxito y pasos voraces en train, éxito voraz en test, tiempo |
| `build_results_graph(fig, runs, baseline)` | Éxito y pasos por episodio con media móvil de `AVG_WINDOW = 50` episodios frente a los pasos de entorno; un color por ejecución |
| `build_results_html(min_steps)` | Monta la figura de 3 filas (la tabla crece con el número de ejecuciones), la guarda en `results/dqn_experiments.html` con `include_plotlyjs='cdn'` y la abre |

### `tests/test_dqn_agent.py` (12 tests)

Entorno de juguete `LineaEnv`: imagen constante con el número de paso (para reconocer cada estado), recompensa 1 en cada paso y fin en el paso 5 (`terminated`, o `truncated` si `truncate=True`).

| Test | Qué comprueba |
|---|---|
| `test_buffer_guarda_n_steps` | `sample` devuelve 6 arrays con sus tipos y el `n` guardado (por defecto 1) |
| `test_buffer_capacidad` | Con capacidad 3 y 5 transiciones quedan las 3 últimas |
| `test_redes` (×2) | `nature` → `QNetwork` con 602 788 parámetros; `impala` → `ImpalaQNetwork` con 623 172; salida (2, 4) |
| `test_un_paso_igual_que_dqn` | Con n = 1, las 5 transiciones de DQN normal |
| `test_tres_pasos` | Con n = 3 y γ = 0,5: 1,75 / 1,75 / 1,75 / 1,5 / 1,0 (traza de arriba) |
| `test_tres_pasos_truncado` | Si se acaba el tiempo, ninguna transición es `terminated` |
| `test_una_transicion_por_paso` | Una transición por paso para n = 1, 3, 5 y 10 |
| `test_update_devuelve_perdida` (×4) | `update` da una pérdida finita con DQN y Double DQN, n = 1 y n = 3 |

---

## Documentación · PPO

### `envs/procgen_vec_env.py` · `ProcgenVecEnv`

**Base:** `ProcgenGym3Env(num=N)` (Procgen ya es vectorizado) y el bucle del actor-crítico del Tema 7 parte 2 ("n pasos; si acaba el episodio, `env.reset()`").

| Método | Qué hace |
|---|---|
| `__init__(num_envs=64, env_name, num_levels, start_level, distribution_mode, action_set, **procgen_kwargs)` | Mismos parámetros que `ProcgenEnv` más `num_envs`. `_action_map` es un array para traducir las N acciones a la vez. Los espacios son los de **un** juego |
| `_observe()` | Recompensas, imágenes `(N, 3, 64, 64)`, `first` e infos del motor |
| `reset(seed=None)` | Crea el motor; misma semilla → mismos niveles en el mismo orden |
| `step(actions)` | N acciones → `obs, rewards, terminated, truncated, info`. **Reinicio automático**: el juego que termina ya está en su nivel siguiente. `info['level_seed']` e `info['steps']` son del episodio jugado en ese paso |
| `close()` | Cierra el motor |

### `agents/ppo_agent.py`

**Base:** Tema 7 parte 2: "La red de política en PyTorch", "Código de GAE", "Código de PPO: K pasadas por minilotes" y "el paso del actor y el del crítico"; Schulman et al. (2016, 2017); hiperparámetros de Cobbe et al. (2020).

| Elemento | Qué hace | Comparación con las diapositivas |
|---|---|---|
| `generalized_advantage_estimation(rewards, values, dones, gamma, lam, last_value)` | A_t = δ_t + γλ·A_(t+1) hacia atrás; datos `(T, N)` | Misma función; arrays en lugar de listas |
| `clipped_policy_loss(log_probabilities, old_log_probs, advantages, clip_epsilon)` | −media de min(ρA, clip(ρ)A) | Las 4 líneas del paso del actor, en una función para testearla |
| `CategoricalPolicy(n_actions, network)` | `ImpalaQNetwork` con n salidas = logits → `Categorical`; `distribution`, `forward` | Mismo nombre y métodos; red convolucional en lugar de `mlp` |
| `ValueNetwork(network)` | La misma red con 1 salida: V(s) | "Arquitectura de la red de valor" |
| `PPOAgent.__init__(environment, params={})` | Hiperparámetros con `params.get`, semillas, `device`, dos redes y dos optimizadores Adam, `results` y `updates` | Igual que `DQNAgent` |
| `act(state, deterministic=False)` | Una imagen → `sample()` (o la más probable) | `act` de la diapositiva |
| `act_batch(states)` | N imágenes → acciones, log π_antigua, V(s) | Paso ① de "PPO, de un vistazo" |
| `update_actor(states, actions, old_log_probs, advantages)` | (Normalizar ventajas), pérdida recortada − 0,01·entropía, `clip_grad_norm_(0,5)`, paso | `update_actor` + entropía y recorte del gradiente |
| `update_critic(states, value_targets)` | (V(s) − y)², `clip_grad_norm_`, paso | `update_critic` |
| `update(batch)` | GAE una vez, aplanar a T·N muestras, K pasadas por minilotes barajados | `update` |
| `train(total_steps)` | *Rollout* de `n_steps` en N entornos → `last_value` → `update`; filas por episodio y por actualización | Bucle de "PPO, de un vistazo" |
| `test(total_episodes, seed=None, deterministic=False)` | Evaluación en un `ProcgenEnv`, igual que `DQNAgent.test` | — |
| `save_model` / `read_model` | Las dos redes en un `.pt` | — |

**Hiperparámetros** (`configs/ppo_*.yaml`)

| Parámetro | Valor | Qué es |
|---|---|---|
| `gamma` | 0,999 | γ |
| `lam` | 0,95 | λ de GAE |
| `learning_rate` / `value_learning_rate` | 5e-4 | α_θ y α_φ |
| `n_steps` | 256 | Pasos por *rollout* y entorno |
| `n_epochs` | 3 | K pasadas por lote |
| `n_minibatches` | 8 | Con 64 entornos: lote de 16 384, minilotes de 2048 |
| `clip_epsilon` | 0,2 | ε del recorte |
| `entropy_coef` | 0,01 | Bonus de entropía (0 lo quita) |
| `normalize_advantages` | **false** | Con `true` colapsó en el nivel 5 |
| `max_grad_norm` | 0,5 | Recorte del gradiente |

### `configs/ppo_nivel5.yaml`, `ppo_nivel5_sin_norm.yaml`, `ppo_10niveles.yaml` y `ppo_200niveles.yaml`

| YAML | Niveles | `total_steps` | `normalize_advantages` | Evaluación |
|---|---|---|---|---|
| `ppo_nivel5` | 5 | 1 M | true (colapsa) | 10 episodios |
| `ppo_nivel5_sin_norm` | 5 | 1 M | false | 10 episodios |
| `ppo_10niveles` | 0–9 | 5 M | false | 100 episodios |
| `ppo_200niveles` | 0–199 | 25 M | false | 100 episodios |

En todos: `num_envs: 64`, evaluación en niveles vistos y nuevos con `policies: [sample, greedy]`.

### `maze_ppo_train.py`

Igual que `maze_dqn_train.py` (función `train_ppo(config_file, total_steps=None)`, `--config`, `--steps`) con tres cambios: entrena con `ProcgenVecEnv(num_envs=config['train']['num_envs'], ...)`; escribe también **`updates.csv`** (`seed, update, step, episodes, success_100, policy_loss, value_loss, entropy, steps_per_s`); y evalúa para cada `policy` de `eval.policies` (`sample` / `greedy`), con claves `train`, `test`, `train_greedy`, `test_greedy` en `summary.json`. `train.csv`: `seed, episode, step, env, level_seed, reward, steps, success`.

### `maze_ppo_test.py`

Igual que `maze_dqn_test.py`, con `--greedy` en lugar de `--epsilon`, `--experimento` por defecto `ppo_nivel5` y **`--semilla`** (qué modelo cargar: `models/ppo_seed<semilla>.pt`).

### `maze_ppo_sweep.py` y `configs/ppo_barrido.yaml`

**Base:** `taxi_q_learning_train_opt.py` (práctica 1).

| Función | Qué hace |
|---|---|
| `sweep_ppo(config_file, total_steps, run_dir)` | Doble bucle sobre `config['sweep']` (dos listas): por cada pareja, `PPOAgent` nuevo → `train` → `test` → fila en `sweep.csv`; salta las ya hechas |
| `train_and_evaluate(config, params, seed)` | Entrena con `ProcgenVecEnv`, evalúa en `ProcgenEnv` (sorteando, niveles de entrenamiento) y libera la GPU |
| `append_row(path, row)` | Añade una fila a un CSV sin borrar lo anterior (permite continuar) |
| `plot_sweep(run_dir, names)` | Dos mapas de calor plotly con el porcentaje en cada casilla → `barrido.html` |

Argumentos: `--config`, `--steps`, `--continuar <carpeta>`, `--solo-grafica <carpeta>`. `sweep.csv`: `learning_rate, entropy_coef, seed, success_eval, steps_eval, steps_success_eval, success_final_train, success_mean_train, entropy_final, episodes, time_s`. `curves.csv`: las filas de `updates` de cada combinación. `ppo_barrido.yaml`: los parámetros de `ppo_10niveles` con `total_steps: 1500000`, `sweep: {learning_rate: [...], entropy_coef: [...]}` y evaluación solo en los niveles vistos.

### Penalización por paso (`step_penalty`)

`ProcgenVecEnv(..., step_penalty=0.0)` resta esa cantidad a la recompensa en cada paso (≥ 0). `maze_ppo_train.py` la lee de `train.step_penalty` (por defecto 0): **solo se aplica al entrenar**; la evaluación usa las recompensas originales. Tests: `test_penalizacion_por_paso` (retorno = 10 − 0,01·pasos con queso, −5 sin queso) y `test_penalizacion_negativa`.

### YAML de los últimos experimentos

| YAML | Base | Cambio |
|---|---|---|
| `ppo_10niveles_mejor` | `ppo_10niveles` | `learning_rate: 0.001`, `seeds: [0, 1, 2]` |
| `ppo_10niveles_penalizacion` | `ppo_10niveles_mejor` | `train.step_penalty: 0.01` |
| `ppo_ilimitados` | `ppo_200niveles` | `train.levels.num_levels: 0` (ilimitados) |

### `tests/test_procgen_vec_env.py` (9 tests: los 7 de la tabla y los 2 de la penalización)

| Test | Qué comprueba |
|---|---|
| `test_formas_y_tipos` | `obs` (N, 3, 64, 64) uint8; arrays float32 y bool; 4 acciones |
| `test_acciones_incorrectas` | Faltan acciones o acción 4 → `ValueError` |
| `test_step_sin_reset` | `RuntimeError` |
| `test_niveles_dentro_del_rango` | Con 10 niveles, todos entre 0 y 9, también tras reiniciar |
| `test_misma_semilla_mismos_niveles` | Reproducibilidad |
| `test_fin_de_episodio` | Queso (10, ≤ 500 pasos, `terminated`) o 500 pasos (`truncated`) |
| `test_reinicio_automatico` | Un paso después de terminar, ese entorno va por el paso 1 |

### `tests/test_ppo_agent.py` (20 tests)

| Test | Qué comprueba |
|---|---|
| `test_lambda_0_es_el_error_td`, `test_lambda_1_es_retorno_menos_valor`, `test_fin_de_episodio_corta_la_suma` | GAE con la traza a mano (0 / −0,5 / 9; 2 / 4 / 9; −1 / −2 / 9) |
| `test_entornos_independientes`, `test_forma_y_objetivos_del_critico` | Los entornos no se mezclan; forma (T, N); y = A + V |
| `test_recorte_caso_por_caso` (×4) | La tabla "El mínimo, caso por caso" |
| `test_tamanos_del_lote`, `test_act`, `test_act_batch`, `test_misma_semilla_mismos_pesos` | Lote, acciones, log-probabilidades ≤ 0, reproducibilidad |
| `test_update_actor_sube_la_accion_con_ventaja`, `test_update_critic_se_acerca_al_objetivo` | El actor y el crítico aprenden |
| `test_update_devuelve_estadisticas` | Estadísticas finitas; entropía ≤ log 4 |
| `test_train_aprende_el_bandido` | PPO aprende un problema de juguete (25 % → > 50 %) |
| `test_train_con_procgen`, `test_test_en_procgen`, `test_guardar_y_leer_modelo` | Bucle completo y evaluación con Procgen real; guardar y cargar |

---

## Referencias

**Artículos**
- Cobbe, K., Hesse, C., Hilton, J. y Schulman, J. (2020). *Leveraging Procedural Generation to Benchmark Reinforcement Learning*. ICML. arXiv:1912.01588.
- Mnih, V. et al. (2015). *Human-level control through deep reinforcement learning*. Nature, 518, 529–533.
- Espeholt, L. et al. (2018). *IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures*. ICML (red IMPALA CNN, usada en Procgen).
- He, K., Zhang, X., Ren, S. y Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR (bloques residuales).
- van Hasselt, H., Guez, A. y Silver, D. (2016). *Deep Reinforcement Learning with Double Q-learning*. AAAI (Double DQN).
- Hessel, M. et al. (2018). *Rainbow: Combining Improvements in Deep Reinforcement Learning*. AAAI (estudio de ablación: multi-step es de las mejoras que más aportan).
- Schaul, T., Quan, J., Antonoglou, I. y Silver, D. (2016). *Prioritized Experience Replay*. ICLR (PER y árbol de sumas).
- Dabney, W., Ostrovski, G. y Barreto, A. (2021). *Temporally-Extended ε-Greedy Exploration*. ICLR (ε*z*-greedy).
- Kostrikov, I., Yarats, D. y Fergus, R. (2021). *Image Augmentation Is All You Need: Regularizing Deep Reinforcement Learning from Pixels*. ICLR (DrQ, *random shift*).
- Sutton, R. S. y Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2.ª ed.), cap. 7 (*n-step bootstrapping*) y cap. 13 (gradiente de política, actor-crítico).
- Igl, M., Farquhar, G., Luketina, J., Böhmer, W. y Whiteson, S. (2021). *Transient Non-Stationarity and Generalisation in Deep Reinforcement Learning*. ICLR.
- Ng, A. Y., Harada, D. y Russell, S. (1999). *Policy invariance under reward transformations: Theory and application to reward shaping*. ICML.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A. y Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347 (PPO).
- Schulman, J., Moritz, P., Levine, S., Jordan, M. y Abbeel, P. (2016). *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. ICLR (GAE).

**Código y librerías**
- Procgen (OpenAI): https://github.com/openai/procgen — `procgen/env.py` (`ProcgenGym3Env`, `get_combos`).
- gym3 (OpenAI): `gym3/interop.py` (`ToGymEnv`), `gym3/viewer.py` (`ViewerWrapper`).
- Gymnasium (Farama Foundation): API de `Env`, `spaces`, `utils.env_checker.check_env`, registro de entornos.
- Perli, M. (2019). *ProcMaze* (Univ. de Tartu): https://github.com/MeelisPerli/ProcMaze — descartado; generador por Wave Function Collapse.
- Documentación de PyTorch: `nn.Module`, `nn.Conv2d`, `nn.MaxPool2d`, `nn.Linear`, `torch.optim.Adam`, `nn.SmoothL1Loss`, `Tensor.gather`, `nn.utils.clip_grad_value_`, `nn.utils.clip_grad_norm_`, `torch.distributions.Categorical` (`sample`, `log_prob`, `entropy`), `torch.clamp`, `state_dict`.
- Plotly (`graph_objects.Table`, `Scatter`, `subplots.make_subplots`, `write_html`).
- Documentación de PyYAML (`safe_load`), NumPy (`nanmean`, `nanstd`), pandas (`rolling`, `groupby`), pytest (fixtures, `approx`, `parametrize`) y los módulos `csv`, `json`, `pathlib`, `glob`, `argparse`, `collections.deque` y `random.Random` de Python.

**Asignatura**
- Tema 4 (Fundamentos del aprendizaje automático): redes multicapa y retropropagación (apartados 6–11).
- Tema 6 (MDP y aprendizaje por refuerzo): apartados 02 (política), 03 (rollout y utilidad), 04 (evaluación Monte Carlo), ecuación de Bellman, diap. 63–66 (CliffWalking) y 68 (`action_space.sample()`).
- Tema 7 parte 1 (Deep Q-Networks): política aleatoria como referencia, memoria de repetición y sus hiperparámetros, red objetivo, pseudocódigo de DQN, Código de DQN 1–5, DQN a partir de imágenes (red convolucional, propiedades de la capa convolucional), variantes de DQN (multi-step, Double DQN).
- Tema 7 parte 2 (Gradiente de política, actor-crítico y PPO): la política como red neuronal (`CategoricalPolicy`, `act` con `sample`), red de valor, actor-crítico y ventaja, GAE (fórmula, extremos de λ y código), PPO (cociente, recorte, "El mínimo, caso por caso", pseudocódigo, K pasadas por minilotes, `update_actor` y `update_critic`) y el colapso del rendimiento.
- Práctica Q-learning 1 (CliffWalking/Taxi): clase `QLearning`, `test`, scripts y barrido.
- Práctica Q-learning 2 (LunarLander): parte A (fallo de la recompensa tras el `break`), parte B (`QLearningDQN`, `ReplayBuffer`, `lunar_lander_train.py`, `lunar_lander_test.py`, `plot_results_html.py`, resultados en JSON).
