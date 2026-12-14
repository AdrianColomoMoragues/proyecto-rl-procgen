# Apuntes para la exposición

Ideas y datos para la presentación del 22 de diciembre (5–10 min + preguntas).
No es parte de la memoria: es material de apoyo para explicar y para responder preguntas.

---

## 1. El mismo agente en otro juego: Maze frente a CoinRun

### Cómo ve el agente los dos juegos

**Igual en los dos: una imagen de 64 × 64 píxeles en color.** No se discretiza nada.
La red convolucional IMPALA pasa directamente de la imagen a las probabilidades de cada
acción (actor) y a V(s) (crítico).

- **Tema 6 (Q-learning con tabla):** hace falta una lista finita de estados (una fila
  por estado). Por eso en ProcMaze usábamos la posición en la rejilla.
- **Tema 7 (DQN y PPO):** la red es una *función* que generaliza entre imágenes
  parecidas. No hace falta contar los estados: con imágenes el número de estados
  posibles es astronómico, y una tabla no sirve.

### En qué se diferencian

| | Maze | CoinRun |
|---|---|---|
| Tipo de juego | Laberinto visto desde arriba | Plataformas con desplazamiento lateral |
| Qué se ve | **Todo el laberinto** a la vez | Una ventana que **sigue al personaje** |
| Movimiento | Casilla a casilla, sin inercia: la imagen es todo el estado | **Física** (velocidad, gravedad, inercia): una imagen no muestra la velocidad |
| Lo que se mueve | Solo el ratón | Personaje, **enemigos** y sierras |
| Cómo acaba | Queso, o 500 pasos | Moneda, **morir**, o 1 000 pasos |
| Acciones | 4 (↑ → ↓ ←) | Las 15 (saltar es imprescindible) |
| **Qué tiene que aprender** | **Un camino distinto en cada nivel** (planificar) | **Una habilidad común a todos los niveles** (correr a la derecha y saltar a tiempo) |

**Matiz (Tema 6, propiedad de Markov):** CoinRun no es del todo markoviano con una sola
imagen, porque no se ve la velocidad. Aun así funciona: la red deduce lo suficiente de la
posición respecto al suelo. En Atari, DQN apila 4 imágenes; aquí, como en el paper de
Procgen, se usa una sola.

### Resultados con 200 niveles y 25 M de pasos (PPO, misma configuración)

| | Niveles de entrenamiento | Niveles nuevos | Brecha |
|---|---|---|---|
| **Maze** | 97 % | 64 % | **33 pp** |
| **CoinRun** | 93 % (más probable 95 %) | 87 % (más probable 83 %) | **6 pp** |

**Por qué:** en el laberinto cada nivel pide un camino diferente, así que a la red le sale
más fácil **memorizar** los 200 caminos que aprender a resolver un laberinto cualquiera
(por eso con niveles ilimitados mejoraba tanto). En CoinRun lo que hay que hacer es
**siempre parecido**: lo aprendido en unos niveles sirve en los nuevos.

CoinRun: aprende muy rápido (90 % de éxito en los primeros 5 M de pasos, 97 % al final).
Los fallos en niveles nuevos son sobre todo **muertes** (hoyo, sierra o enemigo, ~130 pasos
de media); con la acción más probable, a veces se **atasca** hasta los 1 000 pasos.

---

## 2. El código es exactamente el mismo: solo cambia el YAML

No se ha cambiado ninguna línea del agente, de la red ni del bucle de entrenamiento.
`otros_juegos/train.py` llama al mismo `train_ppo()` de `maze_ppo_train.py`.

| Se reutiliza tal cual | Qué hace |
|---|---|
| `agents/ppo_agent.py` | PPO: GAE, recorte, actor, crítico, K pasadas |
| `agents/dqn_agent.py` → `ImpalaQNetwork` | La red convolucional |
| `envs/procgen_vec_env.py` | Los 64 juegos en paralelo |
| `envs/procgen_wrapper.py` | Un juego para evaluar o ver jugar |
| `maze_ppo_train.py` → `train_ppo()` | Entrenar, evaluar y guardar los CSV |

Lo único distinto entre `configs/ppo_200niveles.yaml` y `otros_juegos/configs/coinrun.yaml`:

```yaml
env:
  env_name: maze        →   env_name: coinrun
                        +   action_set: full      # 15 acciones en lugar de 4
experiment: ppo_200niveles   →   experiment: otros_juegos/coinrun   # carpeta de resultados
```

**Por qué funciona sin tocar nada:**

1. `env_name` se pasa directamente a Procgen, que trae los 16 juegos.
2. `action_set: full` ya existía en el wrapper desde el primer día.
3. La red se adapta sola: el actor tiene `env.action_space.n` salidas (15 en lugar de 4).
4. La entrada es la misma en todos los juegos: imágenes de 3 × 64 × 64.

**Frase para la exposición:** *el mismo agente, sin modificar el código, aprende un juego
de plataformas con física y enemigos cambiando solo dos líneas de configuración.*

---

## 3. Las acciones

Procgen tiene **15 acciones**, iguales en los 16 juegos: combinaciones de teclas de un mando
(lista `combos` del propio motor).

| Índice | Teclas | En CoinRun |
|---|---|---|
| 0 | ← + ↓ | izquierda (↓ no hace nada) |
| 1 | ← | correr a la izquierda |
| 2 | ← + ↑ | **saltar a la izquierda** |
| 3 | ↓ | nada |
| 4 | (ninguna) | quedarse quieto |
| 5 | ↑ | **saltar en el sitio** |
| 6 | → + ↓ | derecha (↓ no hace nada) |
| 7 | → | **correr a la derecha** |
| 8 | → + ↑ | **saltar a la derecha** |
| 9–14 | D, A, W, S, Q, E | teclas especiales que solo usan algunos juegos (p. ej. disparar); en CoinRun no hacen nada |

### Qué hace el código con ellas

- **Laberinto** (`action_set: moves`): la red tiene **4 salidas** y el wrapper las traduce
  con `MOVE_ACTIONS = (5, 7, 3, 1)` → ↑ → ↓ ←. Las otras 11 no se pueden elegir.
- **CoinRun** (`action_set: full`): traducción identidad, `tuple(range(15))`. La red tiene
  **15 salidas**.

En cada paso: imagen → red → 15 logits → softmax (`Categorical`) → 15 probabilidades →
se **sortea** una (o la más probable con `--greedy`) → el wrapper la manda a Procgen, que
pulsa esas teclas.

**El agente no sabe qué significa cada número.** Nadie le dice que el 8 es "saltar a la
derecha": lo descubre por prueba y error. Al principio sortea las 15 casi por igual, y PPO
sube la probabilidad de las que acaban en recompensa y baja las demás.

### Por qué la entropía de CoinRun es tan alta (y no significa que sea aleatorio)

En CoinRun la entropía **sube** durante el entrenamiento (1,92 → 2,07; el máximo con 15
acciones es ln 15 = 2,71). Es porque **muchas acciones hacen lo mismo**:

- 0, 1 → izquierda;
- 6, 7 → derecha;
- 3, 4 y 9–14 → no hacer nada.

Si le da igual pulsar la 6 o la 7, la red reparte la probabilidad entre las dos. La
entropía queda alta **sin que la política sea aleatoria**: elige bien *qué hacer*, aunque
no *con qué tecla*. En el laberinto, con 4 acciones distintas, la entropía sí medía cuánto
dudaba el agente.

---

## 4. Acciones discretas frente a continuas

### Nuestras acciones son discretas y se quedan discretas

En cada paso el agente elige **un número entero entre 0 y 14** (0–3 en el laberinto):

1. La red da un logit por acción.
2. `Categorical` los pasa a probabilidades (softmax).
3. Se sortea una (o se coge la más probable en modo greedy).
4. Procgen pulsa esas teclas durante **un fotograma**.

Nunca se convierten a continuas. Lo que sí es continuo es **el juego por dentro**
(posición, velocidad, gravedad en CoinRun), pero el agente no controla esos números: solo
decide qué teclas pulsar, como un jugador con teclado. El movimiento parece suave porque
decide en cada fotograma.

### ¿Y si las acciones fueran continuas? (fuerza de un motor, ángulo de un volante…)

- **DQN / Q-learning: habría que discretizarlas.** La red da un Q por acción y se hace
  `argmax`; con infinitas acciones no se puede. Habría que partir el rango en trozos
  (p. ej. {−1, −0,5, 0, 0,5, 1}).
- **PPO: no hace falta.** El actor devuelve una media μ (y se aprende σ) y se muestrea de
  `Normal(μ, σ)` (Tema 7 parte 2, apartado 8). El clip, GAE y el crítico no cambian; solo
  cambia cómo se calcula `log π(a|s)`. Es una ventaja de los métodos de gradiente de
  política frente a los basados en valor.

**Problemas de discretizar:**

- Se pierde precisión (con 5 niveles nunca aplica 0,3 exacto).
- Explosión combinatoria: (niveles)^(dimensiones). Un brazo de 7 articulaciones con 5
  niveles cada una son 5⁷ = 78 125 acciones.
- Más acciones → más exploración → aprende más despacio.

### Estados frente a acciones

En el Tema 6 lo que se discretiza son los **estados** (la tabla de Q-learning necesita
casillas). Aquí los estados no se discretizan porque la CNN trabaja con la imagen, y las
acciones de Procgen ya vienen discretas.

| Método | Estados continuos | Acciones continuas |
|---|---|---|
| Q-learning tabular | Discretizar | Discretizar |
| DQN | Red neuronal (no discretizar) | Discretizar |
| PPO | Red neuronal (no discretizar) | `Normal(μ, σ)` (no discretizar) |

**Frase para la exposición:** "Procgen tiene acciones discretas, por eso usamos
`Categorical` y nos sirven tanto DQN como PPO. Si fueran continuas, DQN obligaría a
discretizar; PPO solo necesitaría cambiar la distribución por una normal."

---

## 5. Posibles preguntas

- **¿Por qué no Q-learning con tabla?** Con imágenes no se pueden enumerar los estados; la
  red generaliza entre imágenes parecidas (Tema 7, "DQN a partir de imágenes").
- **¿Has cambiado el algoritmo para CoinRun?** No: mismo código y mismos hiperparámetros;
  solo `env_name` y `action_set` en el YAML.
- **¿Por qué CoinRun generaliza mejor que el laberinto con los mismos 200 niveles?**
  Habilidad común a todos los niveles frente a un camino distinto en cada nivel.
- **¿Cómo sabe el agente qué hace cada acción?** No lo sabe: lo aprende por la recompensa.
- **¿Conviertes las acciones a continuas?** No: son 15 enteros; lo continuo es la física
  del juego, no la decisión del agente.
- **¿Y si fueran continuas?** Con DQN habría que discretizarlas; con PPO basta cambiar
  `Categorical` por `Normal(μ, σ)`.
