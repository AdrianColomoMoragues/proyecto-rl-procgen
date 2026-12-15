# Cosas a destacar en la memoria

> Registro de ideas para añadir a la memoria más adelante. **Todavía no están metidas en la memoria.**
> Ojo: el cuerpo de la memoria ya está en 10,0 páginas → lo que se añada exige recortar en otro sitio o ir al anexo.
>
> Creado el 14 dic 2026.

---

## 1. Términos que NO están en el temario (citar fuera)

| Término | Qué es | Dónde nos importó | Cita |
|---|---|---|---|
| **Coeficiente de entropía** ($c_H$) | Término $-c_H\,H(\pi)$ en la pérdida del actor de PPO; evita que la política se vuelva determinista antes de tiempo | Barrido lr × entropía; colapso sin ella; $c_H = 0{,}001$ en el modelo final (caminos más cortos) | Schulman et al. 2017 (ec. 9); Mnih et al. 2016 (A3C); Cobbe et al. 2020 (valor 0,01) |
| **Normalización de ventajas** | Restar la media y dividir por la desviación de las ventajas en cada minilote | **Colapso** de PPO en el nivel 5: con un solo nivel las ventajas eran casi constantes y normalizarlas amplificaba ruido | Schulman et al. 2017 (implementación); Andrychowicz et al. 2021 |
| **Recorte de la norma del gradiente** (`clip_grad_norm` 0,5) | Si el gradiente es muy grande, se escala para limitar el paso | Estabilidad de PPO. El temario solo trae `clip_grad_value` 100 en DQN (recorta cada componente, no la norma) | Implementación de PPO; paper de Procgen |
| **Red IMPALA / bloques residuales** | CNN con conexiones residuales ($x + F(x)$) | **Clave en DQN**: la red Nature no localizaba al ratón (MSE 0,997 frente a 0,02) | Espeholt et al. 2018; He et al. 2016 |
| **Evaluación con ε = 0,05** | Evaluar DQN con un 5 % de azar | Rompe los bucles de la política voraz (5/10 → 8/10 niveles) | Mnih et al. 2015 |
| **Sample vs greedy en PPO** | Sortear la acción frente a coger la más probable | Todas las tablas de PPO tienen las dos columnas; greedy en laberintos nuevos = bucles | Propio; relacionado con "política estocástica" (Tema 7 parte 2) |
| **Ajuste fino / warm-start** (`init_model`) | Seguir entrenando desde un modelo ya entrenado | P8 y P9 (ilimitados +10M) | Igl et al. 2021 |
| **Wilcoxon y McNemar** | Pruebas pareadas para comparar dos agentes en los mismos laberintos | Significación de P9 frente a P7 | Estadística (no es de esta asignatura) |

## 2. Solo mencionados en el temario (resaltar que los hemos desarrollado)

- **Double DQN y multi-step (n-step)**: tabla "Principales variantes de DQN" del Tema 7 parte 1, que dice que *no se desarrollan* y que pueden implementarse en el trabajo. Implementados (DDQN + n = 3 y n = 5).
- **PER**: misma tabla. Diseñado pero no implementado → solo como trabajo futuro.
- **Entornos en paralelo** (64 entornos, `ProcgenVecEnv`): el Tema 7 parte 2 solo menciona A3C ("varios agentes que recogen datos en paralelo"). Por eso PPO va ~14× más rápido que DQN.
- **Red convolucional**: el Tema 7 parte 1 la presenta como "la herramienta del Tema 8 aplicada a la decisión".
- **Entropía**: el Tema 7 parte 2 solo la menciona con SAC ("maximiza la entropía de la política, lo que favorece la exploración").
- **Recompensa dispersa y penalización por paso (reward shaping)**: Tema 7 parte 3 (diseño de recompensas), no subido al proyecto → comprobar qué dice. Citar Ng et al. 1999.

## 3. En el temario, pero hay que saber defender por qué los usamos distinto

- **Generalización y brecha train–test**: el Tema 4 §13–14 lo explica para supervisado (sobreajuste, varianza alta, "conseguir más datos reales" como regularización). Conexión: 200 niveles = sobreajuste (brecha 33 pp); niveles ilimitados = más datos (brecha ≈ 0).
- **Hiperparámetros de PPO**: la diapositiva da K = 10, minilotes de 64, λ = 0,95. Usamos K = 3, 8 minilotes y γ = 0,999 porque son los del paper de Procgen, no los de CartPole.
- **Las dos ε**: ε-greedy en DQN (exploración, Tema 6 y Tema 7 parte 1) frente a ε de recorte en PPO (`clip(ρ, 1−ε, 1+ε)`, ε = 0,2). PPO **no** usa ε-greedy: la política sortea la acción.

**Top 3 para la exposición**: normalización de ventajas (colapso), IMPALA frente a Nature (sin ella DQN no aprende) y brecha de generalización enlazada con el Tema 4. Son decisiones propias justificadas con experimentos.

---

## 4. ε inicial y final (DQN): sí está en el temario

- **Tema 6**, "El dilema: explorar o explotar" + ε-greedy: ε empieza alto (≈1) y decae; ejemplo del tranvía (solo explotar −9, solo explorar −9,96).
- **Tema 7 parte 1**, "Política ε-greedy sobre la salida de la red": `epsilon_start`, `epsilon_end`, `epsilon_decay_steps` con
  $\varepsilon(\text{step}) = \varepsilon_{end} + (\varepsilon_{start} - \varepsilon_{end})\,e^{-\text{step}/\text{decay}}$.
- **Práctica**: `epsilon_max`, `epsilon_min`, `percentage_target` (geométrico por episodios).
- Ojo: `decay_steps` no es el paso en que se llega al final. Con 1 → 0,05 y decay 20k: ε ≈ 0,40 en 20k y ≈ 0,10 en 60k.
- Efecto observado (opción A, ε final 0,1 y decay 300k): más exploración (saca el nivel 7), pero la política voraz queda en bucle (2, 5, 7) porque entrenó casi entera con ε ≈ 0,12.

## 5. Entropía: qué es y qué hace

$$H\big(\pi_\theta(\cdot\mid s)\big) = -\sum_a \pi_\theta(a\mid s)\log\pi_\theta(a\mid s)$$

- 0 = política determinista; máximo $\ln 4 \approx 1{,}386$ con 4 acciones (uniforme). En CoinRun, $\ln 15 \approx 2{,}71$.
- Pérdida del actor: $L = L^{CLIP} - c_H\,H$. Premia repartir probabilidades → exploración.
- Frente a ε de DQN: va **dentro** de la red y se adapta **por estado**.
- **No se puede quitar**: el barrido obligatorio es lr × entropía y todos los PPO (P4–P9) la usan.

**Ablación ya hecha (columna $c_H = 0$ del barrido, semilla 0, éxito en evaluación sobre 10 niveles):**

| lr | $c_H = 0$ | $c_H = 0{,}01$ |
|---|---|---|
| 2e-3 | 34 % | 81 % |
| 1e-3 | 83 % | 92 % |
| 5e-4 | 32 % | 83 % |
| 2,5e-4 | 63 % | 92 % |
| 1e-4 | 45 % | 71 % |
| **Media** | **~51 %** | **~84 %** |

- $c_H = 0{,}1$ con lr 2e-3 → entropía 1,38 (uniforme), 45 %.
- Más entropía → caminos más largos al sortear: ~20 pasos ($c_H \le 0{,}01$) frente a 90–220 ($c_H = 0{,}1$).

### Texto LaTeX propuesto

**§3 Métodos (PPO), tras el objetivo recortado:**

```latex
\paragraph{Término de entropía.} A la pérdida del actor se le resta un término
que no aparece en el temario, pero que forma parte del PPO original
\cite{schulman2017ppo} y procede de A3C \cite{mnih2016a3c}: la entropía de la
política en cada estado,
\begin{equation}
  H\big(\pi_\theta(\cdot\mid s)\big) = -\sum_{a} \pi_\theta(a\mid s)\,\log \pi_\theta(a\mid s),
\end{equation}
de modo que el actor minimiza
\begin{equation}
  L_{\text{actor}} = L^{\text{CLIP}} - c_H\,\mathbb{E}_t\big[H\big(\pi_\theta(\cdot\mid s_t)\big)\big].
\end{equation}
La entropía vale $0$ cuando la política es determinista y alcanza su máximo,
$\ln 4 \approx 1{,}386$ con nuestras cuatro acciones, cuando es uniforme.
Restarla premia mantener las probabilidades repartidas e impide que la política
se vuelva determinista antes de haber encontrado el camino. Cumple el papel que
tiene $\varepsilon$ en DQN, con dos diferencias: actúa dentro de la red y no
como una regla externa, y se adapta a cada estado, de modo que la red puede ser
casi determinista donde ya sabe qué hacer y seguir explorando donde no. Usamos
$c_H = 0{,}01$, el valor del protocolo de Procgen \cite{cobbe2020procgen}.
```

**§5 Resultados (barrido):**

```latex
La columna $c_H = 0$ funciona como una ablación del término de entropía: sin él,
el éxito medio en evaluación sobre las cinco tasas de aprendizaje cae del
$84\,\%$ ($c_H = 0{,}01$) al $51\,\%$, con colapsos al $32$--$34\,\%$
(lr $5\cdot10^{-4}$ y $2\cdot10^{-3}$), porque la política se vuelve
determinista y deja de explorar. En el extremo opuesto, $c_H = 0{,}1$ con
lr $2\cdot10^{-3}$ lleva la entropía a su máximo ($1{,}38$): la política queda
uniforme, equivalente a la aleatoria ($45\,\%$). Además, a más entropía, caminos
más largos al sortear las acciones: unos $20$ pasos con $c_H \le 0{,}01$ frente
a $90$--$220$ con $c_H = 0{,}1$.
```

**§6 Discusión:**

```latex
El coeficiente de entropía regula el equilibrio entre explorar y explotar en
PPO: es imprescindible para aprender (sin él la política colapsa), pero un valor
alto alarga los caminos. Por eso, en el modelo final de niveles ilimitados,
bajarlo a $c_H = 0{,}001$ acorta las trayectorias, aunque el efecto no se puede
separar del cambio de $\gamma$ hecho a la vez.
```

**referencias.bib (si falta):**

```bibtex
@inproceedings{mnih2016a3c,
  author    = {Mnih, Volodymyr and Badia, Adri{\`a} Puigdom{\`e}nech and Mirza, Mehdi and
               Graves, Alex and Lillicrap, Timothy and Harley, Tim and Silver, David and
               Kavukcuoglu, Koray},
  title     = {Asynchronous Methods for Deep Reinforcement Learning},
  booktitle = {Proceedings of the 33rd International Conference on Machine Learning (ICML)},
  year      = {2016}
}
```

Prioridad si falta espacio: §3 imprescindible, §5 el que más luce, §6 prescindible.
