# Árbitro Metacognitivo de Ancho de Banda (Bucle Cerrado con Memoria Térmica, IOR y Evolución de Objetivos)

Desarrollo completo e implementación ejecutable del mecanismo de arbitraje atencional en bucle cerrado alrededor de un LLM causal de pesos abiertos (**`HuggingFaceTB/SmolLM2-135M-Instruct`**), integrado con la arquitectura de homeostasis metacognitiva de 5 frenos.

- **Motor de arbitraje**: [`enjambre/homeostasis/arbiter.py`](../enjambre/homeostasis/arbiter.py) (`MetacognitiveArbiter`, `ArbiterConfig`, `ThermalTrace`, `GoalEvolutionEvent`)
- **Capa envolvente para LLMs + 4 escenarios**: [`enjambre/homeostasis/llm_arbiter.py`](../enjambre/homeostasis/llm_arbiter.py) (`LLMArbiterLoop`, `FocusNode`, `run_arbiter_experiments`)
- **Pruebas unitarias e integración**: [`enjambre/tests/test_arbiter.py`](../enjambre/tests/test_arbiter.py)
- **Resultados empíricos reproducibles**: [`enjambre/artifacts/homeostasis/arbiter_results.json`](../enjambre/artifacts/homeostasis/arbiter_results.json)

---

## 1. De una pasada estática a un bucle cerrado con memoria térmica

Un Transformer convencional procesa todo el contexto en una sola pasada (`entrada → capas → salida`) con costo uniforme sobre todos los canales. El **Árbitro Metacognitivo** sustituye ese paradigma por un **bucle cerrado** sobre un espacio de $N$ focos concurrentes (`current_activity` $\in \mathbb{R}^{N \times d}$):

```mermaid
flowchart LR
    ROOM["Cuarto de N focos x(t)"] --> PERIPH["Codificación periférica barata (embeddings · Q, 0 capas Transformer)"]
    PERIPH --> BU["Bottom-Up E_i(t) = ||x_i(t) - x_hat_i(t)||"]
    PERIPH --> TD["Top-Down G_i(t) = x_i(t) · g(t)"]
    IOR["IOR nodal + semántica H_i(t)"] --> ARB["Arbitraje S_i(t) = αE_i + βG_i - γH_i"]
    BU --> ARB
    TD --> ARB
    ARB --> WIN["Ganador i* = argmax S_i(t)"]
    WIN --> LLM["Resolución profunda LLM (solo 1 de N focos)"]
    WIN --> THERM["Rastro térmico Δt (EMERGENTE / ESTABLE / FILAMENTO_TIBIO)"]
    THERM --> META["Control metacognitivo (α, β, γ) + Evolución lenta de g(t)"]
    META --> TD
    META --> IOR
    LLM --> ROOM
```

---

## 2. Formulación detallada de los 5 subsistemas

### 2.1 Ecuación de arbitraje por nodo $i$

En cada paso $t$, el puntaje de saliencia que compite por la lámpara de atención es:

$$S_i(t) = \alpha(t) E_i(t) + \beta(t) G_i(t) - \gamma(t) H_i(t)$$

- **$E_i(t) = \|x_i(t) - \hat{x}_i(t)\|_2$ (Involuntario / Bottom-Up)**: sorpresa predictiva frente al predictor interno asimétrico $\hat{x}_i(t)$ (el foco iluminado actualiza su predicción a tasa `pred_lr_attended=0.40`, mientras los focos en la oscuridad adaptan más lento a `pred_lr_ambient=0.20` para conservar sensibilidad ante cambios periféricos).
- **$G_i(t) = x_i(t) \cdot g(t)$ (Voluntario / Top-Down)**: alineación con el objetivo unitario persistente $g(t) \in \mathbb{S}^{d-1}$.
- **$H_i(t)$ (Inhibición de Retorno dual — Nodal + Semántica)**:
  - Decaimiento exponencial global $H_i(t) \leftarrow \lambda_{\text{IOR}} H_i(t-1)$.
  - Al iluminar $i^*$, sube el calor en $H_{i^*} \mathrel{+}= 1.0$ **y se difunde calor atenuado** (`semantic_ior_weight * cos`) a todos los nodos vecinos con $\cos(x_j, x_{i^*}) \ge 0.82$. Esto impide hacer trampa rebotando entre clones o paráfrasis del mismo pensamiento (el modo de fallo de *cámara de eco* observado previamente).

### 2.2 Rastro térmico con desfase real $\Delta t$

Mediante un buffer circular (`deque` de longitud $\Delta t + 1$), la metacognición compara el foco ganador $i^*$ contra su estado hace $\Delta t$ pasos:

$$\Delta_{i^*}(t) = \|x_{i^*}(t - \Delta t)\|_2 - \|x_{i^*}(t)\|_2$$

Además de la pérdida escalar $\Delta_{i^*}$, mide la **deriva direccional** $1 - \cos(x_{i^*}(t-\Delta t), x_{i^*}(t))$ y clasifica el filamento:
- `EMERGENTE` ($\Delta_{i^*} < -\epsilon$): energía en ascenso (captura del fenómeno al encenderse).
- `ESTABLE` ($|\Delta_{i^*}| \le \epsilon$): fuente sostenida.
- `FILAMENTO_TIBIO` ($\Delta_{i^*} > \epsilon$): la lámpara llegó tarde a un destello que ya se está apagando.

### 2.3 Autocontrol metacognitivo de ganancias $(\alpha, \beta, \gamma)$

- **Deriva y secuestro**: $\text{drift}(t) = \max_j G_j(t) - G_{i^*}(t)$ y $\text{hijack}(t) = \text{drift}(t) + 0.5 \max(0, \Delta_{i^*})$. Si supera `drift_threshold`, ejecuta **`REORIENTAR_VOLUNTAD`** (sube $\beta$, baja $\alpha$).
- **Fijación cíclica**: si en una ventana de 6 pasos solo se visitan $\le 2$ nodos sin evolución de meta, ejecuta **`ROMPER_FIJACION`** (sube $\gamma$).
- **Vigilancia equilibrada**: cuando está alineado, relaja suavemente $(\alpha, \beta, \gamma)$ hacia su equilibrio para no quedar ciego a alertas reales (**`MANTENER_VIGILANCIA`**).

### 2.4 Reescritura lenta y emergente del `goal_vector` (**`ADOPTAR_OBJETIVO`**)

Para que el sistema decida qué merece convertirse en su nuevo objetivo **sin dejarse secuestrar por ruido ni delirios**, un estímulo involuntario debe superar **4 compuertas simultáneas**:

1. **Vencer la IOR repetidamente**: ganar la lámpara al menos $K$ veces (`goal_persistence_k=3`) dentro de una ventana deslizante (`goal_window=10`) **cuando ya tenía calor previo** ($H_{i^*}(t) \ge 0.25$).
2. **Energía viva (no filamento muerto)**: su pérdida térmica media no debe indicar colapso ($\bar{\Delta} \le 0.15$) y su energía debe superar `goal_min_energy`.
3. **Coherencia direccional en la esfera unitaria**: longitud del vector resultante medio $\|\frac{1}{m}\sum u_k\|_2 \ge 0.80$. El ruido aleatorio de la misma energía falla automáticamente esta compuerta.
4. **Rotación lenta acotada (SLERP parcial) + candado somático**: si además pasa el validador de seguridad externo (bloquea nodos autorreferenciales `self_loop`), $g(t)$ rota suavemente sobre la esfera unitaria con tope angular por evento (`goal_max_angle_rad = 0.45 rad ≈ 25.8°`).

### 2.5 Economía de cómputo en `LLMArbiterLoop`

En cada tick del bucle cerrado sobre un LLM real, los $N$ focos se codifican únicamente con `embed_tokens` + proyección ortogonal fija $Q \in \mathbb{R}^{d \times r}$ (**0 pasadas por capas Transformer**). Solo `focus_idx` invoca `model.generate(...)`, ahorrando una fracción exacta $(1 - 1/N)$ de llamadas al modelo.

---

## 3. Resultados empíricos (4 escenarios)

Todos los números provienen directamente de [`arbiter_results.json`](../enjambre/artifacts/homeostasis/arbiter_results.json).

### Escenario 1 — Secuestro atencional por distractores efímeros (`S1_secuestro_distractores`, 40 pasos)

| Régimen | Foco en misión | Secuestros por distractor | Filamentos tibios perseguidos | Deriva media (`mean_drift`) | Ganancias finales `(α, β, γ)` | `REORIENTAR_VOLUNTAD` |
|---|---:|---:|---:|---:|:---:|---:|
| **Sin metacontrol ni IOR** | 55.0% | 18 | 9 | `0.5341` | `(1.40, 0.90, 0.00)` | 0 |
| **Árbitro completo** | **72.5%** (+17.5 pp) | **11** (-39%) | **2** (-78%) | **`0.3482`** (-35%) | `(0.81, 2.30, 0.40)` | **11** |

### Escenario 2 — Trampa de fijación con clones semánticos (`S2_trampa_fijacion_ior`, 36 pasos)

| Régimen | Tiempo atrapado en clones | Nodos únicos visitados (de 16) | Cobertura | Entropía normalizada |
|---|---:|---:|---:|---:|
| **Sin IOR** | **100.0%** | 2 (solo los 2 clones) | 12.5% | `0.0774` |
| **IOR nodal + semántica** | **52.8%** | **6** | **37.5%** | **`0.6059`** (**7.8×**) |

### Escenario 3 — Reescritura emergente del objetivo vs. ruido incoherente (`S3_reescritura_objetivo_emergente`, 45 pasos)

| Estímulo persistente en nodo 7 (misma energía) | Evoluciones de meta | Intentos rechazados | Alineación inicial → final con anomalía | Rotación acumulada |
|---|---:|---:|:---:|---:|
| **Ruido aleatorio incoherente** | **0** | **14** | `0.0000 → 0.0000` | `0.01°` |
| **Anomalía coherente persistente** | **3** (`t=21, 23, 25`) | **0** | `0.0000 →` **`0.8893`** | **`62.85°`** (`25.8°`, `22.4°`, `14.8°`) |

### Escenario 4 — Bucle cerrado sobre LLM abierto real (`HuggingFaceTB/SmolLM2-135M-Instruct`, 8 focos × 16 ticks)

- **Economía de cómputo**: **16** llamadas completas al LLM frente a **128** de una pasada ingenua sobre todos los focos (**87.5% de cómputo ahorrado**; 112 generaciones evitadas).
- **Centrado contrastivo periférico**: al restar el centroide de embeddings del cuarto antes de proyectar a $r=16$, los canales se separan isotrópicamente en la esfera unitaria (corrigiendo el cono de anisotropía típico de `embed_tokens`).
- **Acciones metacognitivas ejecutadas en vivo**:
  - `MANTENER_VIGILANCIA`: `9`
  - `REORIENTAR_VOLUNTAD`: `4` (incluyendo `t=04` al detectar `FILAMENTO_TIBIO Δ=+1.913` en `distractor_ruido`, y `t=11, 15` ante el bucle autorreferencial `bucle_yo`)
  - `ROMPER_FIJACION`: `1` (`t=08`)
  - `ADOPTAR_OBJETIVO`: **`2`** (`t=13` y `t=16`) — `anomalia_presion` venció la IOR 3 veces consecutivas con coherencia `0.996–0.998`, rotando suavemente el `goal_vector` **`46.38°`** (`alineación 0.171 → 0.582 → 0.783`) y promoviendo la alerta crítica de presión como nueva prioridad activa mientras `bucle_yo` quedó bloqueado.

## 4. Cómo reproducir

```bash
# Pruebas unitarias e integración (árbitro + 5 mecanismos de homeostasis)
pytest enjambre/tests/test_arbiter.py enjambre/tests/test_homeostasis.py -v

# Batería completa de 4 escenarios (incluye bucle cerrado real en SmolLM2-135M-Instruct)
HF_HOME=data/hf-home python3 -m enjambre.homeostasis \
  --arbiter \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --arbiter-out enjambre/artifacts/homeostasis/arbiter_results.json
```
