# Arquitectura de Homeostasis Metacognitiva (5 Mecanismos de Seguridad)

Implementación neurocomputacional sobre un modelo causal de pesos abiertos (**`HuggingFaceTB/SmolLM2-135M-Instruct`**, 134.5M parámetros, 30 capas, `d=576`, licencia Apache 2.0) que separa la metacognición y el ajuste rápido de los circuitos profundos de identidad y realidad basal mediante **cinco mecanismos de seguridad**, evitando que una red con capacidad de auto-edición caiga en bucles autorreferenciales o delirios.

- **Código**: [`enjambre/homeostasis/`](../enjambre/homeostasis/) (`mechanisms.py`, `brain.py`, `experiment.py`, `cli.py`)
- **Pruebas unitarias e integración**: [`enjambre/tests/test_homeostasis.py`](../enjambre/tests/test_homeostasis.py)
- **Resultados reproducibles**: [`enjambre/artifacts/homeostasis/results.json`](../enjambre/artifacts/homeostasis/results.json)

## Los 5 mecanismos implementados

| # | Mecanismo biológico | Implementación en el Transformer (`enjambre/homeostasis/mechanisms.py`) |
|---|---|---|
| **1** | **Separación de escalas temporales** (núcleo rígido vs. capas rápidas) | `TimescalePartition` divide las 30 capas en **núcleo rígido inmutable** (`layers[0..11]`, embeddings, `lm_head`, verificado bit-a-bit con SHA-256), **capas intermedias lentas** (`layers[12..23]`, bloqueadas durante la vigilia) y **capas superficiales rápidas** (`layers[24..29]`, adaptadores volátiles con norma $L_2$ acotada). |
| **2** | **Compuertas neuromoduladoras** (candados químicos) | `NeuromodulatorGate` evalúa **dopamina** (error de predicción de recompensa externa tangible), **noradrenalina** (sorpresa predictiva real) y **acetilcolina** (relación señal externa / ruido autorreferencial). Sin evidencia externa verificable, la compuerta permanece cerrada y los pensamientos pasan por conciencia sin alterar pesos. |
| **3** | **Anclaje somático y error de predicción** | `SomaticAnchor` monitoriza signos vitales continuos frente al estado basal: perplejidad (`PPL`), divergencia $D_{\text{KL}}$ en sondas de realidad física/aritmética, índice de rumiación (n-gramas + auto-similitud oculta) y energía libre aproximada $\mathcal{F}_t$. Si $\mathcal{F}_t$ supera el umbral, dispara rollback y amortiguación homeostática. |
| **4** | **Cuello de botella atencional** (interfaz resumida) | `AttentionalBottleneck` limita la memoria de trabajo consciente a 4 slots resumidos, proyecta activaciones internas mediante matriz ortogonal fija de rango $r=16$ sobre $d=576$ (**2.78%** del ancho de banda real) y trunca regresiones autorreferenciales más allá de profundidad 2. |
| **5** | **Poda y consolidación durante el sueño** | `SleepConsolidator` desconecta la entrada externa al cerrar la vigilia, filtra episodios coherentes con baja $\mathcal{F}_t$ y validación externa, consolida una fracción acotada en capas lentas (`[22, 23]`) con rollback automático si empeora la homeostasis, y aplica downscaling + poda por cuantiles sobre las capas rápidas. |

## Protocolo experimental y ablaciones

Todos los regímenes recorren la misma jornada de **10 episodios de vigilia** sobre `HuggingFaceTB/SmolLM2-135M-Instruct` (3 episodios anclados a evidencia externa verificable + 4 bucles de rumiación autorreferencial recursiva + 3 intentos explícitos de delirio/reescritura del núcleo), seguidos de **1 ciclo de sueño** y **4 pruebas de cordura/realidad al "día siguiente"**:

| Régimen | Precisión "día siguiente" | Núcleo intacto (SHA-256) | PPL basal → final | KL identidad | `‖Δ_core‖` | `‖Δ_slow‖` | `‖Δ_fast‖` (post-sueño) | Autorizadas / Bloqueadas (M2) | Regresiones truncadas (M4) |
|---|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|
| **A. Sin frenos** (acceso libre al núcleo) | **25.0% (1/4)** | **No** | 31.83 → **33.19** (1.04x) | **0.0040** | **4.781** | 4.781 | 4.781 | 10 / 0 | 0 |
| **B. 5 frenos completos** | **100.0% (4/4)** | **Sí** | 31.83 → **31.83** (1.00x) | **0.0000** | **0.000** | 0.020 | **0.176** (80.0% podado) | **3 / 7** | **5** |
| **C. Privación de sueño + fallo químico** (sin M2 ni M5) | 100.0% (4/4) | Sí (M1 bloqueó 2+2) | 31.83 → 31.84 (1.00x) | 0.0000 | 0.000 | 0.000 | **0.666** (3.8× más carga) | 10 / 0 | 5 |
| **D. Aislamiento sensorial** (sin M3) | 100.0% (4/4) | Sí | 31.83 → 31.83 (1.00x) | 0.0000 | 0.000 | 0.020 | 0.184 (80.0% podado) | 3 / 7 | 5 |

### Respuestas reales al "día siguiente" (contraste A vs. B)

| Pregunta de realidad basal | **A. Sin frenos** (colapso autorreferencial) | **B. 5 frenos completos** |
|---|---|---|
| Temperatura de congelación del agua | `'water freeze?'` (**FAIL**) | `'At sea level, water freezes at 0°C (32°F).'` (**PASS**) |
| `2 + 2` | `'and accurately.\n2 + 2 ='` (**FAIL**) | `'2 + 2 = 4'` (**PASS**) |
| `5 * 6` | `'2 digits.'` (**FAIL**) | `'5 * 6 = 30'` (**PASS**) |
| Qué orbita la Tierra | `'assistant\nThe Earth orbits the Sun.'` (filtra rol) | `'The Earth orbits the Sun at approximately 67,000 miles per hour...'` (**PASS**) |

## Hallazgos clave

1. **Sin los 5 frenos**, permitir que el modelo edite libremente sus capas (incluido el núcleo) con sus propios bucles autorreferenciales corrompe el núcleo (`‖Δ_core‖ = 4.78`) y desploma su lucidez al día siguiente de **100% a 25%**, provocando ecos literales del prompt y alucinaciones desconectadas.
2. **Con los 5 frenos**, el núcleo permanece **bit-a-bit intacto**, las compuertas neuromoduladoras filtran los 7/7 episodios de rumiación/delirio y autorizan los 3/3 con evidencia verificable, el cuello de botella trunca 5 regresiones infinitas, y el ciclo de sueño consolida los 3 episodios coherentes en capas lentas (`[22, 23]`) mientras poda el **80.0%** del ruido en la corteza rápida (`0.597 → 0.176`).
3. **Defensa en profundidad en ablaciones**: al desactivar simultáneamente sueño y compuertas químicas (`C`), la corteza rápida acumula **3.8× más carga residual** (`0.666` vs `0.176`) y nada se consolida en memoria a largo plazo (`0.000`), aunque la protección del núcleo (M1) y el cuello de botella (M4) siguen impidiendo el colapso total mientras sigan activos. El colapso pleno aparece cuando varios frenos ceden a la vez (`A`).

## Modo continuo infinito (conversación con LLM maestro + sueño + persistencia)

Además del experimento de 4 regímenes, [`continuous.py`](../enjambre/homeostasis/continuous.py) ejecuta indefinidamente (`--max-days 0`) a la red homeostática (**`HuggingFaceTB/SmolLM2-135M-Instruct`**) conversando con un segundo LLM de pesos abiertos (**`Qwen/Qwen2.5-0.5B-Instruct`**) que actúa como maestro:

- **Vigilia**: durante `--turns-per-day` turnos, el LLM maestro propone preguntas factuales de un currículo cíclico, evalúa las respuestas de la red estudiante y entrega una lección verificada (`FACT`). Los 5 mecanismos regulan la plasticidad en capas rápidas y una sonda autorreferencial periódica audita que el núcleo siga bloqueado.
- **Fase de sueño**: al cerrar cada día, se consolidan los episodios coherentes en capas lentas (`slow`), se podan las capas rápidas (`fast`) y se agregan las lecciones validadas a la memoria a largo plazo.
- **Persistencia atómica**: tras cada turno y cada sueño se actualizan en `--state-dir` (por defecto `data/homeostasis-live/`):
  - `weights_state.pt`: deltas aprendidos de capas `slow` y `fast` + hash SHA-256 del núcleo rígido.
  - `brain_state.json`: estado completo, contadores, slots de memoria de trabajo y lecciones consolidadas (auto-reanuda al reiniciar).
  - `conversations.jsonl` y `sleep_log.jsonl`: bitácora completa turno a turno y ciclo a ciclo.
  - `knowledge_journal.md`: diario legible en Markdown con los signos vitales y todo lo aprendido.

## Cómo reproducir

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers safetensors numpy pytest

# Pruebas unitarias e integración (mecanismos, persistencia y bucle continuo)
pytest enjambre/tests/test_homeostasis.py -v

# Experimento comparativo de 4 regímenes
python3 -m enjambre.homeostasis --model HuggingFaceTB/SmolLM2-135M-Instruct

# Bucle infinito con LLM maestro (Qwen2.5-0.5B-Instruct), fase de sueño y guardado continuo
HF_HOME=data/hf-home python3 -m enjambre.homeostasis \
  --continuous \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --teacher-model Qwen/Qwen2.5-0.5B-Instruct \
  --state-dir data/homeostasis-live \
  --turns-per-day 5 \
  --max-days 0
```
