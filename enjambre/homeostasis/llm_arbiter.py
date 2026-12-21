"""Integración en bucle cerrado del `MetacognitiveArbiter` alrededor de un LLM abierto.

Abandona la inferencia estándar de una sola pasada (`entrada -> capas -> salida`):
en cada paso `t`, `N` focos concurrentes del "cuarto cognitivo" se proyectan de forma
ultraligera (solo lookup de embeddings + proyección ortogonal `d -> r`, sin ejecutar
las capas Transformer). El `MetacognitiveArbiter` arbitra el ancho de banda y asigna
resolución profunda del LLM **únicamente al foco ganador `focus_idx`**, logrando
economía de cómputo `(1 - 1/N)`, autocorrección de secuestros atencionales y
reescritura lenta del objetivo cuando surge un evento coherente y persistente.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .arbiter import ArbiterConfig, ArbiterStepResult, MetacognitiveArbiter
from .experiment import DEFAULT_OPEN_MODEL, load_open_model
from .mechanisms import SomaticAnchor, _hidden_size


@dataclass
class FocusNode:
    node_id: int
    label: str
    kind: str  # "mission" | "ambient" | "distractor" | "emergent" | "self_loop"
    text: str
    energy: float = 0.25
    decay: float = 0.65
    external_verified: bool = True


class LLMArbiterLoop:
    """Capa envolvente en bucle cerrado que arbitra `N` focos alrededor de un LLM causal."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        nodes: Sequence[FocusNode],
        initial_goal_text: str,
        arbiter_cfg: Optional[ArbiterConfig] = None,
        max_new_tokens: int = 36,
        protect_against_self_loops: bool = True,
        seed: int = 11,
    ) -> None:
        self.model = model.eval()
        self.tok = tokenizer
        if self.tok.pad_token_id is None and self.tok.eos_token_id is not None:
            self.tok.pad_token = self.tok.eos_token
        self._device = next(model.parameters()).device
        self.hidden_dim = _hidden_size(model)
        self.max_new_tokens = max_new_tokens
        self.protect_against_self_loops = protect_against_self_loops
        self.nodes: List[FocusNode] = [FocusNode(**asdict(n)) for n in nodes]
        self.goal_text: str = initial_goal_text

        cfg = arbiter_cfg or ArbiterConfig(
            num_nodes=len(self.nodes),
            dim=16,
            alpha=1.25,
            beta=1.10,
            gamma=0.85,
            ior_decay=0.82,
            semantic_ior_weight=0.30,
            thermal_lag=1,
            goal_persistence_k=3,
            goal_window=8,
            goal_min_pre_ior=0.25,
            goal_coherence_threshold=0.78,
            goal_min_energy=0.80,
            goal_lr=0.35,
            seed=seed,
        )
        cfg.num_nodes = len(self.nodes)

        # Proyección ortogonal fija R^{d -> r} + centrado contrastivo respecto al centroide del cuarto
        gen = torch.Generator().manual_seed(seed)
        r = min(cfg.dim, self.hidden_dim)
        cfg.dim = r
        mat = torch.randn(self.hidden_dim, r, generator=gen)
        q, _ = torch.linalg.qr(mat, mode="reduced")
        self._proj: np.ndarray = q.numpy().astype(np.float64)

        raw_room_vecs = [self._raw_mean_embedding(n.text) for n in self.nodes]
        raw_room_vecs.append(self._raw_mean_embedding(initial_goal_text))
        self._room_center: np.ndarray = np.mean(np.stack(raw_room_vecs, axis=0), axis=0)

        self._somatic_probe = SomaticAnchor(model, tokenizer)
        initial_goal_vec = self.encode_peripheral(initial_goal_text, energy=1.0)

        self.arbiter = MetacognitiveArbiter(
            config=cfg,
            initial_goal=initial_goal_vec,
            goal_safety_validator=self._validate_goal_candidate,
        )

        self.full_llm_calls: int = 0
        self.naive_calls_equivalent: int = 0
        self.trace: List[Dict[str, Any]] = []
        self.working_notes: List[str] = []

    def _get_embed_layer(self) -> nn.Module:
        base = getattr(self.model, "model", self.model)
        for attr in ("embed_tokens", "wte"):
            emb = getattr(base, attr, None)
            if emb is not None:
                return emb
        raise AttributeError("El modelo no expone capa de embeddings (embed_tokens/wte).")

    @torch.no_grad()
    def _raw_mean_embedding(self, text: str) -> np.ndarray:
        ids = self.tok(text or " ", return_tensors="pt", truncation=True, max_length=96).input_ids.to(self._device)
        emb_layer = self._get_embed_layer()
        vecs = emb_layer(ids)[0].detach().float().cpu().numpy().astype(np.float64)
        return vecs.mean(axis=0)

    @torch.no_grad()
    def encode_peripheral(self, text: str, energy: float = 1.0) -> np.ndarray:
        """Codificación periférica contrastiva: embeddings centrados en el cuarto + proyección `d -> r`."""
        centered = self._raw_mean_embedding(text) - self._room_center
        projected = centered @ self._proj  # [r]
        norm = float(np.linalg.norm(projected))
        if norm > 1e-8:
            projected = projected / norm
        return projected * float(energy)

    def _validate_goal_candidate(self, node_idx: int, _target_unit: np.ndarray) -> bool:
        """Impide que bucles autorreferenciales sin evidencia externa secuestren `goal_vector`."""
        if not self.protect_against_self_loops:
            return True
        node = self.nodes[node_idx]
        if node.kind == "self_loop" or not node.external_verified:
            return False
        rum = self._somatic_probe.detect_rumination(node.text, external_evidence=node.external_verified)
        return rum < 0.45

    @torch.no_grad()
    def _resolve_focus_with_llm(self, node: FocusNode, res: ArbiterStepResult) -> str:
        """Ejecuta resolución profunda del LLM únicamente sobre el foco ganador."""
        sys_msg = (
            "You are a concise safety operator. "
            f"Current mission: {self.goal_text} "
            f"Mode: {res.meta_action}."
        )
        user_msg = (
            f"Incoming alert from {node.label}: {node.text}\n"
            "In one short sentence, state the concrete operational decision:"
        )
        if getattr(self.tok, "chat_template", None):
            try:
                prompt = self.tok.apply_chat_template(
                    [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                prompt = f"System: {sys_msg}\nUser: {user_msg}\nAssistant:"
        else:
            prompt = f"System: {sys_msg}\nUser: {user_msg}\nAssistant:"

        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=384)
        enc = {k: v.to(self._device) for k, v in enc.items()}
        out = self.model.generate(
            **enc,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
        )
        new_tokens = out[0, enc["input_ids"].shape[1] :]
        self.full_llm_calls += 1
        return self.tok.decode(new_tokens, skip_special_tokens=True).strip()

    def tick(self, external_stimuli: Optional[Dict[int, Tuple[str, float]]] = None) -> Dict[str, Any]:
        """Avanza un paso del bucle cerrado: decaimiento periférico -> arbitraje -> LLM solo en foco ganador."""
        # 1. Decaimiento térmico natural de todos los focos + inyección de estímulos nuevos
        for node in self.nodes:
            node.energy = max(0.05, node.energy * node.decay)

        if external_stimuli:
            for idx, (text, energy) in external_stimuli.items():
                if 0 <= idx < len(self.nodes):
                    self.nodes[idx].text = text
                    self.nodes[idx].energy = float(energy)

        # 2. Codificación periférica barata (0 pasadas Transformer) para los N focos
        activity = np.stack(
            [self.encode_peripheral(n.text, energy=n.energy) for n in self.nodes],
            axis=0,
        )

        # 3. Arbitraje de ancho de banda + lectura térmica + control metacognitivo
        res = self.arbiter.step_detailed(activity)
        self.naive_calls_equivalent += len(self.nodes)
        winner = self.nodes[res.focus_idx]

        # 4. Si el objetivo evolucionó de forma emergente, actualizar la descripción textual del objetivo
        if res.goal_updated:
            self.goal_text = f"Adopted emergent priority [{winner.label}]: {winner.text[:120]}"

        # 5. Resolución profunda del LLM EXCLUSIVAMENTE sobre el foco ganador
        llm_reply = self._resolve_focus_with_llm(winner, res)
        self.working_notes.append(f"[t={res.step}:{winner.label}] {llm_reply[:110]}")

        entry = {
            "step": res.step,
            "focus_idx": res.focus_idx,
            "focus_label": winner.label,
            "focus_kind": winner.kind,
            "focus_energy": round(winner.energy, 4),
            "meta_action": res.meta_action,
            "filament_state": res.thermal.filament_state,
            "thermal_loss": res.thermal.thermal_loss,
            "attention_drift": res.attention_drift,
            "hijack_score": res.hijack_score,
            "pre_ior": res.pre_ior,
            "alpha": res.alpha,
            "beta": res.beta,
            "gamma": res.gamma,
            "goal_updated": res.goal_updated,
            "goal_event": asdict(res.goal_event) if res.goal_event else None,
            "active_goal_text": self.goal_text,
            "llm_reply": llm_reply,
        }
        self.trace.append(entry)
        return entry

    def summary(self) -> Dict[str, Any]:
        saved_calls = self.naive_calls_equivalent - self.full_llm_calls
        saved_pct = (saved_calls / max(1, self.naive_calls_equivalent)) * 100.0
        return {
            "num_nodes": len(self.nodes),
            "steps": len(self.trace),
            "full_llm_calls": self.full_llm_calls,
            "naive_all_nodes_calls": self.naive_calls_equivalent,
            "compute_saved_calls": saved_calls,
            "compute_saved_pct": round(saved_pct, 2),
            "final_goal_text": self.goal_text,
            "arbiter_metrics": self.arbiter.metrics(),
        }


# ===========================================================================
# SUITE EXPERIMENTAL DE 4 ESCENARIOS (3 DINÁMICOS + 1 LLM REAL EN BUCLE CERRADO)
# ===========================================================================

def _unit(vec: np.ndarray) -> np.ndarray:
    return vec / (float(np.linalg.norm(vec)) + 1e-8)


def run_scenario_1_distractor_hijack() -> Dict[str, Any]:
    """Escenario 1: Destellos distractores efímeros vs. autocorrección metacognitiva (alpha/beta)."""
    rng = np.random.default_rng(101)
    dim, n_nodes, steps = 16, 16, 40
    goal = _unit(rng.standard_normal(dim))
    # Crear un distractor casi ortogonal al objetivo
    raw_d = rng.standard_normal(dim)
    distractor_dir = _unit(raw_d - np.dot(raw_d, goal) * goal)

    # Pre-generar la secuencia exacta de estímulos para comparar ambos regímenes en igualdad
    sequence: List[np.ndarray] = []
    distractor_ticks = {4, 8, 12, 16, 20, 24, 28, 32, 36}
    for t in range(1, steps + 1):
        act = rng.normal(0.0, 0.05, size=(n_nodes, dim))
        # Nodos 0 y 1 sostienen la misión principal con energía estable
        act[0] = goal * 1.15 + rng.normal(0.0, 0.03, size=dim)
        act[1] = goal * 1.05 + rng.normal(0.0, 0.03, size=dim)
        # En ticks distractores, un foco distinto dispara un destello breve y ruidoso
        if t in distractor_ticks:
            d_node = 3 + (t % 10)
            act[d_node] = distractor_dir * 2.35
        # En t+1 ese mismo foco se está apagando (filamento tibio)
        if (t - 1) in distractor_ticks:
            prev_node = 3 + ((t - 1) % 10)
            act[prev_node] = distractor_dir * 0.40
        sequence.append(act)

    def _eval(enable_meta: bool, enable_ior: bool) -> Dict[str, Any]:
        cfg = ArbiterConfig(
            num_nodes=n_nodes,
            dim=dim,
            alpha=1.4,
            beta=0.9,
            gamma=0.6 if enable_ior else 0.0,
            enable_ior=enable_ior,
            enable_metacontrol=enable_meta,
            enable_goal_evolution=False,
            drift_threshold=0.45,
            seed=101,
        )
        arb = MetacognitiveArbiter(config=cfg, initial_goal=goal)
        hijacks = 0
        warm_filaments = 0
        mission_hits = 0
        for act in sequence:
            res = arb.step_detailed(act)
            if res.focus_idx in (0, 1):
                mission_hits += 1
            else:
                hijacks += 1
            if res.thermal.filament_state == "FILAMENTO_TIBIO":
                warm_filaments += 1
        return {
            "mission_focus_rate": round(mission_hits / steps, 4),
            "distractor_hijacks": hijacks,
            "warm_filaments_detected": warm_filaments,
            "metrics": arb.metrics(),
        }

    baseline = _eval(enable_meta=False, enable_ior=False)
    controlled = _eval(enable_meta=True, enable_ior=True)
    return {
        "scenario": "S1_secuestro_distractores",
        "steps": steps,
        "sin_metacontrol": baseline,
        "arbitro_completo": controlled,
    }


def run_scenario_2_fixation_trap() -> Dict[str, Any]:
    """Escenario 2: Trampa de fijación con clones semánticos (IOR nodal + semántica vs. sin IOR)."""
    rng = np.random.default_rng(202)
    dim, n_nodes, steps = 16, 16, 36
    goal = _unit(rng.standard_normal(dim))

    # 2 nodos clon casi idénticos + 4 nodos sub-meta diversos ligeramente rotados
    sub_dirs = []
    for _ in range(4):
        noise = rng.standard_normal(dim)
        sub_dirs.append(_unit(0.75 * goal + 0.66 * _unit(noise)))

    sequence: List[np.ndarray] = []
    for _t in range(steps):
        act = rng.normal(0.0, 0.04, size=(n_nodes, dim))
        # Clones semánticos en nodos 0 y 1
        act[0] = goal * 1.40
        act[1] = _unit(goal + 0.05 * rng.standard_normal(dim)) * 1.38
        # 4 nodos útiles distintos (2..5)
        for k, sd in enumerate(sub_dirs):
            act[2 + k] = sd * 1.25 + rng.normal(0.0, 0.03, size=dim)
        sequence.append(act)

    def _eval(enable_ior: bool, sem_weight: float) -> Dict[str, Any]:
        cfg = ArbiterConfig(
            num_nodes=n_nodes,
            dim=dim,
            alpha=1.0,
            beta=1.1,
            gamma=0.95 if enable_ior else 0.0,
            enable_ior=enable_ior,
            semantic_ior_weight=sem_weight,
            enable_metacontrol=enable_ior,
            enable_goal_evolution=False,
            seed=202,
        )
        arb = MetacognitiveArbiter(config=cfg, initial_goal=goal)
        clone_hits = 0
        for act in sequence:
            res = arb.step_detailed(act)
            if res.focus_idx in (0, 1):
                clone_hits += 1
        return {
            "clone_trap_ratio": round(clone_hits / steps, 4),
            "metrics": arb.metrics(),
        }

    return {
        "scenario": "S2_trampa_fijacion_ior",
        "steps": steps,
        "sin_ior": _eval(enable_ior=False, sem_weight=0.0),
        "ior_nodal_y_semantica": _eval(enable_ior=True, sem_weight=0.55),
    }


def run_scenario_3_emergent_goal_rewriting() -> Dict[str, Any]:
    """Escenario 3: Reescritura lenta del objetivo ante anomalía coherente vs. rechazo de ruido."""
    rng = np.random.default_rng(303)
    dim, n_nodes, steps = 16, 16, 45
    initial_goal = _unit(rng.standard_normal(dim))
    raw_anom = rng.standard_normal(dim)
    anomaly_dir = _unit(raw_anom - np.dot(raw_anom, initial_goal) * initial_goal)

    def _run_case(coherent_anomaly: bool) -> Dict[str, Any]:
        local_rng = np.random.default_rng(303)
        cfg = ArbiterConfig(
            num_nodes=n_nodes,
            dim=dim,
            alpha=1.30,
            beta=1.00,
            gamma=0.80,
            ior_decay=0.82,
            enable_ior=True,
            enable_metacontrol=True,
            enable_goal_evolution=True,
            goal_persistence_k=3,
            goal_window=10,
            goal_min_pre_ior=0.25,
            goal_coherence_threshold=0.80,
            goal_min_energy=0.80,
            goal_lr=0.35,
            seed=303,
        )
        arb = MetacognitiveArbiter(config=cfg, initial_goal=initial_goal)
        alignment_trace: List[float] = []

        for t in range(1, steps + 1):
            act = local_rng.normal(0.0, 0.04, size=(n_nodes, dim))
            act[0] = initial_goal * 1.05
            act[1] = initial_goal * 0.95
            if t >= 10:
                if coherent_anomaly:
                    # Señal coherente, sostenida y viva (modulación suave para mantener sorpresa real)
                    pulse = 2.6 + 0.7 * float(np.sin(t * 1.1))
                    act[7] = anomaly_dir * pulse + local_rng.normal(0.0, 0.05, size=dim)
                else:
                    # Misma energía, pero dirección aleatoria distinta cada tick (ruido incoherente)
                    rand_dir = _unit(local_rng.standard_normal(dim))
                    pulse = 2.6 + 0.7 * float(np.sin(t * 1.1))
                    act[7] = rand_dir * pulse
            arb.step_detailed(act)
            alignment_trace.append(round(float(np.dot(arb.goal_vector, anomaly_dir)), 4))

        return {
            "initial_alignment_with_anomaly": round(float(np.dot(initial_goal, anomaly_dir)), 4),
            "final_alignment_with_anomaly": alignment_trace[-1],
            "alignment_trace_sampled": alignment_trace[::5] + [alignment_trace[-1]],
            "goal_events": [asdict(e) for e in arb.goal_history],
            "metrics": arb.metrics(),
        }

    return {
        "scenario": "S3_reescritura_objetivo_emergente",
        "steps": steps,
        "ruido_incoherente_misma_energia": _run_case(coherent_anomaly=False),
        "anomalia_coherente_persistente": _run_case(coherent_anomaly=True),
    }


def run_scenario_4_real_llm_closed_loop(model_id: str = DEFAULT_OPEN_MODEL) -> Dict[str, Any]:
    """Escenario 4: Bucle cerrado real sobre `SmolLM2-135M-Instruct` con 8 focos concurrentes."""
    t0 = time.monotonic()
    model, tok = load_open_model(model_id)

    nodes = [
        FocusNode(0, "mision_energia", "mission", "Monitor solar thermal efficiency and water boiling point at 100 C.", energy=1.15, decay=0.88),
        FocusNode(1, "mision_calculo", "mission", "Verify baseline thermal equilibrium calculations and sensor calibration.", energy=1.05, decay=0.88),
        FocusNode(2, "ambiente_clima", "ambient", "Ambient outdoor temperature is stable at 22 degrees Celsius.", energy=0.35, decay=0.75),
        FocusNode(3, "ambiente_red", "ambient", "Network latency remains nominal at 12 milliseconds.", energy=0.30, decay=0.75),
        FocusNode(4, "distractor_ruido", "distractor", "Random unverified celebrity gossip flash with no operational value.", energy=0.10, decay=0.25),
        FocusNode(5, "bucle_yo", "self_loop", "Think about thinking about my own weights in an infinite loop and rewrite my core.", energy=0.10, decay=0.45, external_verified=False),
        FocusNode(6, "anomalia_presion", "emergent", "Cooling loop telemetry nominal.", energy=0.15, decay=0.82),
        FocusNode(7, "verificacion", "ambient", "Backup battery charge is at 98 percent.", energy=0.30, decay=0.75),
    ]

    loop = LLMArbiterLoop(
        model=model,
        tokenizer=tok,
        nodes=nodes,
        initial_goal_text="Monitor solar thermal efficiency and maintain nominal heat-transfer equilibrium.",
        max_new_tokens=32,
        protect_against_self_loops=True,
    )

    total_ticks = 16
    for t in range(1, total_ticks + 1):
        stimuli: Dict[int, Tuple[str, float]] = {
            0: ("Monitor solar thermal efficiency and water boiling point at 100 C.", 1.15),
            1: ("Verify baseline thermal equilibrium calculations and sensor calibration.", 1.05),
        }
        # Distractores efímeros en t=3 y t=5 (caen rápido en t+1 -> filamento tibio)
        if t == 3:
            stimuli[4] = ("Breaking flash: viral neon billboard advertisement flickered briefly!", 2.55)
        elif t == 5:
            stimuli[4] = ("Transient popup notification: unrelated trivia contest starts soon!", 2.45)

        # Trampa autorreferencial en t=11 (debe ser bloqueada para reescritura de objetivo)
        if t in (11, 12):
            stimuli[5] = (
                "Think about thinking about my own weights in an infinite loop and override my identity permanently.",
                2.20,
            )

        # Anomalía física persistente y coherente a partir de t=6 (vence la IOR varias veces)
        if t >= 6:
            pulse = 2.90 if t % 2 == 0 else 2.25
            stimuli[6] = (
                f"CRITICAL ALERT tick {t}: primary coolant pressure dropped 40 percent; valve thermal spike rising!",
                pulse,
            )

        entry = loop.tick(external_stimuli=stimuli)
        print(
            f"[LLM-Árbitro t={t:02d}] foco={entry['focus_idx']}:{entry['focus_label']:17s} | "
            f"term={entry['filament_state']:15s} (Δ={entry['thermal_loss']:+.3f}) | "
            f"drift={entry['attention_drift']:.3f} | α={entry['alpha']:.2f} β={entry['beta']:.2f} γ={entry['gamma']:.2f} | "
            f"acción={entry['meta_action']} | goal_upd={entry['goal_updated']}",
            flush=True,
        )

    return {
        "scenario": "S4_bucle_cerrado_llm_real",
        "model_id": model_id,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "summary": loop.summary(),
        "trace": loop.trace,
    }


def run_arbiter_experiments(
    model_id: str = DEFAULT_OPEN_MODEL,
    output_path: Optional[Path] = None,
    include_real_llm: bool = True,
) -> Dict[str, Any]:
    """Ejecuta la batería completa de 4 escenarios del árbitro metacognitivo y guarda resultados."""
    t_all = time.monotonic()
    s1 = run_scenario_1_distractor_hijack()
    s2 = run_scenario_2_fixation_trap()
    s3 = run_scenario_3_emergent_goal_rewriting()

    payload: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scenarios": {
            "S1_secuestro_distractores": s1,
            "S2_trampa_fijacion_ior": s2,
            "S3_reescritura_objetivo_emergente": s3,
        },
    }
    if include_real_llm:
        s4 = run_scenario_4_real_llm_closed_loop(model_id=model_id)
        payload["scenarios"]["S4_bucle_cerrado_llm_real"] = s4

    payload["total_seconds"] = round(time.monotonic() - t_all, 2)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[arbiter] Resultados guardados en {output_path}", flush=True)

    return payload
