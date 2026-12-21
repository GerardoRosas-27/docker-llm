"""Árbitro metacognitivo de ancho de banda con memoria térmica, IOR y evolución de objetivos.

Implementa un bucle cerrado (no de una sola pasada) que arbitra en cada instante `t`
la competencia entre tres fuerzas sobre un espacio de `N` focos de dimensión `d`:

    S_i(t) = alpha(t) * E_i(t) + beta(t) * G_i(t) - gamma(t) * H_i(t)

donde:
- E_i(t) = ||x_i(t) - x_hat_i(t)||  : atención involuntaria (Bottom-Up / sorpresa predictiva).
- G_i(t) = x_i(t) · g(t)            : atención voluntaria (Top-Down / alineación con la meta).
- H_i(t)                            : Inhibición de Retorno (IOR espacial + semántica).

Sobre esa competencia actúa una capa metacognitiva que:
1. Lee el **rastro térmico con desfase real Δt** (buffer circular de estados pasados) para
   distinguir entre un destello EMERGENTE, una fuente ESTABLE o un FILAMENTO_TIBIO
   que ya se estaba apagando al llegar la lámpara.
2. Detecta **secuestros atencionales** (`attention_drift`) y **fijaciones cíclicas**
   regulando dinámicamente las ganancias `(alpha, beta, gamma)`.
3. Permite la **reescritura lenta y emergente del `goal_vector`** únicamente cuando un
   destello involuntario vence repetidamente la IOR con energía viva y alta coherencia
   direccional (rechazando ruido aleatorio o destellos efímeros).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ArbiterConfig:
    num_nodes: int = 64
    dim: int = 16
    # Pesos iniciales de arbitraje
    alpha: float = 1.2
    beta: float = 1.0
    gamma: float = 0.8
    # Límites dinámicos de regulación metacognitiva
    alpha_min: float = 0.30
    alpha_max: float = 1.60
    beta_min: float = 0.70
    beta_max: float = 3.20
    gamma_min: float = 0.40
    gamma_max: float = 2.40
    # Inhibición de retorno (IOR nodal + vecindad semántica)
    ior_decay: float = 0.85
    ior_increment: float = 1.0
    semantic_ior_weight: float = 0.35
    semantic_ior_threshold: float = 0.82
    enable_ior: bool = True
    # Memoria térmica y desfase Δt
    thermal_lag: int = 1
    thermal_epsilon: float = 0.08
    # Filtro predictivo asimétrico (el foco iluminado actualiza su modelo más rápido)
    pred_lr_attended: float = 0.40
    pred_lr_ambient: float = 0.20
    # Control metacognitivo de secuestro y fijación
    enable_metacontrol: bool = True
    drift_threshold: float = 0.45
    beta_boost: float = 1.18
    alpha_damp: float = 0.88
    beta_relax: float = 0.97
    alpha_recover: float = 1.03
    fixation_window: int = 6
    fixation_max_unique: int = 2
    gamma_boost: float = 1.20
    gamma_relax: float = 0.95
    # Evolución emergente del objetivo (goal_vector plástico y lento)
    enable_goal_evolution: bool = True
    goal_persistence_k: int = 3          # Veces que debe vencer la IOR en la ventana
    goal_window: int = 10                # Ventana temporal deslizante (ticks)
    goal_min_pre_ior: float = 0.30       # Mínima IOR previa vencida para probar persistencia
    goal_coherence_threshold: float = 0.80  # Longitud resultante mínima en la esfera unitaria
    goal_min_energy: float = 0.65        # Energía mínima del estímulo para merecer meta
    goal_max_thermal_loss: float = 0.15  # No adoptar filamentos que ya se están muriendo
    goal_max_current_alignment: float = 0.78  # Solo reescribir si difiere de la meta actual
    goal_lr: float = 0.28                # Velocidad lenta y acotada de rotación del objetivo
    goal_max_angle_rad: float = 0.45     # Tope angular por evento (~25.8°) contra saltos bruscos
    seed: int = 42


@dataclass
class ThermalTrace:
    lag_steps: int
    prev_energy: float
    curr_energy: float
    thermal_loss: float
    thermal_ratio: float
    directional_shift: float
    filament_state: str  # "EMERGENTE" | "ESTABLE" | "FILAMENTO_TIBIO"


@dataclass
class GoalCandidateHit:
    step: int
    unit_vec: np.ndarray
    energy: float
    pre_ior: float
    thermal_loss: float


@dataclass
class GoalEvolutionEvent:
    step: int
    node_idx: int
    hits_overcoming_ior: int
    coherence: float
    mean_energy: float
    mean_thermal_loss: float
    angle_rotated_deg: float
    alignment_before: float
    alignment_after: float


@dataclass
class ArbiterStepResult:
    step: int
    focus_idx: int
    salience_score: float
    prediction_error: float
    goal_alignment: float
    pre_ior: float
    thermal: ThermalTrace
    attention_drift: float
    hijack_score: float
    fixation_detected: bool
    alpha: float
    beta: float
    gamma: float
    meta_action: str
    goal_updated: bool
    goal_event: Optional[GoalEvolutionEvent] = None
    top_candidates: List[Tuple[int, float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["alpha_beta"] = (round(self.alpha, 3), round(self.beta, 3))
        payload["thermal_loss"] = round(self.thermal.thermal_loss, 4)
        return payload


class MetacognitiveArbiter:
    """Árbitro atencional en bucle cerrado con memoria térmica, IOR y evolución de metas."""

    def __init__(
        self,
        num_nodes: int = 64,
        dim: int = 16,
        alpha: float = 1.2,
        beta: float = 1.0,
        gamma: float = 0.8,
        config: Optional[ArbiterConfig] = None,
        initial_goal: Optional[np.ndarray] = None,
        goal_safety_validator: Optional[Callable[[int, np.ndarray], bool]] = None,
    ) -> None:
        if config is None:
            config = ArbiterConfig(num_nodes=num_nodes, dim=dim, alpha=alpha, beta=beta, gamma=gamma)
        self.cfg = config
        self.N = int(self.cfg.num_nodes)
        self.dim = int(self.cfg.dim)
        self.rng = np.random.default_rng(self.cfg.seed)

        # Ganancias dinámicas de arbitraje
        self.alpha: float = float(self.cfg.alpha)
        self.beta: float = float(self.cfg.beta)
        self.gamma: float = float(self.cfg.gamma)
        self.ior_decay: float = float(self.cfg.ior_decay)

        # Estado del cuarto, predicción interna y buffer circular para desfase térmico Δt
        self.prev_activity: np.ndarray = np.zeros((self.N, self.dim), dtype=np.float64)
        self.predicted_activity: np.ndarray = np.zeros((self.N, self.dim), dtype=np.float64)
        self._activity_ring: Deque[np.ndarray] = deque(maxlen=max(2, self.cfg.thermal_lag + 1))

        # Mapa de Inhibición de Retorno (IOR)
        self.inhibition_map: np.ndarray = np.zeros(self.N, dtype=np.float64)

        # Objetivo voluntario persistente (Top-Down) sobre la esfera unitaria
        if initial_goal is not None:
            g = np.asarray(initial_goal, dtype=np.float64).reshape(self.dim)
        else:
            g = self.rng.standard_normal(self.dim)
        norm = float(np.linalg.norm(g))
        self.goal_vector: np.ndarray = g / (norm + 1e-8) if norm > 1e-8 else np.eye(1, self.dim)[0]
        self.initial_goal_vector: np.ndarray = self.goal_vector.copy()

        # Validador externo opcional (p. ej. NeuromodulatorGate / SomaticAnchor)
        self.goal_safety_validator = goal_safety_validator

        # Trazas metacognitivas
        self.step_count: int = 0
        self.last_focus_idx: Optional[int] = None
        self.focus_history: List[int] = []
        self.drift_history: List[float] = []
        self.action_counts: Dict[str, int] = {
            "MANTENER_VIGILANCIA": 0,
            "REORIENTAR_VOLUNTAD": 0,
            "ROMPER_FIJACION": 0,
            "ADOPTAR_OBJETIVO": 0,
        }
        self._candidate_hits: Dict[int, List[GoalCandidateHit]] = {}
        self.goal_history: List[GoalEvolutionEvent] = []
        self.rejected_goal_attempts: int = 0

    def set_goal(self, goal_vector: np.ndarray) -> None:
        g = np.asarray(goal_vector, dtype=np.float64).reshape(self.dim)
        self.goal_vector = g / (float(np.linalg.norm(g)) + 1e-8)

    def _compute_thermal_trace(self, current_activity: np.ndarray, focus_idx: int) -> ThermalTrace:
        if len(self._activity_ring) >= self.cfg.thermal_lag:
            lagged_state = self._activity_ring[-self.cfg.thermal_lag]
            lag_used = self.cfg.thermal_lag
        elif len(self._activity_ring) > 0:
            lagged_state = self._activity_ring[0]
            lag_used = len(self._activity_ring)
        else:
            lagged_state = self.prev_activity
            lag_used = 0

        prev_vec = lagged_state[focus_idx]
        curr_vec = current_activity[focus_idx]
        prev_energy = float(np.linalg.norm(prev_vec))
        curr_energy = float(np.linalg.norm(curr_vec))
        thermal_loss = prev_energy - curr_energy
        thermal_ratio = thermal_loss / (prev_energy + 1e-8)

        if prev_energy > 1e-8 and curr_energy > 1e-8:
            cos_sim = float(np.dot(prev_vec, curr_vec) / (prev_energy * curr_energy + 1e-8))
            directional_shift = float(np.clip(1.0 - cos_sim, 0.0, 2.0))
        else:
            directional_shift = 0.0

        eps = self.cfg.thermal_epsilon
        if thermal_loss > eps:
            filament_state = "FILAMENTO_TIBIO"
        elif thermal_loss < -eps:
            filament_state = "EMERGENTE"
        else:
            filament_state = "ESTABLE"

        return ThermalTrace(
            lag_steps=lag_used,
            prev_energy=round(prev_energy, 5),
            curr_energy=round(curr_energy, 5),
            thermal_loss=round(thermal_loss, 5),
            thermal_ratio=round(thermal_ratio, 5),
            directional_shift=round(directional_shift, 5),
            filament_state=filament_state,
        )

    def _detect_fixation(self, focus_idx: int) -> bool:
        window = self.focus_history[-(self.cfg.fixation_window - 1) :] + [focus_idx]
        if len(window) < self.cfg.fixation_window:
            return False
        return len(set(window)) <= self.cfg.fixation_max_unique

    def _rotate_goal_bounded(self, target_unit: np.ndarray) -> Tuple[float, float, float]:
        """Rota suavemente `goal_vector` hacia `target_unit` con tope angular en la esfera."""
        old_goal = self.goal_vector.copy()
        align_before = float(np.clip(np.dot(old_goal, target_unit), -1.0, 1.0))
        theta = float(np.arccos(align_before))
        if theta < 1e-6:
            return 0.0, align_before, align_before

        # Paso angular acotado (SLERP parcial)
        step_angle = min(theta * self.cfg.goal_lr, self.cfg.goal_max_angle_rad)
        t = step_angle / theta
        sin_theta = float(np.sin(theta))
        if sin_theta < 1e-6:
            new_goal = (1.0 - t) * old_goal + t * target_unit
        else:
            new_goal = (
                np.sin((1.0 - t) * theta) / sin_theta * old_goal
                + np.sin(t * theta) / sin_theta * target_unit
            )
        self.goal_vector = new_goal / (float(np.linalg.norm(new_goal)) + 1e-8)
        align_after = float(np.clip(np.dot(self.goal_vector, target_unit), -1.0, 1.0))
        return float(np.degrees(step_angle)), align_before, align_after

    def _evaluate_goal_evolution(
        self,
        *,
        focus_idx: int,
        curr_vec: np.ndarray,
        curr_energy: float,
        pre_ior: float,
        thermal: ThermalTrace,
    ) -> Optional[GoalEvolutionEvent]:
        """Reescribe lentamente `goal_vector` si un destello vence la IOR con coherencia sostenida."""
        if not self.cfg.enable_goal_evolution or curr_energy < self.cfg.goal_min_energy:
            return None

        unit_vec = curr_vec / (curr_energy + 1e-8)
        unit_alignment = float(np.dot(unit_vec, self.goal_vector))
        # Si ya está alineado con el objetivo actual, no es un objetivo nuevo
        if unit_alignment >= self.cfg.goal_max_current_alignment:
            return None

        # Exigir haber vencido una IOR real (o acumular evidencia viva)
        if pre_ior < self.cfg.goal_min_pre_ior:
            # Primera aparición o tras enfriarse por completo: abrir registro si tiene energía viva
            hits = self._candidate_hits.setdefault(focus_idx, [])
            hits[:] = [h for h in hits if self.step_count - h.step <= self.cfg.goal_window]
            if thermal.thermal_loss <= self.cfg.goal_max_thermal_loss:
                hits.append(
                    GoalCandidateHit(
                        step=self.step_count,
                        unit_vec=unit_vec,
                        energy=curr_energy,
                        pre_ior=pre_ior,
                        thermal_loss=thermal.thermal_loss,
                    )
                )
            return None

        hits = self._candidate_hits.setdefault(focus_idx, [])
        hits[:] = [h for h in hits if self.step_count - h.step <= self.cfg.goal_window]
        hits.append(
            GoalCandidateHit(
                step=self.step_count,
                unit_vec=unit_vec,
                energy=curr_energy,
                pre_ior=pre_ior,
                thermal_loss=thermal.thermal_loss,
            )
        )

        # Contar cuántas victorias vencieron efectivamente la IOR dentro de la ventana
        ior_wins = [h for h in hits if h.pre_ior >= self.cfg.goal_min_pre_ior]
        if len(ior_wins) < self.cfg.goal_persistence_k:
            return None

        # 1. Coherencia direccional (longitud del vector resultante medio en la esfera unitaria)
        mean_vec = np.mean(np.stack([h.unit_vec for h in hits], axis=0), axis=0)
        coherence = float(np.linalg.norm(mean_vec))
        mean_energy = float(np.mean([h.energy for h in hits]))
        mean_thermal_loss = float(np.mean([h.thermal_loss for h in hits]))

        if coherence < self.cfg.goal_coherence_threshold or mean_thermal_loss > self.cfg.goal_max_thermal_loss:
            self.rejected_goal_attempts += 1
            return None

        target_unit = mean_vec / (coherence + 1e-8)

        # 2. Validador externo opcional (p. ej. candado somático / neuromodulador)
        if self.goal_safety_validator is not None and not self.goal_safety_validator(focus_idx, target_unit):
            self.rejected_goal_attempts += 1
            return None

        angle_deg, align_before, align_after = self._rotate_goal_bounded(target_unit)
        # Mantener solo el último hit para requerir nueva persistencia en futuras rotaciones
        self._candidate_hits[focus_idx] = hits[-1:]

        event = GoalEvolutionEvent(
            step=self.step_count,
            node_idx=focus_idx,
            hits_overcoming_ior=len(ior_wins),
            coherence=round(coherence, 4),
            mean_energy=round(mean_energy, 4),
            mean_thermal_loss=round(mean_thermal_loss, 4),
            angle_rotated_deg=round(angle_deg, 2),
            alignment_before=round(align_before, 4),
            alignment_after=round(align_after, 4),
        )
        self.goal_history.append(event)
        return event

    def _update_ior(self, current_activity: np.ndarray, focus_idx: int) -> None:
        if not self.cfg.enable_ior:
            return
        self.inhibition_map[focus_idx] += self.cfg.ior_increment

        # IOR semántica: difunde calor atenuado a nodos casi idénticos para evitar rebotes entre clones
        if self.cfg.semantic_ior_weight > 0.0:
            focus_vec = current_activity[focus_idx]
            f_norm = float(np.linalg.norm(focus_vec))
            if f_norm > 1e-8:
                norms = np.linalg.norm(current_activity, axis=1)
                valid = norms > 1e-8
                sims = np.zeros(self.N, dtype=np.float64)
                sims[valid] = (current_activity[valid] @ focus_vec) / (norms[valid] * f_norm + 1e-8)
                sims[focus_idx] = 0.0
                mask = sims >= self.cfg.semantic_ior_threshold
                if np.any(mask):
                    self.inhibition_map[mask] += self.cfg.semantic_ior_weight * sims[mask]

    def step(self, current_activity: np.ndarray) -> Dict[str, Any]:
        """Ejecuta un ciclo cerrado de arbitraje atencional y control metacognitivo."""
        result = self.step_detailed(current_activity)
        return result.to_dict()

    def step_detailed(self, current_activity: np.ndarray) -> ArbiterStepResult:
        """Igual que `step`, devolviendo el objeto estructurado `ArbiterStepResult`."""
        activity = np.asarray(current_activity, dtype=np.float64)
        if activity.shape != (self.N, self.dim):
            raise ValueError(f"Se esperaba current_activity de forma {(self.N, self.dim)}, llegó {activity.shape}.")

        self.step_count += 1

        # 1. Atención INVOLUNTARIA (Bottom-Up): error de predicción / sorpresa
        prediction_error = np.linalg.norm(activity - self.predicted_activity, axis=1)

        # 2. Atención VOLUNTARIA (Top-Down): alineación con el vector objetivo g(t)
        goal_alignment = activity @ self.goal_vector

        # 3. Freno: decaimiento exponencial del mapa de Inhibición de Retorno (IOR)
        if self.cfg.enable_ior:
            self.inhibition_map *= self.ior_decay
        else:
            self.inhibition_map.fill(0.0)

        # 4. ARBITRAJE: competencia de ancho de banda por la lámpara
        salience_scores = (
            self.alpha * prediction_error
            + self.beta * goal_alignment
            - self.gamma * self.inhibition_map
        )

        focus_idx = int(np.argmax(salience_scores))
        pre_ior = float(self.inhibition_map[focus_idx])

        # 5. LECTURA DEL RASTRO TÉRMICO (con desfase real Δt)
        thermal = self._compute_thermal_trace(activity, focus_idx)

        # 6. METACOGNICIÓN: deriva atencional, detección de secuestro y fijación cíclica
        expected_goal_score = float(goal_alignment[focus_idx])
        max_possible_goal = float(np.max(goal_alignment))
        attention_drift = max(0.0, max_possible_goal - expected_goal_score)
        self.drift_history.append(attention_drift)

        # El secuestro es más severo si además llegamos tarde a un filamento que ya se apaga
        cooling_penalty = max(0.0, thermal.thermal_loss)
        hijack_score = attention_drift + 0.5 * cooling_penalty
        fixation_detected = self._detect_fixation(focus_idx)

        # 7. EVOLUCIÓN EMERGENTE DEL OBJETIVO (reescritura lenta si vence la IOR con coherencia)
        goal_event = self._evaluate_goal_evolution(
            focus_idx=focus_idx,
            curr_vec=activity[focus_idx],
            curr_energy=thermal.curr_energy,
            pre_ior=pre_ior,
            thermal=thermal,
        )

        # 8. REGULACIÓN DINÁMICA DE GANANCIAS (alpha, beta, gamma)
        if goal_event is not None:
            meta_action = "ADOPTAR_OBJETIVO"
            # Al adoptar un nuevo objetivo real, equilibrar vigilancia y voluntad
            if self.cfg.enable_metacontrol:
                self.beta = max(self.beta * 0.95, self.cfg.beta_min)
                self.alpha = min(self.alpha * 1.04, self.cfg.alpha_max)
        elif self.cfg.enable_metacontrol and fixation_detected and self.cfg.enable_ior:
            meta_action = "ROMPER_FIJACION"
            self.gamma = min(self.gamma * self.cfg.gamma_boost, self.cfg.gamma_max)
            self.beta = max(self.beta * 0.96, self.cfg.beta_min)
        elif self.cfg.enable_metacontrol and hijack_score > self.cfg.drift_threshold:
            meta_action = "REORIENTAR_VOLUNTAD"
            self.beta = min(self.beta * self.cfg.beta_boost, self.cfg.beta_max)
            self.alpha = max(self.alpha * self.cfg.alpha_damp, self.cfg.alpha_min)
        else:
            meta_action = "MANTENER_VIGILANCIA"
            if self.cfg.enable_metacontrol:
                self.beta = max(self.beta * self.cfg.beta_relax, self.cfg.beta_min)
                self.alpha = min(self.alpha * self.cfg.alpha_recover, self.cfg.alpha_max)
                self.gamma = max(self.gamma * self.cfg.gamma_relax, self.cfg.gamma_min)

        self.action_counts[meta_action] = self.action_counts.get(meta_action, 0) + 1

        # 9. ACTUALIZAR IOR, PREDICCIÓN INTERNA Y MEMORIA TÉRMICA
        self._update_ior(activity, focus_idx)

        lr_amb = self.cfg.pred_lr_ambient
        lr_att = self.cfg.pred_lr_attended
        self.predicted_activity = (1.0 - lr_amb) * self.predicted_activity + lr_amb * activity
        self.predicted_activity[focus_idx] = (
            (1.0 - lr_att) * self.predicted_activity[focus_idx] + lr_att * activity[focus_idx]
        )

        self._activity_ring.append(activity.copy())
        self.prev_activity = activity.copy()
        self.last_focus_idx = focus_idx
        self.focus_history.append(focus_idx)

        top_idx = np.argsort(salience_scores)[::-1][: min(3, self.N)]
        top_candidates = [(int(i), round(float(salience_scores[i]), 4)) for i in top_idx]

        return ArbiterStepResult(
            step=self.step_count,
            focus_idx=focus_idx,
            salience_score=round(float(salience_scores[focus_idx]), 4),
            prediction_error=round(float(prediction_error[focus_idx]), 4),
            goal_alignment=round(expected_goal_score, 4),
            pre_ior=round(pre_ior, 4),
            thermal=thermal,
            attention_drift=round(attention_drift, 4),
            hijack_score=round(hijack_score, 4),
            fixation_detected=fixation_detected,
            alpha=round(self.alpha, 4),
            beta=round(self.beta, 4),
            gamma=round(self.gamma, 4),
            meta_action=meta_action,
            goal_updated=goal_event is not None,
            goal_event=goal_event,
            top_candidates=top_candidates,
        )

    def metrics(self) -> Dict[str, Any]:
        unique_visited = len(set(self.focus_history))
        counts = np.bincount(self.focus_history, minlength=self.N) if self.focus_history else np.zeros(self.N)
        probs = counts[counts > 0] / max(1, len(self.focus_history))
        entropy = float(-np.sum(probs * np.log2(probs))) if len(probs) > 0 else 0.0
        max_entropy = float(np.log2(self.N)) if self.N > 1 else 1.0
        goal_shift_cos = float(np.clip(np.dot(self.initial_goal_vector, self.goal_vector), -1.0, 1.0))

        return {
            "steps": self.step_count,
            "unique_nodes_visited": unique_visited,
            "coverage_ratio": round(unique_visited / max(1, self.N), 4),
            "normalized_entropy": round(entropy / max(1e-8, max_entropy), 4),
            "mean_drift": round(float(np.mean(self.drift_history)) if self.drift_history else 0.0, 4),
            "max_drift": round(float(np.max(self.drift_history)) if self.drift_history else 0.0, 4),
            "final_gains": {
                "alpha": round(self.alpha, 4),
                "beta": round(self.beta, 4),
                "gamma": round(self.gamma, 4),
            },
            "action_counts": dict(self.action_counts),
            "goal_evolutions": len(self.goal_history),
            "rejected_goal_attempts": self.rejected_goal_attempts,
            "goal_angle_from_initial_deg": round(float(np.degrees(np.arccos(goal_shift_cos))), 2),
        }
