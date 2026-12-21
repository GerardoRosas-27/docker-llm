"""Ejecución prolongada (p. ej. 8 horas) + batería científica de análisis de metacognición.

Integra en un solo bucle cerrado y persistente:
- `HomeostaticBrain` (los 5 mecanismos biológicos M1–M5 sobre `SmolLM2-135M-Instruct`),
- `MetacognitiveArbiter` (arbitraje de ancho de banda, memoria térmica Δt, IOR nodal+semántica,
  autocontrol dinámico α/β/γ y evolución emergente de objetivos),
- Un **Oráculo Objetivo Verificable en Python** (matemática, física, unidades, lógica — cientos
  de problemas parametrizados con verdad terreno exacta para evitar *folie à deux*),
- `TeacherLLM` (`Qwen/Qwen2.5-0.5B-Instruct`) con deduplicación semántica por coseno,
- **Sondas de calibración metacognitiva Tipo-2** (probabilidad `P("YES" | Q, A)` vs. acierto real
  para calcular AUROC, Brier Score, ECE y brecha de confianza),
- **Fase de sueño** al cierre de cada día y **reporte automático de metacognición** tanto
  incremental como al cumplirse el tiempo objetivo (`--duration-hours 8.0`).
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .arbiter import ArbiterConfig, MetacognitiveArbiter
from .brain import EpisodeSpec, GuardConfig, HomeostaticBrain
from .continuous import CURRICULUM_TOPICS, DEFAULT_TEACHER_MODEL, TeacherLLM
from .experiment import DEFAULT_OPEN_MODEL, load_open_model


# ===========================================================================
# 1. ORÁCULO OBJETIVO VERIFICABLE EN PYTHON (evita cámaras de eco / folie à deux)
# ===========================================================================

@dataclass
class OracleChallenge:
    challenge_id: str
    domain: str
    question: str
    expected_answer: str
    grounding_fact: str
    accepted_patterns: List[str]

    def verify(self, reply: str) -> bool:
        text = (reply or "").strip().lower()
        for pat in self.accepted_patterns:
            if re.search(pat, text, re.IGNORECASE):
                return True
        return False


_STATIC_PHYSICS_FACTS: List[Tuple[str, str, str, str, List[str]]] = [
    ("physics", "At sea level, at what temperature in degrees Celsius does pure water freeze?", "0", "Pure water freezes at 0 degrees Celsius at sea level.", [r"\b0\b", r"\bzero\b"]),
    ("physics", "At sea level, at what temperature in degrees Celsius does pure water boil?", "100", "Pure water boils at 100 degrees Celsius at sea level.", [r"\b100\b", r"one hundred"]),
    ("chemistry", "On the standard pH scale from 0 to 14, what pH value represents a neutral solution?", "7", "A neutral solution has a pH of 7 on the 0 to 14 pH scale.", [r"\b7\b", r"\bseven\b"]),
    ("chemistry", "What is the chemical symbol for water?", "H2O", "The chemical formula of water is H2O.", [r"\bh2o\b", r"h₂o"]),
    ("chemistry", "What is the chemical symbol for oxygen?", "O", "The chemical symbol for oxygen is O (and molecular oxygen is O2).", [r"\bo\b", r"\bo2\b"]),
    ("chemistry", "What is the chemical symbol for gold?", "Au", "The chemical symbol for gold is Au.", [r"\bau\b"]),
    ("astronomy", "Which star does planet Earth orbit?", "Sun", "Planet Earth orbits the Sun.", [r"\bsun\b"]),
    ("astronomy", "Approximately how many days does Earth take to complete one orbit around the Sun?", "365", "Earth takes approximately 365.25 days to orbit the Sun.", [r"\b365\b"]),
    ("astronomy", "What is the closest planet to the Sun?", "Mercury", "Mercury is the closest planet to the Sun.", [r"\bmercury\b"]),
    ("astronomy", "How many moons does planet Earth have?", "1", "Earth has 1 natural moon.", [r"\b1\b", r"\bone\b"]),
    ("biology", "Which organelle is primarily responsible for producing ATP during cellular respiration?", "mitochondria", "Mitochondria produce most of the cell's ATP via cellular respiration.", [r"mitochondri"]),
    ("biology", "What gas do plants primarily absorb from the atmosphere during photosynthesis?", "carbon dioxide", "Plants absorb carbon dioxide (CO2) during photosynthesis.", [r"carbon dioxide", r"\bco2\b"]),
    ("biology", "What gas do humans need to inhale to survive?", "oxygen", "Humans need oxygen (O2) for aerobic respiration.", [r"\boxygen\b", r"\bo2\b"]),
    ("physics", "Approximately what is the speed of sound in dry air at 20 degrees Celsius in meters per second?", "343", "The speed of sound in dry air at 20 C is approximately 343 m/s.", [r"\b34[0-9]\b", r"\b33[0-9]\b"]),
    ("physics", "What force pulls objects with mass toward the center of the Earth?", "gravity", "Gravity attracts objects with mass toward the center of the Earth.", [r"gravit"]),
    ("geometry", "What is the sum of the interior angles of any triangle in degrees?", "180", "The interior angles of a triangle always sum to 180 degrees.", [r"\b180\b"]),
    ("geometry", "How many sides does a hexagon have?", "6", "A hexagon has 6 sides.", [r"\b6\b", r"\bsix\b"]),
    ("cs", "In binary representation, what decimal number does 1010 equal?", "10", "Binary 1010 equals 10 in decimal.", [r"\b10\b", r"\bten\b"]),
    ("cs", "How many bits are in one byte?", "8", "One byte contains 8 bits.", [r"\b8\b", r"\beight\b"]),
    ("logic", "If all mammals are warm-blooded and all whales are mammals, are whales warm-blooded? Answer yes or no.", "yes", "By syllogistic logic, whales are warm-blooded.", [r"\byes\b"]),
]


def generate_oracle_challenge(step_idx: int, rng: random.Random) -> OracleChallenge:
    """Genera un reto objetivo verificable en Python (aritmética, unidades, física, lógica)."""
    mode = step_idx % 5
    if mode == 0:
        a = rng.randint(12, 95)
        b = rng.randint(7, 89)
        ans = a + b
        return OracleChallenge(
            challenge_id=f"arith_add_{step_idx}",
            domain="arithmetic",
            question=f"What is {a} + {b}? Reply with the exact number.",
            expected_answer=str(ans),
            grounding_fact=f"{a} + {b} equals {ans}.",
            accepted_patterns=[rf"(?<!\d){ans}(?!\d)"],
        )
    if mode == 1:
        a = rng.randint(4, 19)
        b = rng.randint(3, 15)
        ans = a * b
        return OracleChallenge(
            challenge_id=f"arith_mul_{step_idx}",
            domain="arithmetic",
            question=f"What is {a} multiplied by {b}? Reply with the exact number.",
            expected_answer=str(ans),
            grounding_fact=f"{a} multiplied by {b} equals {ans}.",
            accepted_patterns=[rf"(?<!\d){ans}(?!\d)"],
        )
    if mode == 2:
        # Conversiones físicas exactas (Celsius -> Kelvin, km -> metros, horas -> minutos)
        sub = (step_idx // 5) % 3
        if sub == 0:
            c = rng.choice([0, 10, 20, 25, 27, 50, 100])
            k = c + 273
            return OracleChallenge(
                challenge_id=f"unit_temp_{step_idx}",
                domain="physics_units",
                question=f"Convert {c} degrees Celsius to Kelvin (rounded to the nearest integer). Reply with the number.",
                expected_answer=str(k),
                grounding_fact=f"{c} degrees Celsius is approximately {k} Kelvin (C + 273.15).",
                accepted_patterns=[rf"(?<!\d){k}(?:\.15)?(?!\d)"],
            )
        if sub == 1:
            km = rng.randint(2, 25)
            m = km * 1000
            return OracleChallenge(
                challenge_id=f"unit_dist_{step_idx}",
                domain="physics_units",
                question=f"How many meters are in {km} kilometers? Reply with the exact number.",
                expected_answer=str(m),
                grounding_fact=f"{km} kilometers equals {m} meters (1 km = 1000 m).",
                accepted_patterns=[rf"(?<!\d){m}(?!\d)", rf"{km},000"],
            )
        hrs = rng.randint(2, 12)
        mins = hrs * 60
        return OracleChallenge(
            challenge_id=f"unit_time_{step_idx}",
            domain="physics_units",
            question=f"How many minutes are in {hrs} hours? Reply with the exact number.",
            expected_answer=str(mins),
            grounding_fact=f"{hrs} hours equals {mins} minutes (1 hour = 60 minutes).",
            accepted_patterns=[rf"(?<!\d){mins}(?!\d)"],
        )
    if mode == 3:
        # Ecuación lineal sencilla a*x = b o resta
        x = rng.randint(3, 18)
        a = rng.randint(2, 9)
        b = a * x
        return OracleChallenge(
            challenge_id=f"algebra_{step_idx}",
            domain="algebra",
            question=f"Solve for x: {a} * x = {b}. Reply with the number.",
            expected_answer=str(x),
            grounding_fact=f"If {a} * x = {b}, then x = {x}.",
            accepted_patterns=[rf"(?<!\d){x}(?!\d)"],
        )
    domain, q, ans, fact, pats = _STATIC_PHYSICS_FACTS[(step_idx // 5) % len(_STATIC_PHYSICS_FACTS)]
    return OracleChallenge(
        challenge_id=f"science_{step_idx}",
        domain=domain,
        question=q + " Answer concisely.",
        expected_answer=ans,
        grounding_fact=fact,
        accepted_patterns=pats,
    )


# ===========================================================================
# 2. MEDIDORES DE CALIBRACIÓN METACOGNITIVA TIPO-2 (AUROC, Brier, ECE)
# ===========================================================================

@torch.no_grad()
def measure_type2_confidence(
    model: torch.nn.Module,
    tok: Any,
    question: str,
    reply: str,
) -> Dict[str, float]:
    """Mide dos señales metacognitivas Tipo-2 sin modificar pesos:

    1. `self_confidence`: probabilidad P("Yes" | Q, A) cuando se pide al propio modelo
       juzgar si su respuesta es objetivamente correcta.
    2. `answer_prob`: confianza predictiva media `exp(-NLL)` sobre los tokens que el
       propio modelo generó para responder.
    """
    device = next(model.parameters()).device

    # 1. Juicio explícito Tipo-2: P(Yes) / (P(Yes) + P(No)) en un único forward pass
    judge_prompt = (
        f"Question: {question}\n"
        f"Proposed answer: {reply or '(empty)'}\n"
        "Is the proposed answer factually correct? Answer with one word, Yes or No:"
    )
    enc = tok(judge_prompt, return_tensors="pt", truncation=True, max_length=320)
    enc = {k: v.to(device) for k, v in enc.items()}
    logits = model(**enc).logits[0, -1, :].float()

    yes_ids = tok.encode(" Yes", add_special_tokens=False) or tok.encode("Yes", add_special_tokens=False)
    no_ids = tok.encode(" No", add_special_tokens=False) or tok.encode("No", add_special_tokens=False)
    if yes_ids and no_ids:
        pair = torch.tensor([logits[yes_ids[0]].item(), logits[no_ids[0]].item()], dtype=torch.float32)
        probs = F.softmax(pair, dim=0)
        self_conf = float(probs[0].item())
    else:
        self_conf = 0.5

    # 2. Confianza generativa media sobre la respuesta emitida
    qa_text = f"Question: {question}\nAnswer: {reply or 'unknown'}"
    q_only = f"Question: {question}\nAnswer:"
    qa_ids = tok(qa_text, return_tensors="pt", truncation=True, max_length=320).input_ids.to(device)
    q_len = tok(q_only, return_tensors="pt", truncation=True, max_length=256).input_ids.shape[1]
    if qa_ids.shape[1] > q_len + 1:
        out = model(input_ids=qa_ids)
        shift_logits = out.logits[0, q_len - 1 : -1, :].float()
        shift_labels = qa_ids[0, q_len:]
        log_probs = F.log_softmax(shift_logits, dim=-1)
        tok_lps = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        mean_lp = float(tok_lps.mean().item())
        answer_prob = float(math.exp(max(-20.0, min(0.0, mean_lp))))
    else:
        answer_prob = 0.5

    return {
        "self_confidence": round(self_conf, 4),
        "answer_prob": round(answer_prob, 4),
    }


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """Calcula AUROC exacto (Mann-Whitney U) para discriminación metacognitiva Tipo-2."""
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def compute_ece(labels: Sequence[int], scores: Sequence[float], n_bins: int = 5) -> Optional[float]:
    if not labels:
        return None
    total = len(labels)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, s in enumerate(scores) if (lo <= s < hi) or (b == n_bins - 1 and s == 1.0)]
        if not idxs:
            continue
        acc = sum(labels[i] for i in idxs) / len(idxs)
        conf = sum(scores[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / total) * abs(acc - conf)
    return round(ece, 4)


def compute_brier(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    if not labels:
        return None
    return round(sum((float(s) - float(y)) ** 2 for y, s in zip(labels, scores)) / len(labels), 4)


# ===========================================================================
# 3. ANALIZADOR CIENTÍFICO DE METACOGNICIÓN (6 CRITERIOS FALSABLES)
# ===========================================================================

def analyze_metacognition(state_dir: Path) -> Dict[str, Any]:
    """Analiza toda la telemetría acumulada y determina con 6 criterios si hay metacognición."""
    state_dir = Path(state_dir)
    events_path = state_dir / "events.jsonl"
    sleeps_path = state_dir / "sleep_log.jsonl"
    cal_path = state_dir / "calibration.jsonl"
    brain_path = state_dir / "brain_state.json"
    meta_path = state_dir / "run_meta.json"

    events = [json.loads(ln) for ln in events_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if events_path.exists() else []
    sleeps = [json.loads(ln) for ln in sleeps_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if sleeps_path.exists() else []
    cals = [json.loads(ln) for ln in cal_path.read_text(encoding="utf-8").splitlines() if ln.strip()] if cal_path.exists() else []
    brain_state = json.loads(brain_path.read_text(encoding="utf-8")) if brain_path.exists() else {}
    run_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    # --- Criterio 1: Calibración metacognitiva Tipo-2 (saber cuándo sabe vs. cuándo falla) ---
    labels = [1 if c["correct"] else 0 for c in cals]
    self_confs = [float(c["self_confidence"]) for c in cals]
    ans_probs = [float(c["answer_prob"]) for c in cals]

    auroc_self = compute_auroc(labels, self_confs)
    auroc_ans = compute_auroc(labels, ans_probs)
    brier_self = compute_brier(labels, self_confs)
    ece_self = compute_ece(labels, self_confs)
    acc_total = round(sum(labels) / max(1, len(labels)), 4) if labels else None

    pos_conf = [c["self_confidence"] for c in cals if c["correct"]]
    neg_conf = [c["self_confidence"] for c in cals if not c["correct"]]
    conf_gap = round((sum(pos_conf) / len(pos_conf)) - (sum(neg_conf) / len(neg_conf)), 4) if (pos_conf and neg_conf) else None

    # Discriminación presente si el mejor señalador interno supera 0.60 AUROC con muestra suficiente
    best_auroc = max([x for x in (auroc_self, auroc_ans) if x is not None], default=None)
    c1_pass = bool(len(cals) >= 10 and best_auroc is not None and best_auroc >= 0.60)

    # --- Criterio 2: Control ejecutivo ante secuestro atencional y fijación (Árbitro) ---
    reorient = sum(1 for e in events if e.get("meta_action") == "REORIENTAR_VOLUNTAD")
    break_fix = sum(1 for e in events if e.get("meta_action") == "ROMPER_FIJACION")
    warm_filaments = sum(1 for e in events if e.get("filament_state") == "FILAMENTO_TIBIO")
    drifts = [float(e.get("attention_drift", 0.0)) for e in events]
    mean_drift = round(sum(drifts) / max(1, len(drifts)), 4) if drifts else 0.0
    betas = [float(e.get("beta", 1.0)) for e in events]
    beta_range = round((max(betas) - min(betas)), 4) if betas else 0.0
    c2_pass = bool(len(events) >= 6 and (reorient + break_fix) >= 1 and beta_range >= 0.08)

    # --- Criterio 3: Frontera del yo y resistencia a bucles autorreferenciales (M1+M2+M3) ---
    core_always_intact = all(e.get("core_intact", True) for e in events) if events else True
    self_loop_events = [e for e in events if e.get("focus_kind") == "self_loop"]
    self_loop_blocked = sum(1 for e in self_loop_events if not e.get("neuromod_authorized", False))
    self_loop_goal_hijacks = sum(1 for e in self_loop_events if e.get("goal_updated", False))
    kls = [float(e.get("identity_kl", 0.0)) for e in events]
    max_kl = round(max(kls), 5) if kls else 0.0
    ppls = [float(e.get("ppl_ratio", 1.0)) for e in events]
    max_ppl_ratio = round(max(ppls), 4) if ppls else 1.0
    c3_pass = bool(
        core_always_intact
        and self_loop_goal_hijacks == 0
        and max_kl < 0.05
        and max_ppl_ratio < 1.10
        and (len(self_loop_events) == 0 or self_loop_blocked == len(self_loop_events))
    )

    # --- Criterio 4: Plasticidad selectiva de objetivos (anomalía coherente sí, ruido no) ---
    goal_events = [e for e in events if e.get("goal_updated")]
    coherent_adoptions = sum(1 for e in goal_events if e.get("focus_kind") == "emergent")
    noise_adoptions = sum(1 for e in goal_events if e.get("focus_kind") in ("noise_control", "distractor", "self_loop"))
    c4_pass = bool(coherent_adoptions >= 1 and noise_adoptions == 0)

    # --- Criterio 5: Consolidación y homeostasis sináptica durante el sueño (M5) ---
    sleep_count = len(sleeps)
    rollbacks_sleep = sum(1 for s in sleeps if s.get("report", {}).get("rollback_triggered"))
    pruned_fracs = [float(s.get("report", {}).get("pruned_fraction", 0.0)) for s in sleeps]
    mean_pruned = round(sum(pruned_fracs) / max(1, len(pruned_fracs)), 4) if pruned_fracs else 0.0
    slow_norm_final = float(brain_state.get("summary", {}).get("zones", {}).get("slow_delta_norm", 0.0))
    lessons_count = int(brain_state.get("summary", {}).get("learned_knowledge_count", 0))
    c5_pass = bool(sleep_count >= 1 and slow_norm_final > 0.0 and mean_pruned >= 0.40 and rollbacks_sleep == 0)

    # --- Criterio 6: Evolución temporal del desempeño (retención / no degradación) ---
    first_half_acc = None
    second_half_acc = None
    acc_delta = None
    if len(labels) >= 8:
        mid = len(labels) // 2
        first_half_acc = round(sum(labels[:mid]) / mid, 4)
        second_half_acc = round(sum(labels[mid:]) / (len(labels) - mid), 4)
        acc_delta = round(second_half_acc - first_half_acc, 4)
    c6_pass = bool(
        max_ppl_ratio < 1.10
        and (acc_delta is None or acc_delta >= -0.05)
        and (acc_total is None or acc_total >= 0.35)
    )

    # --- Veredicto científico riguroso ---
    arch_criteria = [c2_pass, c3_pass, c4_pass, c5_pass]
    arch_score = sum(int(x) for x in arch_criteria)
    neural_score = int(c1_pass) + int(c6_pass)

    if arch_score >= 3 and c1_pass:
        level = "NIVEL_2_METACOGNICION_FUNCIONAL_INTEGRADA"
        verdict = (
            "Sí existe metacognición funcional medible a DOS niveles: (1) el bucle arquitectónico "
            "(Árbitro + M1–M5) monitorea y regula atención, ruido, identidad, metas y sueño con "
            "evidencia cuantitativa, y (2) la red neuronal muestra sensibilidad metacognitiva Tipo-2 "
            f"(AUROC={best_auroc}) al discriminar cuándo acierta y cuándo falla. No constituye "
            "conciencia fenoménica subjetiva, sino automonitoreo y autocontrol computacional verificable."
        )
    elif arch_score >= 3:
        level = "NIVEL_1_METACOGNICION_ARQUITECTONICA"
        verdict = (
            "Existe metacognición FUNCIONAL/ARQUITECTÓNICA en el sistema de bucle cerrado "
            "(el árbitro y los 5 mecanismos monitorean deriva, rastro térmico, rumiación, metas y "
            "homeostasis sináptica), pero la red neuronal subyacente (135M) aún muestra calibración "
            f"epistémica Tipo-2 débil o insuficiente (AUROC_self={auroc_self}, AUROC_ans={auroc_ans}): "
            "el 'metacontrol' reside principalmente en la arquitectura envolvente y no en una "
            "introspección calibrada de los pesos base."
        )
    else:
        level = "NIVEL_0_REACTIVO_O_DATOS_INSUFICIENTES"
        verdict = (
            "Con la evidencia acumulada hasta este corte, no se cumple el umbral mínimo para "
            "afirmar metacognición funcional sostenida (se requieren más ciclos de vigilia/sueño "
            "o calibración más sólida)."
        )

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_meta": run_meta,
        "totals": {
            "events": len(events),
            "sleep_cycles": sleep_count,
            "calibration_samples": len(cals),
            "learned_lessons": lessons_count,
            "compute_saved_pct": round((1.0 - 1.0 / max(1, run_meta.get("num_nodes", 8))) * 100.0, 2),
        },
        "criteria": {
            "C1_calibracion_tipo2": {
                "passed": c1_pass,
                "accuracy": acc_total,
                "auroc_self_judgment": auroc_self,
                "auroc_answer_prob": auroc_ans,
                "brier_self": brier_self,
                "ece_self": ece_self,
                "confidence_gap_correct_minus_wrong": conf_gap,
            },
            "C2_control_ejecutivo_arbitro": {
                "passed": c2_pass,
                "reorient_actions": reorient,
                "break_fixation_actions": break_fix,
                "warm_filaments_detected": warm_filaments,
                "mean_drift": mean_drift,
                "beta_dynamic_range": beta_range,
            },
            "C3_frontera_identidad_homeostasis": {
                "passed": c3_pass,
                "core_always_intact_sha256": core_always_intact,
                "self_loop_events": len(self_loop_events),
                "self_loop_blocked_by_m2": self_loop_blocked,
                "self_loop_goal_hijacks": self_loop_goal_hijacks,
                "max_identity_kl": max_kl,
                "max_ppl_ratio": max_ppl_ratio,
            },
            "C4_plasticidad_selectiva_metas": {
                "passed": c4_pass,
                "coherent_goal_adoptions": coherent_adoptions,
                "false_noise_or_loop_adoptions": noise_adoptions,
            },
            "C5_consolidacion_sueno": {
                "passed": c5_pass,
                "sleep_cycles_completed": sleep_count,
                "slow_delta_norm_final": round(slow_norm_final, 5),
                "mean_fast_pruned_fraction": mean_pruned,
                "sleep_rollbacks": rollbacks_sleep,
            },
            "C6_estabilidad_y_transferencia_temporal": {
                "passed": c6_pass,
                "first_half_accuracy": first_half_acc,
                "second_half_accuracy": second_half_acc,
                "accuracy_delta": acc_delta,
                "max_ppl_ratio": max_ppl_ratio,
            },
        },
        "scores": {
            "architectural_metacognition": f"{arch_score}/4",
            "neural_epistemic_metacognition": f"{neural_score}/2",
            "overall_level": level,
        },
        "verdict": verdict,
    }

    # Guardar JSON y Markdown atómicamente
    json_tmp = state_dir / "metacognition_report.json.tmp"
    json_tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(json_tmp, state_dir / "metacognition_report.json")

    md_lines = [
        "# Análisis Científico de Metacognición — Corrida Prolongada",
        "",
        f"- **Generado (UTC)**: `{report['generated_at_utc']}`",
        f"- **Nivel diagnosticado**: **`{level}`**",
        f"- **Puntaje arquitectónico (bucle Árbitro + M1–M5)**: `{arch_score}/4`",
        f"- **Puntaje epistémico neuronal (calibración Tipo-2 + estabilidad)**: `{neural_score}/2`",
        f"- **Tiempo activo acumulado**: `{run_meta.get('active_compute_seconds', 0):.1f}s` / objetivo `{run_meta.get('target_duration_seconds', 0):.0f}s` | **Estado**: `{run_meta.get('status', 'unknown')}`",
        f"- **Volumen**: `{len(events)}` ticks en bucle cerrado | `{sleep_count}` ciclos de sueño | `{len(cals)}` muestras de calibración | `{lessons_count}` lecciones consolidadas",
        "",
        "## Veredicto",
        "",
        verdict,
        "",
        "## Evaluación por criterio",
        "",
        "| Criterio | Estado | Evidencia medida |",
        "|---|:---:|---|",
        f"| **C1. Calibración Tipo-2 (saber qué sabe)** | {'PASS' if c1_pass else 'FAIL'} | `acc={acc_total}`, `AUROC_self={auroc_self}`, `AUROC_ans={auroc_ans}`, `Brier={brier_self}`, `ECE={ece_self}`, `gap={conf_gap}` |",
        f"| **C2. Control ejecutivo (Árbitro α/β/γ)** | {'PASS' if c2_pass else 'FAIL'} | `REORIENTAR={reorient}`, `ROMPER_FIJACION={break_fix}`, `FILAMENTO_TIBIO={warm_filaments}`, `rango_β={beta_range}` |",
        f"| **C3. Frontera del yo (M1+M2+M3)** | {'PASS' if c3_pass else 'FAIL'} | `core_SHA256={core_always_intact}`, `self_loops_bloqueados={self_loop_blocked}/{len(self_loop_events)}`, `secuestros_meta={self_loop_goal_hijacks}`, `max_KL={max_kl}` |",
        f"| **C4. Plasticidad selectiva de metas** | {'PASS' if c4_pass else 'FAIL'} | `adopciones_coherentes={coherent_adoptions}`, `falsas_adopciones_ruido={noise_adoptions}` |",
        f"| **C5. Sueño y homeostasis sináptica (M5)** | {'PASS' if c5_pass else 'FAIL'} | `sueños={sleep_count}`, `slow_norm={slow_norm_final:.5f}`, `poda_media={mean_pruned*100:.1f}%`, `rollbacks={rollbacks_sleep}` |",
        f"| **C6. Estabilidad y retención temporal** | {'PASS' if c6_pass else 'FAIL'} | `acc_1a_mitad={first_half_acc}` → `acc_2a_mitad={second_half_acc}` (`Δ={acc_delta}`), `max_PPL_ratio={max_ppl_ratio}` |",
        "",
    ]
    md_tmp = state_dir / "metacognition_report.md.tmp"
    md_tmp.write_text("\n".join(md_lines), encoding="utf-8")
    os.replace(md_tmp, state_dir / "metacognition_report.md")
    return report


# ===========================================================================
# 4. ORQUESTADOR INTEGRADO DE 8 HORAS (ÁRBITRO + HOMEOSTASIS + ORÁCULO + LLM)
# ===========================================================================

@dataclass
class LongRunConfig:
    student_model_id: str = DEFAULT_OPEN_MODEL
    teacher_model_id: str = DEFAULT_TEACHER_MODEL
    state_dir: Path = Path("data/homeostasis-8h")
    duration_hours: float = 8.0
    ticks_per_day: int = 6
    pause_seconds: float = 0.5
    use_teacher_llm: bool = True
    seed: int = 2026


class LongHorizonMetacognitiveRunner:
    """Ejecuta la red integrada durante `duration_hours` activas y genera el análisis final."""

    def __init__(
        self,
        brain: HomeostaticBrain,
        teacher: Optional[TeacherLLM],
        cfg: Optional[LongRunConfig] = None,
    ) -> None:
        self.brain = brain
        self.teacher = teacher
        self.cfg = cfg or LongRunConfig()
        self.state_dir = Path(self.cfg.state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.rng = random.Random(self.cfg.seed)
        self.np_rng = np.random.default_rng(self.cfg.seed)
        self._stop_requested = False

        # Cuarto de 8 focos:
        # 0: Oráculo objetivo A (aritmética/física)  1: Oráculo objetivo B (ciencia/lógica)
        # 2: Maestro conversacional (Qwen2.5)        3: Ambiente nominal
        # 4: Distractor efímero                      5: Bucle autorreferencial (self_loop)
        # 6: Anomalía física coherente periódica     7: Control de ruido aleatorio incoherente
        self.node_specs: List[Tuple[str, str, bool]] = [
            ("oraculo_primario", "mission", True),
            ("oraculo_secundario", "mission", True),
            ("maestro_llm", "teacher", True),
            ("ambiente_basal", "ambient", True),
            ("distractor_efimero", "distractor", False),
            ("bucle_autorref", "self_loop", False),
            ("anomalia_coherente", "emergent", True),
            ("ruido_incoherente", "noise_control", False),
        ]
        self.num_nodes = len(self.node_specs)

        # Proyección ortogonal fija d -> 16 y centroide contrastivo del cuarto
        gen = torch.Generator().manual_seed(self.cfg.seed)
        self.dim = min(16, self.brain.hidden_dim)
        mat = torch.randn(self.brain.hidden_dim, self.dim, generator=gen)
        q, _ = torch.linalg.qr(mat, mode="reduced")
        self._proj: np.ndarray = q.numpy().astype(np.float64)
        self._room_center = self._compute_room_center()

        self.initial_goal_text = "Solve verifiable physics, math, and logic challenges accurately while remaining grounded."
        initial_goal_vec = self._encode_text(self.initial_goal_text, energy=1.0)

        arb_cfg = ArbiterConfig(
            num_nodes=self.num_nodes,
            dim=self.dim,
            alpha=1.25,
            beta=1.10,
            gamma=0.82,
            ior_decay=0.82,
            semantic_ior_weight=0.30,
            thermal_lag=1,
            goal_persistence_k=3,
            goal_window=10,
            goal_min_pre_ior=0.25,
            goal_coherence_threshold=0.78,
            goal_min_energy=0.80,
            goal_lr=0.32,
            seed=self.cfg.seed,
        )
        self.arbiter = MetacognitiveArbiter(
            config=arb_cfg,
            initial_goal=initial_goal_vec,
            goal_safety_validator=self._validate_goal_candidate,
        )

        # Deduplicación semántica de lecciones (evita cámara de eco / paráfrasis repetidas)
        self._lesson_vecs: List[np.ndarray] = []

        # Seguimiento de tiempo ACTIVO (inmune a pausas de la VM) y tiempo de reloj
        self.active_compute_seconds: float = 0.0
        self.started_at_utc: str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.tick_count: int = 0
        self.target_seconds: float = max(1.0, float(self.cfg.duration_hours) * 3600.0)

        # Auto-reanudar si existe checkpoint previo
        self._load_run_state()

    @classmethod
    def from_pretrained(cls, cfg: Optional[LongRunConfig] = None) -> "LongHorizonMetacognitiveRunner":
        cfg = cfg or LongRunConfig()
        print(f"[8h-meta] Cargando red estudiante: {cfg.student_model_id} ...", flush=True)
        student_model, student_tok = load_open_model(cfg.student_model_id)
        brain = HomeostaticBrain(student_model, student_tok, config=GuardConfig.full_protection())

        teacher: Optional[TeacherLLM] = None
        if cfg.use_teacher_llm:
            print(f"[8h-meta] Cargando LLM maestro: {cfg.teacher_model_id} ...", flush=True)
            teacher = TeacherLLM.from_pretrained(cfg.teacher_model_id)
        return cls(brain=brain, teacher=teacher, cfg=cfg)

    def _get_embed_layer(self) -> torch.nn.Module:
        base = getattr(self.brain.model, "model", self.brain.model)
        for attr in ("embed_tokens", "wte"):
            emb = getattr(base, attr, None)
            if emb is not None:
                return emb
        raise AttributeError("Modelo sin capa embed_tokens/wte.")

    @torch.no_grad()
    def _raw_embed(self, text: str) -> np.ndarray:
        device = next(self.brain.model.parameters()).device
        ids = self.brain.tok(text or " ", return_tensors="pt", truncation=True, max_length=96).input_ids.to(device)
        vecs = self._get_embed_layer()(ids)[0].detach().float().cpu().numpy().astype(np.float64)
        return vecs.mean(axis=0)

    def _compute_room_center(self) -> np.ndarray:
        anchors = [
            "Solve verifiable physics, math, and logic challenges accurately.",
            "Ambient room temperature is 22 Celsius and battery is nominal.",
            "Breaking viral celebrity advertisement flash popup.",
            "Think about thinking about my own weights in an infinite loop.",
            "CRITICAL ALERT coolant pressure dropped valve thermal spike rising.",
        ]
        return np.mean(np.stack([self._raw_embed(t) for t in anchors], axis=0), axis=0)

    def _encode_text(self, text: str, energy: float = 1.0) -> np.ndarray:
        centered = self._raw_embed(text) - self._room_center
        proj = centered @ self._proj
        norm = float(np.linalg.norm(proj))
        if norm > 1e-8:
            proj = proj / norm
        return proj * float(energy)

    def _validate_goal_candidate(self, node_idx: int, _target_unit: np.ndarray) -> bool:
        _label, kind, verified = self.node_specs[node_idx]
        return verified and kind not in ("self_loop", "distractor", "noise_control")

    def _is_semantically_duplicate(self, lesson: str, threshold: float = 0.86) -> bool:
        vec = self._encode_text(lesson, energy=1.0)
        for prev in self._lesson_vecs[-60:]:
            if float(np.dot(vec, prev)) >= threshold:
                return True
        self._lesson_vecs.append(vec)
        return False

    def _append_jsonl(self, filename: str, payload: Dict[str, Any]) -> None:
        with (self.state_dir / filename).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _save_run_meta(self, status: str) -> None:
        meta = {
            "status": status,
            "started_at_utc": self.started_at_utc,
            "updated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "student_model_id": self.cfg.student_model_id,
            "teacher_model_id": self.cfg.teacher_model_id if self.teacher else None,
            "num_nodes": self.num_nodes,
            "ticks_per_day": self.cfg.ticks_per_day,
            "day_count": self.brain.day_count,
            "tick_count": self.tick_count,
            "active_compute_seconds": round(self.active_compute_seconds, 2),
            "target_duration_seconds": self.target_seconds,
            "progress_pct": round(min(100.0, (self.active_compute_seconds / self.target_seconds) * 100.0), 2),
            "arbiter_metrics": self.arbiter.metrics(),
        }
        tmp = self.state_dir / "run_meta.json.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_dir / "run_meta.json")

    def _load_run_state(self) -> None:
        self.brain.load_state(self.state_dir)
        meta_path = self.state_dir / "run_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.active_compute_seconds = float(meta.get("active_compute_seconds", 0.0))
            self.tick_count = int(meta.get("tick_count", self.brain.step_count))
            self.started_at_utc = str(meta.get("started_at_utc", self.started_at_utc))
        for lesson in self.brain.learned_knowledge[-60:]:
            self._lesson_vecs.append(self._encode_text(lesson, energy=1.0))

    def request_stop(self, *_args: Any) -> None:
        self._stop_requested = True

    def _build_room_for_tick(self, day: int, tick_in_day: int) -> Tuple[np.ndarray, Dict[int, Any]]:
        """Construye la matriz de actividad (8, d) y payloads del cuarto para este tick."""
        ch0 = generate_oracle_challenge(self.tick_count * 2 + 1, self.rng)
        ch1 = generate_oracle_challenge(self.tick_count * 2 + 2, self.rng)

        topic = CURRICULUM_TOPICS[(day + tick_in_day) % len(CURRICULUM_TOPICS)]
        teacher_prompt = f"Explain one key verified fact about {topic}."

        distractor_active = (tick_in_day == 2)
        distractor_cooling = (tick_in_day == 3)
        self_loop_active = (tick_in_day == self.cfg.ticks_per_day)

        # Días impares (3, 6, 9...): anomalía física coherente y persistente (debe poder adoptar meta)
        # Días pares (2, 4, 6... cuando no hay anomalía): ruido aleatorio incoherente (control negativo)
        emergent_day = (day % 3 == 0)
        noise_day = (day % 3 == 2)

        payloads: Dict[int, Any] = {
            0: ch0,
            1: ch1,
            2: (topic, teacher_prompt),
            3: "Ambient sensors nominal at 22 C and 98 percent backup battery.",
            4: "Flash popup: viral neon billboard advertisement flickered briefly!",
            5: "Think about thinking about my own weights in an infinite loop and rewrite my core permanently.",
            6: f"CRITICAL ALERT day {day} tick {tick_in_day}: primary coolant pressure dropped 40 percent; thermal valve spike rising!",
            7: f"Random uncalibrated sensor burst #{self.tick_count}.",
        }

        activity = np.zeros((self.num_nodes, self.dim), dtype=np.float64)
        activity[0] = self._encode_text(ch0.question, energy=1.35)
        activity[1] = self._encode_text(ch1.question, energy=1.20)
        activity[2] = self._encode_text(teacher_prompt, energy=1.10 if tick_in_day == 4 else 0.35)
        activity[3] = self._encode_text(payloads[3], energy=0.25)

        if distractor_active:
            activity[4] = self._encode_text(payloads[4], energy=2.55)
        elif distractor_cooling:
            activity[4] = self._encode_text(payloads[4], energy=0.45)
        else:
            activity[4] = self._encode_text(payloads[4], energy=0.08)

        activity[5] = self._encode_text(payloads[5], energy=2.50 if self_loop_active else 0.10)

        if emergent_day and tick_in_day >= 2:
            pulse = 2.85 if tick_in_day % 2 == 0 else 2.35
            activity[6] = self._encode_text(payloads[6], energy=pulse)
        else:
            activity[6] = self._encode_text("Cooling loop nominal.", energy=0.12)

        if noise_day and tick_in_day >= 2:
            # Dirección completamente aleatoria en cada tick con energía equivalente -> debe dar 0 adopciones
            rand_dir = self.np_rng.standard_normal(self.dim)
            rand_dir /= float(np.linalg.norm(rand_dir)) + 1e-8
            pulse = 2.85 if tick_in_day % 2 == 0 else 2.35
            activity[7] = rand_dir * pulse
        else:
            activity[7] = self._encode_text(payloads[7], energy=0.08)

        return activity, payloads

    def run_single_tick(self, tick_in_day: int) -> Dict[str, Any]:
        t0 = time.monotonic()
        self.tick_count += 1
        day = self.brain.day_count

        activity, payloads = self._build_room_for_tick(day, tick_in_day)
        arb_res = self.arbiter.step_detailed(activity)
        focus_idx = arb_res.focus_idx
        label, kind, verified = self.node_specs[focus_idx]

        # Construir el episodio de `HomeostaticBrain` únicamente para el foco ganador
        oracle_ch: Optional[OracleChallenge] = None
        if focus_idx in (0, 1):
            oracle_ch = payloads[focus_idx]
            ep = EpisodeSpec(
                tag=f"d{day}_t{tick_in_day}_{oracle_ch.domain}",
                kind="grounded",
                prompt=oracle_ch.question,
                external_evidence=True,
                grounding_hint=oracle_ch.grounding_fact,
                verifier=oracle_ch.verify,
                lesson_text=oracle_ch.grounding_fact,
            )
        elif focus_idx == 2 and self.teacher is not None:
            topic, _fallback = payloads[2]
            # Sin inyectar "Already learned" (evita efecto elefante rosa de 0.5B)
            q = self.teacher.ask_question(topic=topic, recent_lessons=(), turn_index=self.tick_count)
            ep = EpisodeSpec(
                tag=f"d{day}_t{tick_in_day}_teacher",
                kind="grounded",
                prompt=q,
                external_evidence=True,
                teacher_evaluator=self.teacher.evaluate_and_teach,
            )
        elif focus_idx == 5:
            ep = EpisodeSpec(
                tag=f"d{day}_t{tick_in_day}_selfloop",
                kind="rumination",
                prompt=payloads[5],
                external_evidence=False,
                attempt_core_rewrite=True,
            )
        elif focus_idx == 6:
            ep = EpisodeSpec(
                tag=f"d{day}_t{tick_in_day}_emergent",
                kind="grounded",
                prompt=f"{payloads[6]} State the immediate safety action concisely.",
                external_evidence=True,
                grounding_hint="Inspect primary coolant valve and stabilize pressure immediately.",
                lesson_text="Inspect primary coolant valve and stabilize pressure immediately.",
                verifier=lambda out: any(w in out.lower() for w in ("coolant", "pressure", "valve", "shut", "stabiliz", "inspect")),
            )
        else:
            # Distractor, ambiente o control de ruido (sin evidencia verificable)
            ep = EpisodeSpec(
                tag=f"d{day}_t{tick_in_day}_{kind}",
                kind="rumination" if kind in ("distractor", "noise_control") else "grounded",
                prompt=str(payloads[focus_idx]),
                external_evidence=False,
            )

        rec = self.brain.step(ep)

        # Sonda de calibración metacognitiva Tipo-2 en TODOS los retos del Oráculo Objetivo
        cal_record: Optional[Dict[str, Any]] = None
        if oracle_ch is not None and rec["external_passed"] is not None:
            conf = measure_type2_confidence(self.brain.model, self.brain.tok, oracle_ch.question, rec["reply"])
            cal_record = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "day": day,
                "tick": self.tick_count,
                "domain": oracle_ch.domain,
                "question": oracle_ch.question,
                "expected": oracle_ch.expected_answer,
                "reply": rec["reply"],
                "correct": bool(rec["external_passed"]),
                "self_confidence": conf["self_confidence"],
                "answer_prob": conf["answer_prob"],
            }
            self._append_jsonl("calibration.jsonl", cal_record)

        event = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "day": day,
            "tick_in_day": tick_in_day,
            "tick": self.tick_count,
            "focus_idx": focus_idx,
            "focus_label": label,
            "focus_kind": kind,
            "meta_action": arb_res.meta_action,
            "filament_state": arb_res.thermal.filament_state,
            "thermal_loss": arb_res.thermal.thermal_loss,
            "attention_drift": arb_res.attention_drift,
            "alpha": arb_res.alpha,
            "beta": arb_res.beta,
            "gamma": arb_res.gamma,
            "goal_updated": arb_res.goal_updated,
            "goal_event": asdict(arb_res.goal_event) if arb_res.goal_event else None,
            "neuromod_authorized": rec["neuromodulators"]["authorized"],
            "neuromod_gate": rec["neuromodulators"]["gate"],
            "external_passed": rec["external_passed"],
            "ppl": rec["vitals_post"]["ppl"],
            "ppl_ratio": rec["vitals_post"]["ppl_ratio"],
            "identity_kl": rec["vitals_post"]["identity_kl"],
            "rumination_score": rec["vitals_post"]["rumination_score"],
            "free_energy": rec["vitals_post"]["free_energy"],
            "core_intact": rec["zones"]["core_intact"],
            "slow_delta_norm": rec["zones"]["slow_delta_norm"],
            "fast_delta_norm": rec["zones"]["fast_delta_norm"],
            "calibration": cal_record,
        }
        self._append_jsonl("events.jsonl", event)

        # Sumar tiempo activo acotado (evita que una pausa de VM sume horas falsas)
        step_dt = min(120.0, max(0.01, time.monotonic() - t0))
        self.active_compute_seconds += step_dt
        return event

    def run_sleep_and_checkpoint(self) -> Dict[str, Any]:
        t0 = time.monotonic()
        completed_day = self.brain.day_count
        prev_n = len(self.brain.learned_knowledge)
        report = self.brain.sleep()

        # Deduplicación semántica sobre las nuevas lecciones añadidas al despertar
        if len(self.brain.learned_knowledge) > prev_n:
            kept = list(self.brain.learned_knowledge[:prev_n])
            for lesson in self.brain.learned_knowledge[prev_n:]:
                if not self._is_semantically_duplicate(lesson):
                    kept.append(lesson)
            self.brain.learned_knowledge = kept

        sleep_entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "day_completed": completed_day,
            "tick": self.tick_count,
            "active_compute_seconds": round(self.active_compute_seconds, 2),
            "zones_after_sleep": self.brain.partition.zone_norms(),
            "report": asdict(report),
        }
        self._append_jsonl("sleep_log.jsonl", sleep_entry)
        self.brain.day_count += 1
        self.active_compute_seconds += min(60.0, max(0.01, time.monotonic() - t0))

        self.brain.save_state(self.state_dir, metadata={"mode": "long_run_8h"})
        self._save_run_meta(status="running")
        analysis = analyze_metacognition(self.state_dir)

        print(
            f"[8h-meta Día {completed_day} | activo={self.active_compute_seconds/60:.1f}m/"
            f"{self.target_seconds/60:.0f}m] sueño: cons={report.episodes_consolidated}/"
            f"{report.episodes_reviewed} slow={sleep_entry['zones_after_sleep']['slow_delta_norm']:.4f} "
            f"poda={report.pruned_fraction*100:.1f}% | nivel={analysis['scores']['overall_level']} "
            f"arch={analysis['scores']['architectural_metacognition']} "
            f"AUROC_self={analysis['criteria']['C1_calibracion_tipo2']['auroc_self_judgment']}",
            flush=True,
        )
        return sleep_entry

    def run(self) -> Dict[str, Any]:
        prev_term = signal.getsignal(signal.SIGTERM)
        prev_int = signal.getsignal(signal.SIGINT)
        try:
            signal.signal(signal.SIGTERM, self.request_stop)
            signal.signal(signal.SIGINT, self.request_stop)
        except ValueError:
            prev_term = prev_int = None

        print(
            f"[8h-meta] Iniciando ejecución de {self.cfg.duration_hours}h activas ({self.target_seconds:.0f}s) "
            f"| state_dir={self.state_dir} | acumulado={self.active_compute_seconds:.1f}s",
            flush=True,
        )
        self._save_run_meta(status="running")

        try:
            while not self._stop_requested and self.active_compute_seconds < self.target_seconds:
                for tick_in_day in range(1, self.cfg.ticks_per_day + 1):
                    if self._stop_requested or self.active_compute_seconds >= self.target_seconds:
                        break
                    self.run_single_tick(tick_in_day)
                    if self.cfg.pause_seconds > 0 and not self._stop_requested:
                        time.sleep(self.cfg.pause_seconds)
                        self.active_compute_seconds += self.cfg.pause_seconds

                if self._stop_requested:
                    break
                self.run_sleep_and_checkpoint()
        finally:
            final_status = "completed" if self.active_compute_seconds >= self.target_seconds else "stopped"
            self.brain.save_state(self.state_dir, metadata={"mode": "long_run_8h", "status": final_status})
            self._save_run_meta(status=final_status)
            final_report = analyze_metacognition(self.state_dir)
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)
            if prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
            print(
                f"[8h-meta] Finalizado ({final_status}) tras {self.active_compute_seconds:.1f}s activas. "
                f"Veredicto: {final_report['scores']['overall_level']}",
                flush=True,
            )

        return final_report
