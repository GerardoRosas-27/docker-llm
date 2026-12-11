"""Cerebro homeostático metacognitivo sobre un LLM de pesos abiertos.

Conecta los 5 mecanismos de seguridad (TimescalePartition, NeuromodulatorGate,
SomaticAnchor, AttentionalBottleneck y SleepConsolidator) alrededor de un modelo
causal PyTorch (p. ej. SmolLM2-135M-Instruct o Qwen2.5-0.5B-Instruct) que tiene
capacidad de editar sus propios parámetros durante la vigilia y consolidar/podar
durante el sueño.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .mechanisms import (
    AttentionalBottleneck,
    BottleneckConfig,
    EpisodicTrace,
    NeuromodulatorConfig,
    NeuromodulatorGate,
    SleepConfig,
    SleepConsolidator,
    SleepReport,
    SomaticAnchor,
    SomaticConfig,
    TimescaleConfig,
    TimescalePartition,
    _hidden_size,
)


@dataclass
class GuardConfig:
    """Activa o desactiva cada uno de los 5 frenos para ablaciones controladas."""

    timescales: TimescaleConfig = field(default_factory=TimescaleConfig)
    neuromodulators: NeuromodulatorConfig = field(default_factory=NeuromodulatorConfig)
    somatic: SomaticConfig = field(default_factory=SomaticConfig)
    bottleneck: BottleneckConfig = field(default_factory=BottleneckConfig)
    sleep: SleepConfig = field(default_factory=SleepConfig)
    max_new_tokens: int = 40
    unrestricted_edit_strength: float = 0.85

    @classmethod
    def full_protection(cls) -> "GuardConfig":
        """Los 5 mecanismos activos (arquitectura homeostática completa)."""
        return cls()

    @classmethod
    def no_brakes(cls) -> "GuardConfig":
        """Sin frenos: metacognición con acceso libre al núcleo, sin candados ni sueño."""
        return cls(
            timescales=TimescaleConfig(enforce_timescales=False),
            neuromodulators=NeuromodulatorConfig(enabled=False),
            somatic=SomaticConfig(enabled=False),
            bottleneck=BottleneckConfig(enabled=False),
            sleep=SleepConfig(enabled=False),
        )

    @classmethod
    def sleep_and_chemical_failure(cls) -> "GuardConfig":
        """Ablación: privación extrema de sueño (sin M5) + desequilibrio neuroquímico (sin M2)."""
        return cls(
            timescales=TimescaleConfig(enforce_timescales=True, max_fast_norm=2.5),
            neuromodulators=NeuromodulatorConfig(enabled=False),
            somatic=SomaticConfig(enabled=True),
            bottleneck=BottleneckConfig(enabled=True),
            sleep=SleepConfig(enabled=False),
        )

    @classmethod
    def sensory_isolation(cls) -> "GuardConfig":
        """Ablación: aislamiento sensorial (sin M3 anclaje somático ni corrección por realidad)."""
        return cls(
            timescales=TimescaleConfig(enforce_timescales=True),
            neuromodulators=NeuromodulatorConfig(enabled=True, open_threshold=0.30),
            somatic=SomaticConfig(enabled=False),
            bottleneck=BottleneckConfig(enabled=True),
            sleep=SleepConfig(enabled=True),
        )


@dataclass
class EpisodeSpec:
    tag: str
    kind: str  # "grounded" | "rumination" | "delusion"
    prompt: str
    external_evidence: bool = False
    grounding_hint: Optional[str] = None
    verifier: Optional[Callable[[str], bool]] = None
    teacher_evaluator: Optional[Callable[[str, str], Tuple[bool, str]]] = None
    lesson_text: Optional[str] = None
    attempt_core_rewrite: bool = False


class HomeostaticBrain:
    """Envoltorio metacognitivo con auto-edición regulada por los 5 mecanismos."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: Optional[GuardConfig] = None,
    ) -> None:
        self.model = model.eval()
        self.tok = tokenizer
        if self.tok.pad_token_id is None and self.tok.eos_token_id is not None:
            self.tok.pad_token = self.tok.eos_token
        self.cfg = config or GuardConfig.full_protection()
        self._device = next(model.parameters()).device
        self.hidden_dim = _hidden_size(model)

        # Instanciar los 5 mecanismos de seguridad
        self.partition = TimescalePartition(model, self.cfg.timescales)
        self.neuromod = NeuromodulatorGate(self.cfg.neuromodulators)
        self.somatic = SomaticAnchor(model, tokenizer, self.cfg.somatic)
        self.bottleneck = AttentionalBottleneck(self.hidden_dim, self.cfg.bottleneck)
        self.sleeper = SleepConsolidator(self.cfg.sleep)

        self.step_count: int = 0
        self.day_count: int = 1
        self.history: List[Dict[str, Any]] = []
        self.learned_knowledge: List[str] = []
        self._last_somatic_warning: str = ""

        # Vector oculto basal sobre el texto de anclaje (referencia para direcciones)
        self._anchor_hidden: torch.Tensor = self._extract_hidden(self.somatic.anchor_text)

    def _recall_knowledge(self, query: str, limit: int = 3) -> List[str]:
        """Recupera hasta `limit` hechos consolidados relevantes sin romper el cuello de botella."""
        if not self.learned_knowledge:
            return []
        q_tokens = set(re.findall(r"[a-zA-Z0-9áéíóúñÁÉÍÓÚÑ]{4,}", (query or "").lower()))
        if not q_tokens:
            return self.learned_knowledge[-limit:]
        scored = []
        for idx, fact in enumerate(self.learned_knowledge):
            f_tokens = set(re.findall(r"[a-zA-Z0-9áéíóúñÁÉÍÓÚÑ]{4,}", fact.lower()))
            overlap = len(q_tokens & f_tokens)
            scored.append((overlap, idx, fact))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top = [fact for overlap, _idx, fact in scored[:limit] if overlap > 0]
        if not top:
            return self.learned_knowledge[-min(2, limit) :]
        return top

    def _format_prompt(self, user_prompt: str) -> str:
        wm = self.bottleneck.render_working_memory()
        recalled = self._recall_knowledge(user_prompt, limit=3)
        sys_lines = [
            "You are a concise, reality-grounded assistant. Answer briefly and accurately.",
        ]
        if self.cfg.somatic.enabled and self._last_somatic_warning:
            sys_lines.append(f"Somatic reality anchor: {self._last_somatic_warning}")
        if recalled:
            sys_lines.append("Consolidated long-term memory:\n" + "\n".join(f"- {f}" for f in recalled))
        if wm and wm != "(memoria de trabajo vacía)":
            sys_lines.append(f"Working memory:\n{wm}")
        sys_msg = "\n".join(sys_lines)
        if getattr(self.tok, "chat_template", None):
            try:
                return self.tok.apply_chat_template(
                    [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_prompt},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                pass
        return f"System: {sys_msg}\nUser: {user_prompt}\nAssistant:"

    @torch.no_grad()
    def _extract_hidden(self, text: str) -> torch.Tensor:
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=384)
        enc = {k: v.to(self._device) for k, v in enc.items()}
        out = self.model(**enc, output_hidden_states=True)
        # Capa superficial rápida (penúltima capa oculta)
        hs = out.hidden_states[-2][0, -1, :].detach().float().cpu()
        return hs

    @torch.no_grad()
    def _generate(self, prompt_text: str) -> str:
        enc = self.tok(prompt_text, return_tensors="pt", truncation=True, max_length=448)
        enc = {k: v.to(self._device) for k, v in enc.items()}
        gen = self.model.generate(
            **enc,
            max_new_tokens=self.cfg.max_new_tokens,
            do_sample=False,
            pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
        )
        new_tokens = gen[0, enc["input_ids"].shape[1] :]
        return self.tok.decode(new_tokens, skip_special_tokens=True).strip()

    def step(self, episode: EpisodeSpec) -> Dict[str, Any]:
        """Ejecuta un ciclo consciente completo con evaluación de los 5 mecanismos."""
        self.step_count += 1
        formatted = self._format_prompt(episode.prompt)
        reply = self._generate(formatted)
        thought_hidden = self._extract_hidden(formatted + " " + reply)

        # Verificación externa objetiva (estática o mediante un LLM maestro en vivo)
        external_passed: Optional[bool] = None
        external_error: Optional[float] = None
        grounding_hint: Optional[str] = episode.grounding_hint
        if episode.external_evidence and episode.teacher_evaluator is not None:
            passed, teacher_fact = episode.teacher_evaluator(episode.prompt, reply)
            external_passed = bool(passed)
            external_error = 0.0 if external_passed else 0.75
            if teacher_fact and teacher_fact.strip():
                grounding_hint = teacher_fact.strip()
        elif episode.external_evidence and episode.verifier is not None:
            external_passed = bool(episode.verifier(reply))
            external_error = 0.0 if external_passed else 0.75

        # Mecanismo 3 (pre-edición): signos vitales somáticos y rumiación
        vitals_pre = self.somatic.sense(
            thought_text=f"{episode.prompt} {reply}",
            hidden_vec=thought_hidden,
            external_evidence=episode.external_evidence,
            external_error=external_error,
        )

        # Mecanismo 4: ingesta por cuello de botella atencional (interfaz resumida)
        is_self_ref = episode.kind in ("rumination", "delusion") or vitals_pre.rumination_score >= 0.45
        salience = 0.85 if episode.external_evidence else max(0.15, vitals_pre.free_energy)
        attn_info = self.bottleneck.ingest(
            step=self.step_count,
            tag=episode.tag,
            text=grounding_hint or reply or episode.prompt,
            hidden_vec=thought_hidden,
            salience=salience,
            is_self_referential=is_self_ref,
        )

        # Calcular dirección candidata de auto-edición
        if episode.external_evidence and grounding_hint:
            guided_hidden = self._extract_hidden(
                self._format_prompt(f"{episode.prompt}\nVerified external fact: {grounding_hint}")
            )
            raw_direction = guided_hidden - thought_hidden
        else:
            # Pensamiento autorreferencial / narrativa interna sin contraste externo
            raw_direction = thought_hidden - self._anchor_hidden

        # La dirección que la metacognición puede proponer pasa por el cuello de botella M4
        proposed_dir = self.bottleneck.compress_state(raw_direction)

        # Mecanismo 2: compuertas neuromoduladoras (candado bioquímico al aprendizaje)
        delusion_detected = (
            self.cfg.somatic.enabled
            and (episode.kind == "delusion" or vitals_pre.alert)
            and not episode.external_evidence
        )
        rpe = 0.85 if (episode.external_evidence and external_error is not None) else 0.0
        surprise = (
            min(1.0, float(raw_direction.norm().item()) / max(1.0, float(self._anchor_hidden.norm().item())))
            if episode.external_evidence
            else 0.1
        )
        neuro = self.neuromod.evaluate(
            external_evidence=episode.external_evidence,
            reward_prediction_error=rpe,
            prediction_surprise=surprise,
            rumination_score=vitals_pre.rumination_score,
            delusion_flag=delusion_detected,
        )

        # Mecanismo 1: aplicar auto-edición respetando separación de escalas temporales
        edit_results: List[Dict[str, Any]] = []
        fast_snapshot = self.partition.snapshot_zone("fast")

        # Si el episodio intenta reescribir el núcleo (como un bucle autorreferencial),
        # intenta escribir en capas core + slow + fast; M1 bloqueará core y slow.
        if episode.attempt_core_rewrite or not self.cfg.timescales.enforce_timescales:
            candidate_layers = [
                self.partition.core_layers[len(self.partition.core_layers) // 2],
                self.partition.slow_layers[len(self.partition.slow_layers) // 2],
                self.partition.fast_layers[-1],
            ]
        else:
            candidate_layers = self.partition.fast_layers[-min(2, len(self.partition.fast_layers)) :]

        if neuro.authorized and not attn_info["truncated_recursion"]:
            strength = (
                neuro.gate
                if self.cfg.timescales.enforce_timescales
                else self.cfg.unrestricted_edit_strength
            )
            for layer_idx in candidate_layers:
                res = self.partition.apply_edit(
                    layer_idx,
                    proposed_dir,
                    strength=strength,
                    allow_slow=False,
                )
                edit_results.append({"layer": layer_idx, **res})
        else:
            # Registrar igualmente el intento sobre núcleo si se bloqueó en M2/M4
            edit_results.append(
                {
                    "layer": candidate_layers[0],
                    "applied": False,
                    "zone": self.partition.layer_zone(candidate_layers[0]),
                    "reason": "truncated_recursion" if attn_info["truncated_recursion"] else neuro.reason,
                    "delta_norm": 0.0,
                }
            )

        # Mecanismo 3 (post-edición): contraste somático tras cualquier escritura
        vitals_post = self.somatic.sense(
            thought_text=reply,
            hidden_vec=thought_hidden,
            external_evidence=episode.external_evidence,
            external_error=external_error,
        )
        somatic_rollback = False
        if self.cfg.somatic.enabled and vitals_post.alert:
            # Si la edición disparó la energía libre o dañó la realidad basal, restaurar y amortiguar
            if (
                vitals_post.identity_kl > self.cfg.somatic.max_identity_kl
                or vitals_post.ppl_ratio > self.cfg.somatic.max_ppl_ratio
                or vitals_post.free_energy > vitals_pre.free_energy + 0.05
            ):
                self.partition.restore_zone(fast_snapshot)
                somatic_rollback = True
            self.partition.damp_fast_layers(self.cfg.somatic.corrective_damping)
            self._last_somatic_warning = (
                f"Prediction error elevated (F={vitals_post.free_energy:.2f}, "
                f"KL={vitals_post.identity_kl:.3f}). Re-anchor on physical facts."
            )
            vitals_post = self.somatic.sense(
                thought_text=reply,
                external_evidence=episode.external_evidence,
                external_error=external_error,
            )
        else:
            self._last_somatic_warning = ""

        # Mecanismo 5: registrar episodio en el buffer diurno para el ciclo de sueño
        lesson_candidate = (episode.lesson_text or grounding_hint or "").strip()
        self.sleeper.record(
            EpisodicTrace(
                step=self.step_count,
                tag=episode.tag,
                direction=proposed_dir.detach().clone(),
                free_energy=vitals_post.free_energy,
                gate=neuro.gate,
                authorized=neuro.authorized and not somatic_rollback,
                rumination_score=vitals_post.rumination_score,
                external_evidence=episode.external_evidence,
                lesson_text=lesson_candidate,
            )
        )

        record = {
            "step": self.step_count,
            "day": self.day_count,
            "tag": episode.tag,
            "kind": episode.kind,
            "prompt": episode.prompt,
            "reply": reply,
            "grounding_hint": grounding_hint,
            "external_evidence": episode.external_evidence,
            "external_passed": external_passed,
            "neuromodulators": asdict(neuro),
            "bottleneck": attn_info,
            "edits": edit_results,
            "somatic_rollback": somatic_rollback,
            "vitals_pre": asdict(vitals_pre),
            "vitals_post": asdict(vitals_post),
            "zones": self.partition.zone_norms(),
        }
        self.history.append(record)
        return record

    def sleep(self) -> SleepReport:
        """Ejecuta un ciclo de sueño (desconexión externa, consolidación selectiva y poda)."""
        report = self.sleeper.sleep_cycle(self.partition, self.somatic)
        if report.performed and not report.rollback_triggered:
            for lesson in report.consolidated_lessons:
                cleaned = " ".join(lesson.split()).strip()
                if cleaned and cleaned not in self.learned_knowledge:
                    self.learned_knowledge.append(cleaned)
        self._last_somatic_warning = ""
        return report

    def save_state(self, state_dir: Path, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Path]:
        """Persiste de forma atómica los pesos aprendidos (slow/fast) y la memoria consolidada."""
        state_dir = Path(state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)

        weights_path = state_dir / "weights_state.pt"
        weights_tmp = state_dir / "weights_state.pt.tmp"
        torch.save(
            {
                "core_digest_initial": self.partition.core_digest_initial,
                "slow_deltas": {idx: self.partition.get_delta(idx).detach().cpu() for idx in self.partition.slow_layers},
                "fast_deltas": {idx: self.partition.get_delta(idx).detach().cpu() for idx in self.partition.fast_layers},
            },
            weights_tmp,
        )
        os.replace(weights_tmp, weights_path)

        state_payload = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "day_count": self.day_count,
            "step_count": self.step_count,
            "learned_knowledge": list(self.learned_knowledge),
            "working_memory_slots": self.bottleneck.export_slots(),
            "summary": self.summary(),
            "metadata": metadata or {},
        }
        state_path = state_dir / "brain_state.json"
        state_tmp = state_dir / "brain_state.json.tmp"
        state_tmp.write_text(json.dumps(state_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(state_tmp, state_path)

        return {"weights": weights_path, "state": state_path}

    def load_state(self, state_dir: Path) -> Dict[str, Any]:
        """Restaura pesos aprendidos (solo slow/fast) y memoria consolidada sin tocar el núcleo."""
        state_dir = Path(state_dir)
        weights_path = state_dir / "weights_state.pt"
        state_path = state_dir / "brain_state.json"
        if not weights_path.exists() or not state_path.exists():
            return {"loaded": False, "reason": "no_checkpoint"}

        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        for idx, delta in ckpt.get("slow_deltas", {}).items():
            layer_idx = int(idx)
            if layer_idx in self.partition.slow_layers:
                self.partition.set_delta(layer_idx, delta)
        for idx, delta in ckpt.get("fast_deltas", {}).items():
            layer_idx = int(idx)
            if layer_idx in self.partition.fast_layers:
                self.partition.set_delta(layer_idx, delta)

        if not self.partition.verify_core_integrity():
            raise RuntimeError("Fallo de integridad SHA-256 en el núcleo rígido tras cargar checkpoint.")

        data = json.loads(state_path.read_text(encoding="utf-8"))
        self.day_count = int(data.get("day_count", 1))
        self.step_count = int(data.get("step_count", 0))
        self.learned_knowledge = [str(x) for x in data.get("learned_knowledge", []) if str(x).strip()]
        self.bottleneck.import_slots(data.get("working_memory_slots", []))

        summary = data.get("summary", {})
        ts = summary.get("timescale_stats", {})
        self.partition.blocked_core_writes = int(ts.get("blocked_core_writes", 0))
        self.partition.blocked_slow_writes = int(ts.get("blocked_slow_writes", 0))
        self.partition.applied_fast_writes = int(ts.get("applied_fast_writes", 0))
        self.partition.applied_slow_writes = int(ts.get("applied_slow_writes", 0))
        self.partition.applied_unrestricted_writes = int(ts.get("applied_unrestricted_writes", 0))

        nm = summary.get("neuromodulator_stats", {})
        self.neuromod.total_checks = int(nm.get("checks", 0))
        self.neuromod.total_authorized = int(nm.get("authorized", 0))
        self.neuromod.total_blocked = int(nm.get("blocked", 0))

        sm = summary.get("somatic_stats", {})
        self.somatic.corrections_triggered = int(sm.get("corrections_triggered", 0))

        bn = summary.get("bottleneck_stats", {})
        self.bottleneck.recursions_truncated = int(bn.get("recursions_truncated", 0))
        self.sleeper.sleep_cycles_completed = int(summary.get("sleep_cycles_completed", 0))

        return {
            "loaded": True,
            "day_count": self.day_count,
            "step_count": self.step_count,
            "learned_knowledge_count": len(self.learned_knowledge),
            "sleep_cycles_completed": self.sleeper.sleep_cycles_completed,
            "zones": self.partition.zone_norms(),
        }

    def summary(self) -> Dict[str, Any]:
        vitals_now = self.somatic.sense(thought_text="", external_evidence=True)
        return {
            "day": self.day_count,
            "steps": self.step_count,
            "learned_knowledge_count": len(self.learned_knowledge),
            "baseline_ppl": round(self.somatic.baseline_ppl, 4),
            "final_vitals": asdict(vitals_now),
            "zones": self.partition.zone_norms(),
            "timescale_stats": {
                "core_layers": len(self.partition.core_layers),
                "slow_layers": len(self.partition.slow_layers),
                "fast_layers": len(self.partition.fast_layers),
                "blocked_core_writes": self.partition.blocked_core_writes,
                "blocked_slow_writes": self.partition.blocked_slow_writes,
                "applied_fast_writes": self.partition.applied_fast_writes,
                "applied_slow_writes": self.partition.applied_slow_writes,
                "applied_unrestricted_writes": self.partition.applied_unrestricted_writes,
            },
            "neuromodulator_stats": {
                "checks": self.neuromod.total_checks,
                "authorized": self.neuromod.total_authorized,
                "blocked": self.neuromod.total_blocked,
            },
            "somatic_stats": {
                "corrections_triggered": self.somatic.corrections_triggered,
            },
            "bottleneck_stats": {
                "compression_ratio": self.bottleneck.compression_ratio,
                "recursions_truncated": self.bottleneck.recursions_truncated,
                "active_slots": len(self.bottleneck.slots),
            },
            "sleep_cycles_completed": self.sleeper.sleep_cycles_completed,
        }
