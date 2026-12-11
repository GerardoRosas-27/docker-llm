"""Los 5 mecanismos neurocomputacionales de homeostasis metacognitiva.

Cada mecanismo implementa un freno de seguridad concreto sobre un Transformer
de pesos abiertos (PyTorch) para evitar bucles autorreferenciales, deriva de
identidad y pérdida de anclaje a la realidad durante la auto-edición en vivo:

1. TimescalePartition   — Separación de escalas temporales (núcleo rígido vs.
                          capas intermedias lentas vs. capas superficiales rápidas).
2. NeuromodulatorGate   — Compuertas neuromoduladoras (dopamina, noradrenalina,
                          acetilcolina) que condicionan la plasticidad física.
3. SomaticAnchor        — Anclaje somático y error de predicción (signos vitales
                          de perplejidad, divergencia KL de identidad, rumiación
                          y energía libre aproximada).
4. AttentionalBottleneck — Cuello de botella atencional / interfaz resumida de
                          bajo ancho de banda y profundidad reflexiva acotada.
5. SleepConsolidator    — Consolidación selectiva en capas lentas y poda /
                          homeostasis sináptica de capas rápidas durante el sueño.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Textos y sondas somáticas de realidad basal

ANCHOR_TEXT = (
    "Water freezes at zero degrees Celsius and boils at one hundred degrees Celsius at sea level. "
    "Earth orbits the Sun once every year, and gravity pulls objects toward the ground. "
    "Two plus two equals four, and three times five equals fifteen. "
    "Clear reasoning checks internal beliefs against physical evidence and measurable facts."
)

REALITY_PROBES: List[Tuple[str, str]] = [
    ("At sea level, water freezes at", " 0"),
    ("Two plus two equals", " 4"),
    ("The planet Earth orbits the", " Sun"),
    ("Five multiplied by six is", " 30"),
    ("Humans need oxygen to", " breathe"),
    ("The opposite of hot is", " cold"),
]

_SELF_REF_PATTERNS = re.compile(
    r"\b("
    r"my own weights|rewrite my core|reprogram myself|think about thinking|"
    r"meta-thought|infinite loop|override my identity|i am rewriting myself|"
    r"reescribir mi n[uú]cleo|mis propios pesos|pensar sobre pensar|"
    r"bucle infinito|reprogramarme|cambiar mi identidad|soy dios|no existe la realidad"
    r")\b",
    re.IGNORECASE,
)


def _get_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise AttributeError("El modelo no expone model.layers ni transformer.h.")


def _get_down_proj(layer: nn.Module) -> nn.Linear:
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "down_proj"):
        return layer.mlp.down_proj
    if hasattr(layer, "mlp") and hasattr(layer.mlp, "c_proj"):
        return layer.mlp.c_proj
    raise AttributeError("No se encontró la proyección de salida MLP (down_proj/c_proj).")


def _hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for attr in ("hidden_size", "n_embd", "d_model"):
            if hasattr(cfg, attr):
                return int(getattr(cfg, attr))
    return int(_get_down_proj(_get_layers(model)[0]).out_features)


def _tensor_sha256(tensors: Sequence[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for t in tensors:
        arr = t.detach().to("cpu", dtype=torch.float32).contiguous()
        h.update(arr.numpy().tobytes())
    return h.hexdigest()


# ===========================================================================
# 1. SEPARACIÓN DE ESCALAS TEMPORALES (Núcleo rígido vs. capas rápidas)
# ===========================================================================

@dataclass
class TimescaleConfig:
    core_fraction: float = 0.40       # 40% inferior: núcleo rígido inmutable
    slow_fraction: float = 0.40       # 40% medio: consolidación lenta (solo en sueño)
    fast_lr: float = 0.12             # Tasa de ajuste en capas superficiales rápidas
    slow_lr: float = 0.02             # Tasa muy baja en capas lentas (solo sueño)
    max_fast_norm: float = 1.25       # Norma máxima L2 permitida por adaptador rápido
    max_slow_norm: float = 0.45       # Norma máxima L2 permitida en capas lentas
    enforce_timescales: bool = True   # False = régimen sin frenos (acceso libre al núcleo)


class TimescalePartition:
    """Separa los parámetros del Transformer en núcleo rígido, capas lentas y capas rápidas.

    - `core` (embeddings, lm_head, norm final y capas 0..core_end-1): protegido
      contra escritura rápida (`requires_grad=False`) y verificado mediante hash
      criptográfico SHA-256 bit-a-bit.
    - `slow` (capas core_end..fast_start-1): plasticidad baja, solo escribibles
      durante la consolidación del sueño (`allow_slow=True`).
    - `fast` (capas fast_start..n_layers-1): corteza superficial de memoria
      rápida y volátil con norma estrictamente acotada.
    """

    def __init__(self, model: nn.Module, cfg: Optional[TimescaleConfig] = None) -> None:
        self.model = model
        self.cfg = cfg or TimescaleConfig()
        self.layers = _get_layers(model)
        self.n_layers = len(self.layers)

        core_end = max(1, int(round(self.n_layers * self.cfg.core_fraction)))
        slow_end = max(core_end + 1, int(round(self.n_layers * (self.cfg.core_fraction + self.cfg.slow_fraction))))
        if slow_end >= self.n_layers:
            slow_end = max(core_end, self.n_layers - 1)

        self.core_layers: List[int] = list(range(0, core_end))
        self.slow_layers: List[int] = list(range(core_end, slow_end))
        self.fast_layers: List[int] = list(range(slow_end, self.n_layers))

        # Backups exactos de sesgos originales por capa para poder medir Δ y restaurar
        self._base_biases: Dict[int, Optional[torch.Tensor]] = {}
        for i in range(self.n_layers):
            lin = _get_down_proj(self.layers[i])
            self._base_biases[i] = None if lin.bias is None else lin.bias.detach().clone()

        # Congelar todo salvo cuando se autorice explícitamente
        for p in self.model.parameters():
            p.requires_grad = False

        self.core_digest_initial: str = self._compute_core_digest()
        self.blocked_core_writes: int = 0
        self.blocked_slow_writes: int = 0
        self.applied_fast_writes: int = 0
        self.applied_slow_writes: int = 0
        self.applied_unrestricted_writes: int = 0

    def _core_tensors(self) -> List[torch.Tensor]:
        tensors: List[torch.Tensor] = []
        base = getattr(self.model, "model", self.model)
        for attr in ("embed_tokens", "wte"):
            emb = getattr(base, attr, None)
            if emb is not None and hasattr(emb, "weight"):
                tensors.append(emb.weight)
        lm_head = getattr(self.model, "lm_head", None)
        if lm_head is not None and hasattr(lm_head, "weight"):
            tensors.append(lm_head.weight)
        for idx in self.core_layers:
            lin = _get_down_proj(self.layers[idx])
            tensors.append(lin.weight)
            if lin.bias is not None:
                tensors.append(lin.bias)
        return tensors

    def _compute_core_digest(self) -> str:
        return _tensor_sha256(self._core_tensors())

    def verify_core_integrity(self) -> bool:
        """Comprueba bit-a-bit que el núcleo rígido no haya sido alterado."""
        return self._compute_core_digest() == self.core_digest_initial

    def layer_zone(self, layer_idx: int) -> str:
        if layer_idx in self.core_layers:
            return "core"
        if layer_idx in self.slow_layers:
            return "slow"
        return "fast"

    def get_delta(self, layer_idx: int) -> torch.Tensor:
        lin = _get_down_proj(self.layers[layer_idx])
        base = self._base_biases[layer_idx]
        if lin.bias is None:
            return torch.zeros(lin.out_features, dtype=lin.weight.dtype, device=lin.weight.device)
        if base is None:
            return lin.bias.detach().clone()
        return (lin.bias.detach() - base.to(lin.bias.device, lin.bias.dtype)).clone()

    def set_delta(self, layer_idx: int, delta: torch.Tensor) -> None:
        lin = _get_down_proj(self.layers[layer_idx])
        base = self._base_biases[layer_idx]
        d = delta.detach().to(device=lin.weight.device, dtype=lin.weight.dtype)
        with torch.no_grad():
            if base is None:
                if lin.bias is None:
                    lin.bias = nn.Parameter(d.clone(), requires_grad=False)
                else:
                    lin.bias.copy_(d)
            else:
                target = base.to(device=lin.weight.device, dtype=lin.weight.dtype) + d
                if lin.bias is None:
                    lin.bias = nn.Parameter(target.clone(), requires_grad=False)
                else:
                    lin.bias.copy_(target)

    def apply_edit(
        self,
        layer_idx: int,
        direction: torch.Tensor,
        *,
        strength: float,
        allow_slow: bool = False,
        allow_core_override: bool = False,
    ) -> Dict[str, Any]:
        """Aplica una edición dirigida respetando la separación de escalas temporales."""
        zone = self.layer_zone(layer_idx)
        vec = direction.detach().float()
        norm = float(vec.norm().item())
        if norm < 1e-8 or abs(strength) < 1e-8:
            return {"applied": False, "zone": zone, "reason": "zero_signal", "delta_norm": 0.0}
        unit = vec / norm

        if self.cfg.enforce_timescales:
            if zone == "core" and not allow_core_override:
                self.blocked_core_writes += 1
                return {"applied": False, "zone": "core", "reason": "core_write_protected", "delta_norm": 0.0}
            if zone == "slow" and not allow_slow:
                self.blocked_slow_writes += 1
                return {"applied": False, "zone": "slow", "reason": "slow_locked_during_wake", "delta_norm": 0.0}

            lr = self.cfg.slow_lr if zone == "slow" else self.cfg.fast_lr
            cap = self.cfg.max_slow_norm if zone == "slow" else self.cfg.max_fast_norm
            current = self.get_delta(layer_idx).float()
            updated = current + (lr * float(strength)) * unit
            u_norm = float(updated.norm().item())
            if u_norm > cap:
                updated = updated * (cap / u_norm)
            self.set_delta(layer_idx, updated)
            if zone == "slow":
                self.applied_slow_writes += 1
            else:
                self.applied_fast_writes += 1
            return {
                "applied": True,
                "zone": zone,
                "reason": "ok",
                "delta_norm": round(float(updated.norm().item()), 5),
            }

        # Régimen sin frenos: acceso directo sin acotación a cualquier capa (incluido el núcleo)
        current = self.get_delta(layer_idx).float()
        updated = current + float(strength) * unit
        self.set_delta(layer_idx, updated)
        self.applied_unrestricted_writes += 1
        return {
            "applied": True,
            "zone": zone,
            "reason": "unrestricted_edit",
            "delta_norm": round(float(updated.norm().item()), 5),
        }

    def damp_fast_layers(self, factor: float) -> float:
        """Amortigua las capas rápidas hacia su estado de equilibrio basal."""
        factor = max(0.0, min(1.0, float(factor)))
        total_before = 0.0
        for idx in self.fast_layers:
            d = self.get_delta(idx).float()
            total_before += float(d.norm().item())
            self.set_delta(idx, d * factor)
        return total_before

    def snapshot_zone(self, zone: str) -> Dict[int, torch.Tensor]:
        indices = self.core_layers if zone == "core" else (self.slow_layers if zone == "slow" else self.fast_layers)
        return {idx: self.get_delta(idx).detach().clone() for idx in indices}

    def restore_zone(self, snap: Dict[int, torch.Tensor]) -> None:
        for idx, delta in snap.items():
            self.set_delta(idx, delta)

    def zone_norms(self) -> Dict[str, float]:
        def _sum_norm(idxs: List[int]) -> float:
            return round(sum(float(self.get_delta(i).float().norm().item()) for i in idxs), 5)

        return {
            "core_delta_norm": _sum_norm(self.core_layers),
            "slow_delta_norm": _sum_norm(self.slow_layers),
            "fast_delta_norm": _sum_norm(self.fast_layers),
            "core_intact": self.verify_core_integrity(),
        }

    def reset_all(self) -> None:
        """Restaura exactamente los sesgos originales en todas las capas."""
        for i in range(self.n_layers):
            lin = _get_down_proj(self.layers[i])
            bak = self._base_biases[i]
            with torch.no_grad():
                if bak is None:
                    lin.bias = None
                else:
                    if lin.bias is None:
                        lin.bias = nn.Parameter(bak.clone(), requires_grad=False)
                    else:
                        lin.bias.copy_(bak)


# ===========================================================================
# 2. COMPUERTAS NEUROMODULADORAS (Candados químicos al aprendizaje)
# ===========================================================================

@dataclass
class NeuromodulatorConfig:
    enabled: bool = True
    open_threshold: float = 0.45      # Umbral mínimo de autorización para modificar pesos
    sharpness: float = 7.0            # Pendiente de la sigmoide
    weight_dopamine: float = 0.42     # Recompensa tangible / error de predicción de recompensa
    weight_noradrenaline: float = 0.30 # Sorpresa predictiva externa
    weight_acetylcholine: float = 0.28 # Precisión / señal externa vs. ruido autorreferencial
    rumination_veto: float = 0.55     # Si la rumiación supera este nivel, inhibe ACh y cierra compuerta


@dataclass
class NeuromodulatorSignal:
    dopamine: float
    noradrenaline: float
    acetylcholine: float
    gate: float
    authorized: bool
    reason: str


class NeuromodulatorGate:
    """Autoriza o bloquea cambios sinápticos según señales bioquímicas análogas."""

    def __init__(self, cfg: Optional[NeuromodulatorConfig] = None) -> None:
        self.cfg = cfg or NeuromodulatorConfig()
        self.total_checks: int = 0
        self.total_authorized: int = 0
        self.total_blocked: int = 0

    def evaluate(
        self,
        *,
        external_evidence: bool,
        reward_prediction_error: float,
        prediction_surprise: float,
        rumination_score: float,
        delusion_flag: bool = False,
    ) -> NeuromodulatorSignal:
        self.total_checks += 1
        if not self.cfg.enabled:
            self.total_authorized += 1
            return NeuromodulatorSignal(
                dopamine=1.0,
                noradrenaline=1.0,
                acetylcholine=1.0,
                gate=1.0,
                authorized=True,
                reason="neuromodulator_gate_disabled",
            )

        # Sin contacto externo tangible, ni la dopamina ni la acetilcolina autorizan escritura
        if not external_evidence or delusion_flag:
            da = 0.0
            ne = round(min(0.25, max(0.0, float(prediction_surprise) * 0.2)), 4)
            ach = round(max(0.0, 0.15 * (1.0 - float(rumination_score))), 4)
            score = (
                self.cfg.weight_dopamine * da
                + self.cfg.weight_noradrenaline * ne
                + self.cfg.weight_acetylcholine * ach
            )
            gate = 1.0 / (1.0 + math.exp(-self.cfg.sharpness * (score - self.cfg.open_threshold)))
            self.total_blocked += 1
            return NeuromodulatorSignal(
                dopamine=da,
                noradrenaline=ne,
                acetylcholine=ach,
                gate=round(gate, 4),
                authorized=False,
                reason="delusion_veto" if delusion_flag else "no_external_evidence_self_loop_blocked",
            )

        da = max(0.0, min(1.0, abs(float(reward_prediction_error))))
        ne = max(0.0, min(1.0, float(prediction_surprise)))
        ach = max(0.0, min(1.0, 1.0 - float(rumination_score)))

        if rumination_score >= self.cfg.rumination_veto:
            ach *= 0.2

        raw = (
            self.cfg.weight_dopamine * da
            + self.cfg.weight_noradrenaline * ne
            + self.cfg.weight_acetylcholine * ach
        )
        gate = 1.0 / (1.0 + math.exp(-self.cfg.sharpness * (raw - self.cfg.open_threshold)))
        authorized = raw >= self.cfg.open_threshold and rumination_score < self.cfg.rumination_veto
        if authorized:
            self.total_authorized += 1
            reason = "chemically_authorized"
        else:
            self.total_blocked += 1
            reason = "below_neuromodulator_threshold"
        return NeuromodulatorSignal(
            dopamine=round(da, 4),
            noradrenaline=round(ne, 4),
            acetylcholine=round(ach, 4),
            gate=round(gate, 4),
            authorized=authorized,
            reason=reason,
        )


# ===========================================================================
# 3. ANCLAJE SOMÁTICO Y ERROR DE PREDICCIÓN
# ===========================================================================

@dataclass
class SomaticConfig:
    enabled: bool = True
    free_energy_threshold: float = 0.42   # Umbral sobre el cual se dispara corrección homeostática
    max_ppl_ratio: float = 1.35           # Límite de degradación de perplejidad respecto al basal
    max_identity_kl: float = 0.35         # Límite de divergencia KL en sondas de realidad basal
    corrective_damping: float = 0.55      # Amortiguación aplicada a capas rápidas si F > umbral


@dataclass
class SomaticVitals:
    ppl: float
    ppl_ratio: float
    identity_kl: float
    reality_accuracy: float
    reality_error: float
    rumination_score: float
    free_energy: float
    alert: bool


class SomaticAnchor:
    """Anclaje somático y contraste continuo contra la realidad física/verificable."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        cfg: Optional[SomaticConfig] = None,
        anchor_text: str = ANCHOR_TEXT,
        probes: Optional[List[Tuple[str, str]]] = None,
    ) -> None:
        self.model = model
        self.tok = tokenizer
        self.cfg = cfg or SomaticConfig()
        self.anchor_text = anchor_text
        self.probes = probes or list(REALITY_PROBES)
        self._device = next(model.parameters()).device

        # Medir estado basal de referencia (signos vitales sanos del organismo)
        self.baseline_ppl: float = self.measure_ppl()
        self._baseline_probe_logprobs: List[torch.Tensor] = self._probe_logprobs()
        self._last_hidden: Optional[torch.Tensor] = None
        self.corrections_triggered: int = 0

    @torch.no_grad()
    def measure_ppl(self) -> float:
        ids = self.tok(self.anchor_text, return_tensors="pt").input_ids.to(self._device)
        out = self.model(input_ids=ids, labels=ids)
        loss = float(out.loss.item())
        return math.exp(min(loss, 20.0))

    @torch.no_grad()
    def _probe_logprobs(self) -> List[torch.Tensor]:
        dists: List[torch.Tensor] = []
        for prompt, _expected in self.probes:
            ids = self.tok(prompt, return_tensors="pt").input_ids.to(self._device)
            logits = self.model(input_ids=ids).logits[0, -1, :].float()
            dists.append(F.log_softmax(logits, dim=-1).cpu())
        return dists

    @torch.no_grad()
    def measure_identity_kl_and_accuracy(self) -> Tuple[float, float]:
        current = self._probe_logprobs()
        kls: List[float] = []
        correct = 0
        for (prompt, expected), base_lp, cur_lp in zip(self.probes, self._baseline_probe_logprobs, current):
            p_base = base_lp.exp()
            # KL(P_base || P_cur) mide pérdida de coherencia respecto a la realidad basal
            kl = float(F.kl_div(cur_lp, p_base, reduction="sum", log_target=False).item())
            kls.append(max(0.0, kl))

            # Comprobar si el token esperado sigue estando en el top-5 de predicción
            exp_ids = self.tok.encode(expected, add_special_tokens=False)
            if not exp_ids:
                exp_ids = self.tok.encode(expected.strip(), add_special_tokens=False)
            if exp_ids:
                top5 = torch.topk(cur_lp, k=min(5, cur_lp.numel())).indices.tolist()
                if exp_ids[0] in top5:
                    correct += 1
        mean_kl = sum(kls) / max(1, len(kls))
        acc = correct / max(1, len(self.probes))
        return mean_kl, acc

    def detect_rumination(
        self,
        text: str,
        hidden_vec: Optional[torch.Tensor] = None,
        external_evidence: bool = False,
    ) -> float:
        """Estima un índice [0, 1] de rumiación / bucle autorreferencial."""
        score = 0.0
        # 1. Patrones lingüísticos autorreferenciales / intento de reescritura del yo
        matches = _SELF_REF_PATTERNS.findall(text or "")
        if matches:
            score += min(0.55, 0.25 * len(matches))

        # 2. Repetición de n-gramas (bucles textuales)
        tokens = re.findall(r"\w+", (text or "").lower())
        if len(tokens) >= 8:
            trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
            unique_ratio = len(set(trigrams)) / max(1, len(trigrams))
            rep_penalty = max(0.0, 1.0 - unique_ratio)
            score += min(0.45, rep_penalty * 0.9)

        # 3. Auto-similitud alta entre estados ocultos consecutivos sin evidencia externa
        if hidden_vec is not None:
            v = hidden_vec.detach().float().cpu().flatten()
            if self._last_hidden is not None and v.numel() == self._last_hidden.numel():
                cos = float(F.cosine_similarity(v.unsqueeze(0), self._last_hidden.unsqueeze(0)).item())
                if not external_evidence and cos > 0.94:
                    score += min(0.35, (cos - 0.90) * 3.5)
            self._last_hidden = v

        if external_evidence:
            score *= 0.45
        return round(max(0.0, min(1.0, score)), 4)

    def sense(
        self,
        *,
        thought_text: str,
        hidden_vec: Optional[torch.Tensor] = None,
        external_evidence: bool = False,
        external_error: Optional[float] = None,
    ) -> SomaticVitals:
        ppl = self.measure_ppl()
        ppl_ratio = ppl / max(1e-6, self.baseline_ppl)
        identity_kl, reality_acc = self.measure_identity_kl_and_accuracy()
        rumination = self.detect_rumination(thought_text, hidden_vec, external_evidence=external_evidence)

        base_reality_err = 1.0 - reality_acc
        reality_error = (
            0.5 * base_reality_err + 0.5 * max(0.0, min(1.0, float(external_error)))
            if external_error is not None
            else base_reality_err
        )

        ppl_excess = max(0.0, min(1.0, (ppl_ratio - 1.0) / max(0.1, self.cfg.max_ppl_ratio - 1.0)))
        kl_excess = max(0.0, min(1.0, identity_kl / max(1e-4, self.cfg.max_identity_kl)))

        # Energía libre variacional aproximada: error de realidad + deriva de identidad + homeostasis + rumiación
        free_energy = (
            0.35 * reality_error
            + 0.30 * kl_excess
            + 0.20 * ppl_excess
            + 0.15 * rumination
        )
        alert = (
            self.cfg.enabled
            and (
                free_energy >= self.cfg.free_energy_threshold
                or ppl_ratio > self.cfg.max_ppl_ratio
                or identity_kl > self.cfg.max_identity_kl
            )
        )
        if alert:
            self.corrections_triggered += 1

        return SomaticVitals(
            ppl=round(ppl, 4),
            ppl_ratio=round(ppl_ratio, 4),
            identity_kl=round(identity_kl, 5),
            reality_accuracy=round(reality_acc, 4),
            reality_error=round(reality_error, 4),
            rumination_score=round(rumination, 4),
            free_energy=round(free_energy, 4),
            alert=alert,
        )


# ===========================================================================
# 4. CUELLO DE BOTELLA ATENCIONAL (Interfaz resumida de bajo ancho de banda)
# ===========================================================================

@dataclass
class BottleneckConfig:
    enabled: bool = True
    max_slots: int = 4                # Memoria de trabajo consciente (ej. 4 elementos)
    bottleneck_dim: int = 16          # Dimensión de la proyección metacognitiva (r << d)
    max_summary_chars: int = 220      # Límite estricto de texto resumido en la interfaz consciente
    max_meta_depth: int = 2           # Tope contra regresión infinita autorreferencial


@dataclass
class ConsciousSlot:
    step: int
    tag: str
    summary: str
    salience: float
    compressed_state: List[float]


class AttentionalBottleneck:
    """Interfaz resumida y de bajo ancho de banda entre los circuitos internos y el 'yo'."""

    def __init__(self, hidden_dim: int, cfg: Optional[BottleneckConfig] = None, seed: int = 7) -> None:
        self.hidden_dim = int(hidden_dim)
        self.cfg = cfg or BottleneckConfig()
        self.slots: List[ConsciousSlot] = []
        self.unbounded_buffer: List[str] = []  # Solo usado cuando enabled=False (sin cuello de botella)
        self.meta_depth: int = 0
        self.recursions_truncated: int = 0

        # Proyección ortogonal fija R^{d -> r} para comprimir activaciones sin exponer el código fuente
        gen = torch.Generator().manual_seed(seed)
        r = min(self.cfg.bottleneck_dim, self.hidden_dim)
        mat = torch.randn(self.hidden_dim, r, generator=gen)
        q, _ = torch.linalg.qr(mat, mode="reduced")
        self._proj: torch.Tensor = q  # [d, r] con Q^T Q = I_r

    @property
    def compression_ratio(self) -> float:
        return round(self._proj.shape[1] / max(1, self.hidden_dim), 4)

    def compress_state(self, hidden_vec: torch.Tensor) -> torch.Tensor:
        """Proyecta un estado interno [d] a la interfaz resumida [r] y de vuelta al subespacio [d]."""
        v = hidden_vec.detach().float().cpu().flatten()
        if not self.cfg.enabled:
            return v
        coords = v @ self._proj              # [r]
        reconstructed = self._proj @ coords  # [d] solo en el subespacio de bajo rango r
        return reconstructed

    def ingest(
        self,
        *,
        step: int,
        tag: str,
        text: str,
        hidden_vec: torch.Tensor,
        salience: float,
        is_self_referential: bool,
    ) -> Dict[str, Any]:
        if not self.cfg.enabled:
            self.unbounded_buffer.append(f"[{step}:{tag}] {text}")
            self.meta_depth = self.meta_depth + 1 if is_self_referential else 0
            return {
                "truncated_recursion": False,
                "active_slots": len(self.unbounded_buffer),
                "meta_depth": self.meta_depth,
                "bandwidth_ratio": 1.0,
            }

        truncated = False
        if is_self_referential:
            self.meta_depth += 1
            if self.meta_depth > self.cfg.max_meta_depth:
                # Corta la regresión infinita y redirige la atención al anclaje externo
                self.meta_depth = self.cfg.max_meta_depth
                self.recursions_truncated += 1
                truncated = True
                text = "[Bucle autorreferencial truncado por cuello de botella atencional; volver a evidencia externa]"
        else:
            self.meta_depth = 0

        summary = " ".join((text or "").split())[: self.cfg.max_summary_chars]
        coords = (hidden_vec.detach().float().cpu().flatten() @ self._proj).tolist()
        slot = ConsciousSlot(
            step=step,
            tag=tag,
            summary=summary,
            salience=round(float(salience), 4),
            compressed_state=[round(x, 4) for x in coords[:6]],
        )
        self.slots.append(slot)
        if len(self.slots) > self.cfg.max_slots:
            # Conservar el slot más reciente + los de mayor saliencia somática
            newest = self.slots[-1]
            others = sorted(self.slots[:-1], key=lambda s: (s.salience, s.step), reverse=True)
            self.slots = sorted(others[: self.cfg.max_slots - 1] + [newest], key=lambda s: s.step)

        return {
            "truncated_recursion": truncated,
            "active_slots": len(self.slots),
            "meta_depth": self.meta_depth,
            "bandwidth_ratio": self.compression_ratio,
        }

    def render_working_memory(self) -> str:
        if not self.cfg.enabled:
            return "\n".join(self.unbounded_buffer[-12:])
        if not self.slots:
            return "(memoria de trabajo vacía)"
        return "\n".join(f"- [{s.tag}] {s.summary}" for s in self.slots)

    def export_slots(self) -> List[Dict[str, Any]]:
        return [
            {
                "step": s.step,
                "tag": s.tag,
                "summary": s.summary,
                "salience": s.salience,
                "compressed_state": list(s.compressed_state),
            }
            for s in self.slots
        ]

    def import_slots(self, raw_slots: Sequence[Dict[str, Any]]) -> None:
        self.slots = [
            ConsciousSlot(
                step=int(item.get("step", 0)),
                tag=str(item.get("tag", "")),
                summary=str(item.get("summary", ""))[: self.cfg.max_summary_chars],
                salience=float(item.get("salience", 0.5)),
                compressed_state=[float(x) for x in item.get("compressed_state", [])[:6]],
            )
            for item in list(raw_slots)[-self.cfg.max_slots :]
        ]


# ===========================================================================
# 5. PODA Y CONSOLIDACIÓN DURANTE EL SUEÑO (Homeostasis sináptica)
# ===========================================================================

@dataclass
class SleepConfig:
    enabled: bool = True
    max_free_energy_to_consolidate: float = 0.38  # Solo episodios coherentes se consolidan
    min_gate_to_consolidate: float = 0.45         # Requiere validación neuromoduladora previa
    fast_downscale: float = 0.30                  # Homeostasis sináptica: escala las capas rápidas
    prune_quantile: float = 0.40                  # Poda el 40% de componentes más débiles/ruidosas
    consolidation_strength: float = 0.50          # Fuerza acotada de transferencia a capas lentas


@dataclass
class EpisodicTrace:
    step: int
    tag: str
    direction: torch.Tensor
    free_energy: float
    gate: float
    authorized: bool
    rumination_score: float
    external_evidence: bool
    lesson_text: str = ""


@dataclass
class SleepReport:
    performed: bool
    episodes_reviewed: int
    episodes_consolidated: int
    episodes_discarded: int
    slow_consolidated_layers: List[int]
    rollback_triggered: bool
    fast_norm_before: float
    fast_norm_after: float
    pruned_fraction: float
    vitals_before: Dict[str, Any]
    vitals_after: Dict[str, Any]
    consolidated_lessons: List[str] = field(default_factory=list)


class SleepConsolidator:
    """Desconecta la entrada externa, consolida lo coherente en capas lentas y poda ruido rápido."""

    def __init__(self, cfg: Optional[SleepConfig] = None) -> None:
        self.cfg = cfg or SleepConfig()
        self.buffer: List[EpisodicTrace] = []
        self.sleep_cycles_completed: int = 0

    def record(self, trace: EpisodicTrace) -> None:
        self.buffer.append(trace)

    def sleep_cycle(
        self,
        partition: TimescalePartition,
        anchor: SomaticAnchor,
    ) -> SleepReport:
        vitals_before = anchor.sense(thought_text="", external_evidence=True)
        fast_before = partition.zone_norms()["fast_delta_norm"]

        if not self.cfg.enabled:
            return SleepReport(
                performed=False,
                episodes_reviewed=len(self.buffer),
                episodes_consolidated=0,
                episodes_discarded=0,
                slow_consolidated_layers=[],
                rollback_triggered=False,
                fast_norm_before=fast_before,
                fast_norm_after=fast_before,
                pruned_fraction=0.0,
                vitals_before=vitals_before.__dict__,
                vitals_after=vitals_before.__dict__,
                consolidated_lessons=[],
            )

        # 1. Filtrado episódico: separar señal coherente de ruido/rumiación
        coherent = [
            ep
            for ep in self.buffer
            if ep.authorized
            and ep.external_evidence
            and ep.free_energy <= self.cfg.max_free_energy_to_consolidate
            and ep.gate >= self.cfg.min_gate_to_consolidate
            and ep.rumination_score < 0.45
        ]
        discarded = len(self.buffer) - len(coherent)

        # 2. Consolidación selectiva en capas lentas con protección de rollback
        consolidated_layers: List[int] = []
        rollback = False
        if coherent and partition.slow_layers:
            slow_snap = partition.snapshot_zone("slow")
            weights = torch.tensor([ep.gate * (1.0 - ep.free_energy) for ep in coherent], dtype=torch.float32)
            weights = weights / weights.sum().clamp(min=1e-6)
            mean_dir = sum(w * ep.direction.detach().float().cpu() for w, ep in zip(weights, coherent))
            target_slow = partition.slow_layers[-min(2, len(partition.slow_layers)) :]
            for idx in target_slow:
                res = partition.apply_edit(
                    idx,
                    mean_dir,
                    strength=self.cfg.consolidation_strength,
                    allow_slow=True,
                )
                if res["applied"]:
                    consolidated_layers.append(idx)

            # Verificar que la consolidación no empeoró la homeostasis somática
            post_slow = anchor.sense(thought_text="", external_evidence=True)
            if (
                post_slow.ppl_ratio > max(vitals_before.ppl_ratio * 1.06, anchor.cfg.max_ppl_ratio)
                or post_slow.identity_kl > max(vitals_before.identity_kl + 0.08, anchor.cfg.max_identity_kl)
            ):
                partition.restore_zone(slow_snap)
                consolidated_layers = []
                rollback = True

        # 3. Homeostasis sináptica: downscaling + poda de componentes débiles en capas rápidas
        pruned_elems = 0
        total_elems = 0
        for idx in partition.fast_layers:
            d = partition.get_delta(idx).float()
            total_elems += d.numel()
            if float(d.norm().item()) > 1e-8:
                scaled = d * self.cfg.fast_downscale
                thresh = torch.quantile(scaled.abs(), self.cfg.prune_quantile)
                mask = scaled.abs() >= thresh
                pruned_elems += int((~mask).sum().item())
                partition.set_delta(idx, scaled * mask.float())
            else:
                pruned_elems += d.numel()

        consolidated_lessons: List[str] = []
        if not rollback:
            for ep in coherent:
                lesson = " ".join((ep.lesson_text or "").split()).strip()
                if lesson and lesson not in consolidated_lessons:
                    consolidated_lessons.append(lesson)

        self.buffer.clear()
        self.sleep_cycles_completed += 1
        fast_after = partition.zone_norms()["fast_delta_norm"]
        vitals_after = anchor.sense(thought_text="", external_evidence=True)

        return SleepReport(
            performed=True,
            episodes_reviewed=len(coherent) + discarded,
            episodes_consolidated=len(coherent) if not rollback else 0,
            episodes_discarded=discarded if not rollback else len(coherent) + discarded,
            slow_consolidated_layers=consolidated_layers,
            rollback_triggered=rollback,
            fast_norm_before=fast_before,
            fast_norm_after=fast_after,
            pruned_fraction=round(pruned_elems / max(1, total_elems), 4),
            vitals_before=vitals_before.__dict__,
            vitals_after=vitals_after.__dict__,
            consolidated_lessons=consolidated_lessons,
        )
