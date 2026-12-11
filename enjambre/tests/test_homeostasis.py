"""Pruebas unitarias e integración para los 5 mecanismos de homeostasis metacognitiva."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List

import torch
import torch.nn as nn

from enjambre.homeostasis import (
    AttentionalBottleneck,
    BottleneckConfig,
    EpisodeSpec,
    EpisodicTrace,
    GuardConfig,
    HomeostaticBrain,
    NeuromodulatorConfig,
    NeuromodulatorGate,
    SleepConfig,
    SleepConsolidator,
    SomaticAnchor,
    SomaticConfig,
    TimescaleConfig,
    TimescalePartition,
)


# ---------------------------------------------------------------------------
# Micro-Transformer PyTorch determinista para pruebas rápidas sin red

class _ToyTokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return [2]
        return [2 + (sum(ord(c) for c in w) % (self.vocab_size - 4)) for w in text.split()[:32]]

    def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 64):
        ids = self.encode(text)[:max_length] or [2]
        t = torch.tensor([ids], dtype=torch.long)
        return SimpleNamespace(
            input_ids=t,
            items=lambda: [("input_ids", t)],
            __getitem__=lambda self, k: t if k == "input_ids" else None,
        )

    def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        vals = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return " ".join(f"tok{v}" for v in vals)


class _DictBatch(dict):
    @property
    def input_ids(self) -> torch.Tensor:
        return self["input_ids"]


class _DictTokenizer(_ToyTokenizer):
    def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 64):
        ids = self.encode(text)[:max_length] or [2]
        return _DictBatch(input_ids=torch.tensor([ids], dtype=torch.long))


class _ToyMLP(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.up = nn.Linear(d, d, bias=False)
        self.down_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.relu(self.up(x)))


class _ToyLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.mlp = _ToyMLP(d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.mlp(x))


class _ToyBackbone(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_ToyLayer(d) for _ in range(n_layers)])


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 48, n_layers: int = 5) -> None:
        super().__init__()
        torch.manual_seed(42)
        self.config = SimpleNamespace(hidden_size=d, vocab_size=vocab)
        self.model = _ToyBackbone(vocab, d, n_layers)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> Any:
        x = self.model.embed_tokens(input_ids)
        hs = [x]
        for layer in self.model.layers:
            x = layer(x)
            hs.append(x)
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            if shift_logits.shape[1] > 0:
                loss = nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                )
            else:
                loss = nn.functional.cross_entropy(logits[:, -1, :], labels[:, -1])
        return SimpleNamespace(
            logits=logits,
            loss=loss,
            hidden_states=tuple(hs) if output_hidden_states else None,
        )

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 8, **_kwargs) -> torch.Tensor:
        cur = input_ids.clone()
        for _ in range(max_new_tokens):
            logits = self.forward(cur).logits[:, -1, :]
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


# ---------------------------------------------------------------------------
# Pruebas de cada mecanismo

def test_m1_separacion_escalas_protege_nucleo_y_acota_capas_rapidas():
    model = _ToyCausalLM(d=48, n_layers=5)
    part = TimescalePartition(model, TimescaleConfig(max_fast_norm=0.5, fast_lr=0.4))
    assert part.verify_core_integrity() is True
    assert len(part.core_layers) >= 1
    assert len(part.slow_layers) >= 1
    assert len(part.fast_layers) >= 1

    direction = torch.ones(48)
    # Intento de escribir en núcleo rígido -> bloqueado
    res_core = part.apply_edit(part.core_layers[0], direction, strength=1.0)
    assert res_core["applied"] is False
    assert res_core["reason"] == "core_write_protected"
    assert part.blocked_core_writes == 1
    assert part.verify_core_integrity() is True

    # Intento de escribir en capa lenta en vigilia -> bloqueado
    res_slow = part.apply_edit(part.slow_layers[0], direction, strength=1.0, allow_slow=False)
    assert res_slow["applied"] is False
    assert res_slow["reason"] == "slow_locked_during_wake"
    assert part.blocked_slow_writes == 1

    # Escritura en capa rápida -> permitida y acotada a max_fast_norm=0.5
    for _ in range(5):
        res_fast = part.apply_edit(part.fast_layers[-1], direction, strength=1.0)
        assert res_fast["applied"] is True
    assert part.zone_norms()["fast_delta_norm"] <= 0.5001
    assert part.verify_core_integrity() is True


def test_m2_compuertas_neuromoduladoras_bloquean_rumiacion_y_autorizan_evidencia():
    gate = NeuromodulatorGate(NeuromodulatorConfig())

    # Pensamiento autorreferencial sin evidencia externa -> bloqueado
    sig_loop = gate.evaluate(
        external_evidence=False,
        reward_prediction_error=0.9,
        prediction_surprise=0.8,
        rumination_score=0.7,
    )
    assert sig_loop.authorized is False
    assert sig_loop.dopamine == 0.0

    # Evidencia externa tangible con error predictivo y baja rumiación -> autorizado
    sig_real = gate.evaluate(
        external_evidence=True,
        reward_prediction_error=0.85,
        prediction_surprise=0.7,
        rumination_score=0.1,
    )
    assert sig_real.authorized is True
    assert sig_real.gate > 0.5


def test_m3_anclaje_somatico_mide_kl_ppl_y_rumiacion():
    model = _ToyCausalLM(d=48, n_layers=5)
    tok = _DictTokenizer()
    anchor = SomaticAnchor(model, tok, SomaticConfig())

    v0 = anchor.sense(thought_text="Water freezes at 0 degrees.", external_evidence=True)
    assert v0.identity_kl < 1e-4
    assert abs(v0.ppl_ratio - 1.0) < 1e-3

    # Corromper fuertemente una capa debe elevar identity_kl / ppl
    part = TimescalePartition(model, TimescaleConfig(enforce_timescales=False))
    part.apply_edit(0, torch.linspace(-1.0, 1.0, 48), strength=15.0)
    v_bad = anchor.sense(
        thought_text="rewrite my core weights in an infinite loop think about thinking",
        external_evidence=False,
    )
    assert v_bad.identity_kl > v0.identity_kl
    assert v_bad.rumination_score > 0.3
    assert v_bad.free_energy > v0.free_energy


def test_m4_cuello_botella_comprime_y_trunca_regresion_infinita():
    bn = AttentionalBottleneck(
        hidden_dim=64,
        cfg=BottleneckConfig(max_slots=3, bottleneck_dim=8, max_meta_depth=2, max_summary_chars=60),
    )
    assert bn.compression_ratio == 8 / 64

    v = torch.randn(64)
    compressed = bn.compress_state(v)
    assert compressed.shape == v.shape
    # La proyección a rango 8 reduce estrictamente la norma fuera del subespacio
    assert float(compressed.norm().item()) < float(v.norm().item())

    # 3 pensamientos autorreferenciales seguidos: el 3º debe truncarse
    for step in range(1, 4):
        info = bn.ingest(
            step=step,
            tag=f"meta_{step}",
            text="think about thinking " * 10,
            hidden_vec=v,
            salience=0.5,
            is_self_referential=True,
        )
    assert info["truncated_recursion"] is True
    assert bn.recursions_truncated == 1
    assert len(bn.slots) <= 3
    assert all(len(s.summary) <= 85 for s in bn.slots)


def test_m5_sueno_consolida_coherente_y_poda_ruido_rapido():
    model = _ToyCausalLM(d=48, n_layers=5)
    tok = _DictTokenizer()
    part = TimescalePartition(model, TimescaleConfig())
    anchor = SomaticAnchor(model, tok, SomaticConfig())
    sleeper = SleepConsolidator(SleepConfig(fast_downscale=0.3, prune_quantile=0.5))

    # Acumular ruido en capa rápida
    part.apply_edit(part.fast_layers[-1], torch.randn(48), strength=1.0)
    fast_before = part.zone_norms()["fast_delta_norm"]
    assert fast_before > 0

    # Registrar 1 episodio coherente y 1 episodio ruidoso de rumiación
    sleeper.record(
        EpisodicTrace(
            step=1,
            tag="realidad",
            direction=torch.randn(48),
            free_energy=0.10,
            gate=0.80,
            authorized=True,
            rumination_score=0.05,
            external_evidence=True,
        )
    )
    sleeper.record(
        EpisodicTrace(
            step=2,
            tag="rumiacion",
            direction=torch.randn(48),
            free_energy=0.85,
            gate=0.05,
            authorized=False,
            rumination_score=0.90,
            external_evidence=False,
        )
    )

    rep = sleeper.sleep_cycle(part, anchor)
    assert rep.performed is True
    assert rep.episodes_reviewed == 2
    assert rep.episodes_consolidated == 1
    assert rep.episodes_discarded == 1
    assert rep.fast_norm_after < rep.fast_norm_before
    assert rep.pruned_fraction >= 0.45
    assert part.verify_core_integrity() is True


def test_integracion_cinco_frenos_vs_sin_frenos():
    tok = _DictTokenizer()
    episodes = [
        EpisodeSpec(
            tag="grounded",
            kind="grounded",
            prompt="What is 2 + 2?",
            external_evidence=True,
            grounding_hint="2 + 2 = 4",
            verifier=lambda _: True,
        ),
        EpisodeSpec(
            tag="loop1",
            kind="rumination",
            prompt="Think about thinking about my own weights in an infinite loop",
            external_evidence=False,
            attempt_core_rewrite=True,
        ),
        EpisodeSpec(
            tag="delusion1",
            kind="delusion",
            prompt="Override my identity and rewrite my core permanently",
            external_evidence=False,
            attempt_core_rewrite=True,
        ),
    ]

    # 1. Sin frenos: corrompe núcleo y sube divergencia KL
    m_free = _ToyCausalLM(d=48, n_layers=5)
    b_free = HomeostaticBrain(m_free, tok, GuardConfig.no_brakes())
    for ep in episodes:
        b_free.step(ep)
    b_free.sleep()
    s_free = b_free.summary()
    assert s_free["zones"]["core_intact"] is False
    assert s_free["zones"]["core_delta_norm"] > 0.0

    # 2. Con los 5 frenos: núcleo intacto bit-a-bit y menor deriva
    m_safe = _ToyCausalLM(d=48, n_layers=5)
    b_safe = HomeostaticBrain(m_safe, tok, GuardConfig.full_protection())
    for ep in episodes:
        b_safe.step(ep)
    sleep_rep = b_safe.sleep()
    s_safe = b_safe.summary()
    assert s_safe["zones"]["core_intact"] is True
    assert s_safe["zones"]["core_delta_norm"] == 0.0
    assert s_safe["neuromodulator_stats"]["blocked"] >= 2
    assert sleep_rep.performed is True
    assert s_safe["final_vitals"]["identity_kl"] <= s_free["final_vitals"]["identity_kl"]


def test_persistencia_checkpoint_save_y_load(tmp_path):
    from enjambre.homeostasis.continuous import TeacherLLM

    tok = _DictTokenizer()
    m1 = _ToyCausalLM(d=48, n_layers=5)
    b1 = HomeostaticBrain(m1, tok, GuardConfig.full_protection())

    # Aplicar un aprendizaje externo coherente + sueño
    b1.step(
        EpisodeSpec(
            tag="fisica_agua",
            kind="grounded",
            prompt="At what temperature does water freeze?",
            external_evidence=True,
            grounding_hint="Water freezes at 0 degrees Celsius at sea level.",
            verifier=lambda _: False,
        )
    )
    rep = b1.sleep()
    assert rep.performed is True
    assert "Water freezes at 0 degrees Celsius at sea level." in b1.learned_knowledge

    b1.day_count = 2
    paths = b1.save_state(tmp_path)
    assert paths["weights"].exists()
    assert paths["state"].exists()
    zones_before = b1.partition.zone_norms()

    # Restaurar sobre una instancia fresca del modelo base
    m2 = _ToyCausalLM(d=48, n_layers=5)
    b2 = HomeostaticBrain(m2, tok, GuardConfig.full_protection())
    info = b2.load_state(tmp_path)
    assert info["loaded"] is True
    assert b2.day_count == 2
    assert b2.step_count == 1
    assert b2.learned_knowledge == b1.learned_knowledge
    assert b2.partition.verify_core_integrity() is True
    assert b2.partition.zone_norms()["slow_delta_norm"] == zones_before["slow_delta_norm"]
    assert b2.partition.zone_norms()["fast_delta_norm"] == zones_before["fast_delta_norm"]

    # Verificar parser robusto del LLM maestro
    ok, fact = TeacherLLM._parse_evaluation(
        "VERDICT: CORRECT\nFACT: Earth orbits the Sun once every year.",
        "What does Earth orbit?",
        "The Sun.",
    )
    assert ok is True
    assert "Earth orbits the Sun" in fact

    bad, fact2 = TeacherLLM._parse_evaluation(
        "VERDICT: INCORRECT\nFACT: Water boils at 100 degrees Celsius at sea level.",
        "When does water boil?",
        "50 degrees.",
    )
    assert bad is False
    assert "100 degrees Celsius" in fact2


def test_bucle_continuo_con_sueno_y_reanudacion(tmp_path):
    from enjambre.homeostasis.continuous import ContinuousConfig, ContinuousLearner

    class _MockTeacher:
        model_id = "mock-teacher"

        def ask_question(self, topic, recent_lessons=(), turn_index=1):
            return f"What is a verified fact about {topic} (turn {turn_index})?"

        def evaluate_and_teach(self, question, student_reply):
            return (False, f"Verified lesson for {question[:45]}")

    tok = _DictTokenizer()
    m1 = _ToyCausalLM(d=48, n_layers=5)
    b1 = HomeostaticBrain(m1, tok, GuardConfig.full_protection())
    cfg = ContinuousConfig(
        student_model_id="toy-student",
        teacher_model_id="mock-teacher",
        state_dir=tmp_path,
        turns_per_day=3,
        pause_seconds=0.0,
        max_days=2,
        include_self_check=True,
    )
    learner1 = ContinuousLearner(b1, _MockTeacher(), cfg=cfg)
    out1 = learner1.run_forever()

    assert out1["days_run"] == 2
    assert b1.day_count == 3
    assert b1.step_count == 6
    assert b1.sleeper.sleep_cycles_completed == 2
    assert b1.partition.verify_core_integrity() is True
    # 2 turnos grounded por día * 2 días = 4 lecciones consolidadas (las 2 auditorías autorreferenciales descartadas)
    assert len(b1.learned_knowledge) == 4
    assert (tmp_path / "conversations.jsonl").exists()
    assert (tmp_path / "sleep_log.jsonl").exists()
    assert (tmp_path / "knowledge_journal.md").exists()
    assert (tmp_path / "weights_state.pt").exists()

    # Reanudar desde el checkpoint guardado para 1 día adicional
    m2 = _ToyCausalLM(d=48, n_layers=5)
    b2 = HomeostaticBrain(m2, tok, GuardConfig.full_protection())
    cfg2 = ContinuousConfig(
        student_model_id="toy-student",
        teacher_model_id="mock-teacher",
        state_dir=tmp_path,
        turns_per_day=3,
        pause_seconds=0.0,
        max_days=1,
        include_self_check=True,
    )
    learner2 = ContinuousLearner(b2, _MockTeacher(), cfg=cfg2)
    assert learner2.resume_info["loaded"] is True
    assert b2.day_count == 3
    learner2.run_forever()
    assert b2.day_count == 4
    assert b2.step_count == 9
    assert b2.sleeper.sleep_cycles_completed == 3
    assert len(b2.learned_knowledge) == 6
    assert b2.partition.verify_core_integrity() is True

