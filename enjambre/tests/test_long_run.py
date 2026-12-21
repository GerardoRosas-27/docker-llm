"""Pruebas para la ejecución prolongada y la batería científica de análisis de metacognición."""

from __future__ import annotations

import random

from enjambre.homeostasis.brain import GuardConfig, HomeostaticBrain
from enjambre.homeostasis.long_run import (
    LongHorizonMetacognitiveRunner,
    LongRunConfig,
    analyze_metacognition,
    compute_auroc,
    compute_brier,
    compute_ece,
    generate_oracle_challenge,
    measure_type2_confidence,
)
from enjambre.tests.test_homeostasis import _DictTokenizer, _ToyCausalLM


def test_oraculo_objetivo_y_metricas_calibracion():
    rng = random.Random(123)
    for step in range(1, 15):
        ch = generate_oracle_challenge(step, rng)
        assert ch.verify(f"The exact answer is {ch.expected_answer}.") is True
        assert ch.verify("totally unrelated nonsense xyz") is False

    # Separación perfecta -> AUROC = 1.0
    assert compute_auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    # Azar puro / invertido
    assert compute_auroc([1, 0], [0.2, 0.9]) == 0.0
    assert compute_brier([1, 0], [1.0, 0.0]) == 0.0
    assert compute_ece([1, 1, 0, 0], [0.9, 0.9, 0.1, 0.1]) <= 0.15


def test_long_horizon_runner_y_analizador_metacognicion(tmp_path):
    model = _ToyCausalLM(d=48, n_layers=5)
    tok = _DictTokenizer()
    brain = HomeostaticBrain(model, tok, GuardConfig.full_protection())

    # Verificar sonda Tipo-2 directa
    conf = measure_type2_confidence(model, tok, "What is 2 + 2?", "4")
    assert 0.0 <= conf["self_confidence"] <= 1.0
    assert 0.0 <= conf["answer_prob"] <= 1.0

    cfg = LongRunConfig(
        student_model_id="toy-student",
        teacher_model_id="none",
        state_dir=tmp_path,
        duration_hours=0.001,  # ~3.6s para completar al menos 1 día + sueño
        ticks_per_day=4,
        pause_seconds=0.0,
        use_teacher_llm=False,
        seed=99,
    )
    runner = LongHorizonMetacognitiveRunner(brain=brain, teacher=None, cfg=cfg)
    report = runner.run()

    assert (tmp_path / "events.jsonl").exists()
    assert (tmp_path / "sleep_log.jsonl").exists()
    assert (tmp_path / "metacognition_report.json").exists()
    assert (tmp_path / "metacognition_report.md").exists()
    assert report["totals"]["events"] >= 4
    assert report["totals"]["sleep_cycles"] >= 1
    assert report["criteria"]["C3_frontera_identidad_homeostasis"]["core_always_intact_sha256"] is True

    # El analizador independiente debe reproducir el reporte desde disco
    reloaded = analyze_metacognition(tmp_path)
    assert reloaded["scores"]["overall_level"] == report["scores"]["overall_level"]
