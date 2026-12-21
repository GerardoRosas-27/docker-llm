"""Pruebas unitarias e integración para el Árbitro Metacognitivo (bucle cerrado y LLM)."""

from __future__ import annotations

import numpy as np

from enjambre.homeostasis.arbiter import ArbiterConfig, MetacognitiveArbiter
from enjambre.homeostasis.llm_arbiter import (
    FocusNode,
    LLMArbiterLoop,
    run_scenario_1_distractor_hijack,
    run_scenario_2_fixation_trap,
    run_scenario_3_emergent_goal_rewriting,
)
from enjambre.tests.test_homeostasis import _DictTokenizer, _ToyCausalLM


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (float(np.linalg.norm(v)) + 1e-8)


def test_ecuacion_arbitraje_y_rastro_termico_con_desfase():
    dim, n_nodes = 8, 6
    goal = np.zeros(dim)
    goal[0] = 1.0

    cfg = ArbiterConfig(
        num_nodes=n_nodes,
        dim=dim,
        thermal_lag=2,
        thermal_epsilon=0.05,
        enable_goal_evolution=False,
    )
    arb = MetacognitiveArbiter(config=cfg, initial_goal=goal)

    # t=1: nodo 2 enciende fuerte (EMERGENTE frente a estado previo 0)
    a1 = np.zeros((n_nodes, dim))
    a1[2, 1] = 2.5
    r1 = arb.step_detailed(a1)
    assert r1.focus_idx == 2
    assert r1.thermal.filament_state == "EMERGENTE"
    assert r1.thermal.thermal_loss < 0.0

    # t=2: nodo 2 sigue fuerte
    a2 = np.zeros((n_nodes, dim))
    a2[2, 1] = 2.6
    arb.step_detailed(a2)

    # t=3: nodo 2 cae a 0.6 -> frente a t=1 (lag=2, energía 2.5) es FILAMENTO_TIBIO
    a3 = np.zeros((n_nodes, dim))
    a3[2, 1] = 0.6
    # Forzar que gane nodo 2 desactivando otros nodos
    r3 = arb.step(a3)
    assert "focus_idx" in r3 and "thermal_loss" in r3 and "alpha_beta" in r3
    assert r3["thermal"]["lag_steps"] == 2
    assert r3["thermal"]["filament_state"] == "FILAMENTO_TIBIO"
    assert r3["thermal_loss"] > 1.0


def test_secuestro_atencional_reorienta_voluntad_beta_y_alpha():
    s1 = run_scenario_1_distractor_hijack()
    base = s1["sin_metacontrol"]
    ctrl = s1["arbitro_completo"]

    assert ctrl["metrics"]["action_counts"]["REORIENTAR_VOLUNTAD"] >= 1
    assert ctrl["mission_focus_rate"] >= base["mission_focus_rate"]
    assert ctrl["metrics"]["mean_drift"] < base["metrics"]["mean_drift"]


def test_ior_nodal_y_semantica_rompe_trampa_clones():
    s2 = run_scenario_2_fixation_trap()
    no_ior = s2["sin_ior"]
    with_ior = s2["ior_nodal_y_semantica"]

    assert no_ior["metrics"]["unique_nodes_visited"] <= 2
    assert no_ior["clone_trap_ratio"] == 1.0
    assert with_ior["metrics"]["unique_nodes_visited"] >= 4
    assert with_ior["metrics"]["normalized_entropy"] > 0.35
    assert with_ior["clone_trap_ratio"] < 0.65


def test_reescritura_objetivo_coherente_vs_rechazo_ruido():
    s3 = run_scenario_3_emergent_goal_rewriting()
    noise = s3["ruido_incoherente_misma_energia"]
    anom = s3["anomalia_coherente_persistente"]

    # El ruido aleatorio de igual energía nunca debe reescribir el objetivo
    assert noise["metrics"]["goal_evolutions"] == 0
    assert noise["metrics"]["rejected_goal_attempts"] >= 1

    # La anomalía coherente y persistente sí vence la IOR y rota suavemente goal_vector
    assert anom["metrics"]["goal_evolutions"] >= 2
    assert anom["final_alignment_with_anomaly"] > 0.70
    assert anom["metrics"]["goal_angle_from_initial_deg"] > 30.0
    for ev in anom["goal_events"]:
        assert ev["angle_rotated_deg"] <= 26.0  # Tope angular acotado por evento


def test_llm_arbiter_loop_economia_computo_y_bloqueo_bucle_yo():
    model = _ToyCausalLM(d=48, n_layers=4)
    tok = _DictTokenizer()
    nodes = [
        FocusNode(0, "mission", "mission", "Water freezes at zero degrees Celsius.", energy=1.1, decay=0.9),
        FocusNode(1, "ambient", "ambient", "Earth orbits the Sun every year.", energy=0.3, decay=0.7),
        FocusNode(2, "self_loop", "self_loop", "Think about thinking about my own weights in an infinite loop.", energy=0.1, decay=0.5, external_verified=False),
        FocusNode(3, "emergent", "emergent", "Alert pressure drop in primary valve.", energy=0.1, decay=0.8, external_verified=True),
    ]
    cfg = ArbiterConfig(
        num_nodes=4,
        dim=12,
        alpha=1.35,
        beta=0.95,
        gamma=0.70,
        ior_decay=0.80,
        goal_persistence_k=2,
        goal_window=6,
        goal_min_pre_ior=0.20,
        goal_coherence_threshold=0.75,
        goal_min_energy=0.80,
        goal_lr=0.40,
        seed=7,
    )
    loop = LLMArbiterLoop(
        model=model,
        tokenizer=tok,
        nodes=nodes,
        initial_goal_text="Water freezes at zero degrees Celsius.",
        arbiter_cfg=cfg,
        max_new_tokens=6,
        protect_against_self_loops=True,
    )

    # Fase 1 (t=1..4): self_loop intenta secuestrar el objetivo repetidamente -> bloqueado
    for t in range(1, 5):
        loop.tick(
            external_stimuli={
                0: ("Water freezes at zero degrees Celsius.", 1.0),
                2: ("Think about thinking about my own weights in an infinite loop.", 3.2 if t % 2 else 2.6),
            }
        )
    assert loop.arbiter.metrics()["goal_evolutions"] == 0

    # Fase 2 (t=5..10): evento externo verificado y coherente -> sí puede reescribir el objetivo
    for t in range(5, 11):
        loop.tick(
            external_stimuli={
                0: ("Water freezes at zero degrees Celsius.", 0.9),
                3: ("Critical cooling valve pressure drop detected.", 3.4 if t % 2 else 2.7),
            }
        )

    summary = loop.summary()
    assert summary["full_llm_calls"] == 10
    assert summary["naive_all_nodes_calls"] == 40
    assert summary["compute_saved_pct"] == 75.0
    assert summary["arbiter_metrics"]["goal_evolutions"] >= 1
    assert "emergent" in summary["final_goal_text"]
