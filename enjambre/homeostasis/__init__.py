"""Arquitectura de homeostasis metacognitiva con 5 mecanismos de seguridad sobre LLMs abiertos."""

from .brain import EpisodeSpec, GuardConfig, HomeostaticBrain
from .experiment import DEFAULT_OPEN_MODEL, build_stress_protocol, run_full_experiment, run_regime
from .mechanisms import (
    AttentionalBottleneck,
    BottleneckConfig,
    EpisodicTrace,
    NeuromodulatorConfig,
    NeuromodulatorGate,
    NeuromodulatorSignal,
    SleepConfig,
    SleepConsolidator,
    SleepReport,
    SomaticAnchor,
    SomaticConfig,
    SomaticVitals,
    TimescaleConfig,
    TimescalePartition,
)

__all__ = [
    "AttentionalBottleneck",
    "BottleneckConfig",
    "DEFAULT_OPEN_MODEL",
    "EpisodeSpec",
    "EpisodicTrace",
    "GuardConfig",
    "HomeostaticBrain",
    "NeuromodulatorConfig",
    "NeuromodulatorGate",
    "NeuromodulatorSignal",
    "SleepConfig",
    "SleepConsolidator",
    "SleepReport",
    "SomaticAnchor",
    "SomaticConfig",
    "SomaticVitals",
    "TimescaleConfig",
    "TimescalePartition",
    "build_stress_protocol",
    "run_full_experiment",
    "run_regime",
]
