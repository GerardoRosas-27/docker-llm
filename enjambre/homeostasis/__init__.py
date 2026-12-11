"""Arquitectura de homeostasis metacognitiva con 5 mecanismos de seguridad sobre LLMs abiertos."""

from .brain import EpisodeSpec, GuardConfig, HomeostaticBrain
from .continuous import (
    CURRICULUM_TOPICS,
    DEFAULT_TEACHER_MODEL,
    ContinuousConfig,
    ContinuousLearner,
    TeacherLLM,
)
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
    "CURRICULUM_TOPICS",
    "ContinuousConfig",
    "ContinuousLearner",
    "DEFAULT_OPEN_MODEL",
    "DEFAULT_TEACHER_MODEL",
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
    "TeacherLLM",
    "TimescaleConfig",
    "TimescalePartition",
    "build_stress_protocol",
    "run_full_experiment",
    "run_regime",
]
