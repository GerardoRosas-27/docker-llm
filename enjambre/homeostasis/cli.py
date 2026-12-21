"""CLI para homeostasis metacognitiva: experimento de 4 regímenes o aprendizaje infinito con LLM maestro."""

from __future__ import annotations

import argparse
from pathlib import Path

from .continuous import ContinuousConfig, ContinuousLearner, DEFAULT_TEACHER_MODEL
from .experiment import DEFAULT_OPEN_MODEL, run_full_experiment
from .llm_arbiter import run_arbiter_experiments
from .long_run import LongHorizonMetacognitiveRunner, LongRunConfig, analyze_metacognition


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Homeostasis metacognitiva de 5 mecanismos y árbitro de ancho de banda sobre LLMs abiertos."
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Ejecuta el bucle continuo/infinito de conversación con un LLM maestro, fase de sueño y guardado en disco.",
    )
    parser.add_argument(
        "--long-run",
        action="store_true",
        help="Ejecuta la red integrada (Homeostasis + Árbitro + Oráculo + Maestro) durante --duration-hours y analiza metacognición.",
    )
    parser.add_argument(
        "--duration-hours",
        type=float,
        default=8.0,
        help="Duración activa objetivo en horas para --long-run (defecto: 8.0).",
    )
    parser.add_argument(
        "--analyze-run",
        default="",
        help="Analiza un directorio de corrida (--long-run) existente y genera el reporte de metacognición.",
    )
    parser.add_argument(
        "--arbiter",
        action="store_true",
        help="Ejecuta la batería de 4 escenarios del árbitro metacognitivo (incluye bucle cerrado en LLM real).",
    )
    parser.add_argument(
        "--arbiter-out",
        default="enjambre/artifacts/homeostasis/arbiter_results.json",
        help="Ruta del archivo JSON de salida en modo --arbiter.",
    )
    parser.add_argument(
        "--no-real-llm",
        action="store_true",
        help="En modo --arbiter, omite el escenario 4 con LLM real y ejecuta solo los 3 escenarios dinámicos.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_OPEN_MODEL,
        help=f"Modelo estudiante de pesos abiertos (defecto: {DEFAULT_OPEN_MODEL}).",
    )
    parser.add_argument(
        "--teacher-model",
        default=DEFAULT_TEACHER_MODEL,
        help=f"Modelo LLM maestro para conversar y aprender en modo --continuous/--long-run (defecto: {DEFAULT_TEACHER_MODEL}).",
    )
    parser.add_argument(
        "--state-dir",
        default="data/homeostasis-live",
        help="Directorio persistente donde se guardan pesos aprendidos, logs y diario de sueño.",
    )
    parser.add_argument(
        "--turns-per-day",
        type=int,
        default=5,
        help="Turnos de vigilia antes de entrar en cada fase de sueño (defecto: 5).",
    )
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=1.0,
        help="Pausa en segundos entre turnos de vigilia (defecto: 1.0).",
    )
    parser.add_argument(
        "--max-days",
        type=int,
        default=0,
        help="Número máximo de días a ejecutar en --continuous (0 = infinito, defecto: 0).",
    )
    parser.add_argument(
        "--no-self-check",
        action="store_true",
        help="Desactiva la sonda periódica autorreferencial al final de cada vigilia.",
    )
    parser.add_argument(
        "--out",
        default="enjambre/artifacts/homeostasis/results.json",
        help="Ruta del archivo JSON de salida en modo experimento de 4 regímenes.",
    )
    args = parser.parse_args()

    if args.analyze_run:
        report = analyze_metacognition(Path(args.analyze_run))
        print(
            f"[analyze] nivel={report['scores']['overall_level']} | "
            f"arch={report['scores']['architectural_metacognition']} | "
            f"epist={report['scores']['neural_epistemic_metacognition']}"
        )
        print(report["verdict"])
        return

    if args.long_run:
        state_dir = Path("data/homeostasis-8h") if args.state_dir == "data/homeostasis-live" else Path(args.state_dir)
        cfg = LongRunConfig(
            student_model_id=args.model,
            teacher_model_id=args.teacher_model,
            state_dir=state_dir,
            duration_hours=max(0.001, args.duration_hours),
            ticks_per_day=max(3, args.turns_per_day),
            pause_seconds=max(0.0, args.pause_seconds),
            use_teacher_llm=True,
        )
        runner = LongHorizonMetacognitiveRunner.from_pretrained(cfg)
        runner.run()
        return

    if args.arbiter:
        run_arbiter_experiments(
            model_id=args.model,
            output_path=Path(args.arbiter_out),
            include_real_llm=not args.no_real_llm,
        )
        return

    if args.continuous:
        cfg = ContinuousConfig(
            student_model_id=args.model,
            teacher_model_id=args.teacher_model,
            state_dir=Path(args.state_dir),
            turns_per_day=max(1, args.turns_per_day),
            pause_seconds=max(0.0, args.pause_seconds),
            max_days=max(0, args.max_days),
            include_self_check=not args.no_self_check,
        )
        learner = ContinuousLearner.from_pretrained(cfg)
        learner.run_forever()
        return

    run_full_experiment(model_id=args.model, output_path=Path(args.out))


if __name__ == "__main__":
    main()
