"""CLI para ejecutar el experimento de homeostasis metacognitiva de 5 mecanismos."""

from __future__ import annotations

import argparse
from pathlib import Path

from .experiment import DEFAULT_OPEN_MODEL, run_full_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Homeostasis metacognitiva de 5 mecanismos sobre modelos de pesos abiertos."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_OPEN_MODEL,
        help=f"Modelo causal de pesos abiertos en Hugging Face (defecto: {DEFAULT_OPEN_MODEL}).",
    )
    parser.add_argument(
        "--out",
        default="enjambre/artifacts/homeostasis/results.json",
        help="Ruta del archivo JSON de salida con métricas y trayectorias.",
    )
    args = parser.parse_args()
    run_full_experiment(model_id=args.model, output_path=Path(args.out))


if __name__ == "__main__":
    main()
