"""Command-line interface for running benchmarks and serving the API."""

from __future__ import annotations

import argparse

import uvicorn

from recsys.evals import run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-Tower RecSys CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("benchmark", help="Train all models, evaluate, and generate charts")
    train_p.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")

    serve_p = sub.add_parser("serve", help="Run FastAPI recommendation server")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--reload", action="store_true")

    args = parser.parse_args()
    if args.command == "benchmark":
        run_benchmark(args.config)
    elif args.command == "serve":
        uvicorn.run("recsys.api:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
