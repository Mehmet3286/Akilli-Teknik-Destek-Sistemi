import argparse
import json

from app.evaluation import run_llm_benchmark
from app.llm import OllamaClient


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Yerel Ollama modeliyle ortak test kümesi karşılaştırması."
    )
    parser.add_argument("--sample-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_llm_benchmark(
        OllamaClient(), sample_limit=args.sample_size, seed=args.seed
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
