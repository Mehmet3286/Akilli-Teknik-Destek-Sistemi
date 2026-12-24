import argparse
import json

from app.evaluation import (
    DATA_DIR,
    SAMPLE_SIZE,
    TURKISH_BENCHMARK_PATH,
    run_llm_benchmark,
)
from app.llm import OllamaClient


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Yerel Ollama modeliyle ortak test kümelerini karşılaştır."
    )
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dataset",
        choices=("multilingual", "turkish", "both"),
        default="both",
    )
    args = parser.parse_args()
    max_samples = 657 if args.dataset == "multilingual" else 102
    if not SAMPLE_SIZE <= args.sample_size <= max_samples:
        parser.error(
            f"--dataset {args.dataset} için --sample-size "
            f"{SAMPLE_SIZE} ile {max_samples} arasında olmalıdır."
        )
    datasets = (
        ("multilingual", "turkish")
        if args.dataset == "both"
        else (args.dataset,)
    )
    for dataset in datasets:
        save_path = (
            DATA_DIR / "evaluation_results.json"
            if dataset == "multilingual"
            else TURKISH_BENCHMARK_PATH
        )
        result = run_llm_benchmark(
            OllamaClient(),
            sample_limit=args.sample_size,
            seed=args.seed,
            save_path=save_path,
            dataset=dataset,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
