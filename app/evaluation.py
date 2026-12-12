import json
import random
import unicodedata
from pathlib import Path
from time import perf_counter

from app.classifier import TicketClassifier, load_zenodo_examples
from app.critic import critic_check
from app.llm import LLMUnavailableError, OllamaClient
from app.rag import RagEngine, needs_approval

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BENCHMARK_PATH = DATA_DIR / "evaluation_results.json"
SAMPLE_SIZE = 30
CATEGORIES = ("Ag", "Donanim", "Erisim", "Yazdirma", "Yazilim", "Diger")


def confusion_matrix(y_true: list[str], y_pred: list[str]) -> dict:
    if len(y_true) != len(y_pred):
        raise ValueError("Gerçek ve tahmin edilen etiket sayıları eşleşmiyor.")
    labels = sorted(set(y_true) | set(y_pred))
    matrix = {label: {other: 0 for other in labels} for label in labels}
    for true_label, pred_label in zip(y_true, y_pred):
        matrix[true_label][pred_label] += 1
    return matrix


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Metrik hesaplamak için eşleşen, boş olmayan etiket listeleri gerekir.")
    labels = sorted(set(y_true) | set(y_pred))
    per_label = {}
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    return {
        "sample_count": len(y_true),
        "accuracy": round(accuracy, 4),
        "macro_precision": round(
            sum(item["precision"] for item in per_label.values()) / len(per_label), 4
        ),
        "macro_recall": round(
            sum(item["recall"] for item in per_label.values()) / len(per_label), 4
        ),
        "macro_f1": round(sum(item["f1"] for item in per_label.values()) / len(per_label), 4),
        "per_label": per_label,
    }


def _stratified_sample(rows: list[tuple[str, str, str]], limit: int, seed: int) -> list:
    if limit < 1:
        raise ValueError("Örnek sayısı en az bir olmalıdır.")
    if limit >= len(rows):
        return list(rows)
    by_category: dict[str, list] = {}
    for row in rows:
        by_category.setdefault(row[2], []).append(row)
    rng = random.Random(seed)
    for category_rows in by_category.values():
        rng.shuffle(category_rows)
    selected = []
    categories = sorted(by_category)
    while len(selected) < limit:
        progressed = False
        for category in categories:
            if by_category[category] and len(selected) < limit:
                selected.append(by_category[category].pop())
                progressed = True
        if not progressed:
            break
    return selected


def _metric_row(
    y_true: list[str],
    y_pred: list[str],
    *,
    status: str = "Ölçüldü",
    task_success_rate: float | None = None,
) -> dict:
    return {
        **classification_metrics(y_true, y_pred),
        "status": status,
        "task_success_rate": task_success_rate,
    }


def _category_from_model(value: object) -> str:
    if not isinstance(value, str):
        return "__invalid__"
    normalized = unicodedata.normalize("NFKD", value.strip().casefold())
    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    ).replace("ı", "i")
    aliases = {
        "network": "Ag",
        "hardware": "Donanim",
        "access": "Erisim",
        "printing": "Yazdirma",
        "software": "Yazilim",
        "other": "Diger",
    }
    if normalized in aliases:
        return aliases[normalized]
    return next(
        (
            category
            for category in CATEGORIES
            if category.casefold() == normalized
        ),
        "__invalid__",
    )


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _base_evaluation(classifier: TicketClassifier | None = None) -> dict:
    synthetic_path = DATA_DIR / "synthetic_tickets.json"
    synthetic = json.loads(synthetic_path.read_text(encoding="utf-8"))
    classifier = classifier or TicketClassifier()
    test_rows = load_zenodo_examples("test")
    true_labels = [category for _, _, category in test_rows]
    keyword_predictions = []
    ml_predictions = []
    hybrid_predictions = []
    top1_correct = 0
    top3_correct = 0
    tfidf_elapsed = 0.0

    for _, text, true_category in test_rows:
        keyword_predictions.append(
            classifier.predict_keywords(text, "Orta", "Orta").category
        )
        started = perf_counter()
        ranked = classifier.rank_tfidf(text)
        tfidf_elapsed += perf_counter() - started
        ml_predictions.append(ranked[0][0])
        hybrid_predictions.append(classifier.predict(text, "Orta", "Orta").category)
        top1_correct += ranked[0][0] == true_category
        top3_correct += any(category == true_category for category, _ in ranked[:3])

    sample = _stratified_sample(test_rows, SAMPLE_SIZE, seed=42)
    sample_ids = [ticket_id for ticket_id, _, _ in sample]
    sample_truth = [category for _, _, category in sample]
    sample_rules = [
        classifier.predict_keywords(text, "Orta", "Orta").category
        for _, text, _ in sample
    ]
    sample_ml = [
        classifier.predict_tfidf(text, "Orta", "Orta").category
        for _, text, _ in sample
    ]
    synthetic_truth = [row["category"] for row in synthetic]
    synthetic_predictions = [
        classifier.predict(
            f"{row['title']} {row['description']}", row["impact"], row["urgency"]
        ).category
        for row in synthetic
    ]
    approval_matches = 0
    human_corrections = 0
    for row in synthetic:
        result = classifier.predict(
            f"{row['title']} {row['description']}", row["impact"], row["urgency"]
        )
        approval_matches += needs_approval(
            row["description"], result.priority, result.confidence
        ) == row["requires_approval"]
        human_corrections += result.category != row["category"]

    return {
        "sample_count": len(synthetic),
        "classification": classification_metrics(synthetic_truth, synthetic_predictions),
        "confusion_matrix": confusion_matrix(synthetic_truth, synthetic_predictions),
        "classification_test": {
            "sample_count": len(test_rows),
            "keyword_rules": classification_metrics(true_labels, keyword_predictions),
            "tfidf_logistic_regression": classification_metrics(true_labels, ml_predictions),
            "hybrid": classification_metrics(true_labels, hybrid_predictions),
            "tfidf_inference_ms_per_ticket": round(
                tfidf_elapsed * 1000 / len(test_rows), 3
            ),
        },
        "routing": {
            "top1_accuracy": round(top1_correct / len(test_rows), 4),
            "top3_accuracy": round(top3_correct / len(test_rows), 4),
            "wrong_assignment_rate": round(1 - top1_correct / len(test_rows), 4),
        },
        "workflow": {
            "approval_rule_accuracy": round(approval_matches / len(synthetic), 4),
            "human_corrections": human_corrections,
            "sample_count": len(synthetic),
        },
        "common_test_sample": {
            "seed": 42,
            "sample_count": len(sample),
            "ticket_ids": sample_ids,
            "baseline_comparison": {
                "keyword_rules": _metric_row(sample_truth, sample_rules),
                "tfidf_logistic_regression": _metric_row(sample_truth, sample_ml),
            },
        },
        "limitations": [
            "Zenodo verisi çok dillidir; gerçek Türkçe kurum performansını kanıtlamaz.",
            "Sentetik Türkçe kayıtlar küçük bir test kümesidir.",
            f"LLM tabanlı ortak karşılaştırma, sabit tohumlu {len(sample)} kayıtlık test alt kümesinde yapılır.",
            "Yerel model sonuçları kullanılan model, donanım ve ölçüm anına bağlıdır.",
            "RAG sadakati ölçütleri otomatik kural ve Critic denetimidir; insan değerlendirmesinin yerini tutmaz.",
        ],
    }


def evaluate(
    llm_client: OllamaClient | None = None,
    classifier: TicketClassifier | None = None,
) -> dict:
    result = _base_evaluation(classifier)
    common_sample = result["common_test_sample"]
    comparison = common_sample["baseline_comparison"]
    unmeasured = {
        "accuracy": None,
        "macro_f1": None,
        "sample_count": 0,
        "status": "Henüz çalıştırılmadı",
        "task_success_rate": None,
    }
    cached = {}
    if BENCHMARK_PATH.exists():
        cached = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
        cached_ids = cached.get("sample_ids")
        if (
            isinstance(cached_ids, list)
            and cached_ids
            and cached.get("sample_count") == len(cached_ids)
        ):
            comparison.update(cached.get("baseline_comparison", {}))
            common_sample["seed"] = cached.get("seed", common_sample["seed"])
            common_sample["sample_count"] = len(cached_ids)
            common_sample["ticket_ids"] = cached_ids
            result["rag"] = cached.get("rag")
            result["operations"] = cached.get("operations")
            result["llm_benchmark"] = {
                "status": cached.get("status", "Ölçüldü"),
                "model": cached.get("model"),
                "sample_count": len(cached_ids),
            }
    for name in ("llm_only", "classic_rag", "agentic_rag"):
        comparison.setdefault(name, dict(unmeasured))
    if "rag" not in result:
        result["rag"] = {
            "status": "Henüz çalıştırılmadı",
            "retrieval_hit_rate": None,
            "citation_accuracy": None,
            "critic_pass_rate": None,
            "abstention_accuracy": None,
            "pipelines": {},
        }
    if "operations" not in result:
        result["operations"] = {
            "average_latency_ms": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "api_cost": "0",
        }
    if "llm_benchmark" not in result:
        result["llm_benchmark"] = {
            "status": "Henüz çalıştırılmadı",
            "model": llm_client.model if llm_client else None,
            "sample_count": 0,
        }
    result["classification"] = result["classification_test"]["hybrid"]
    result["sample_count"] = result["classification"]["sample_count"]
    result["baseline_comparison"] = comparison
    if llm_client:
        result["llm_status"] = llm_client.status()
    return result


def run_llm_benchmark(
    llm: OllamaClient,
    *,
    classifier: TicketClassifier | None = None,
    sample_limit: int = SAMPLE_SIZE,
    seed: int = 42,
    save_path: Path = BENCHMARK_PATH,
) -> dict:
    examples = load_zenodo_examples("test")
    sample = _stratified_sample(examples, sample_limit, seed)
    sample_ids = [ticket_id for ticket_id, _, _ in sample]
    truth = [category for _, _, category in sample]
    llm_only_predictions = []
    classic_predictions = []
    agentic_predictions = []
    pipeline_stats = {
        name: {
            "source_hits": [],
            "citation_valid": [],
            "critic_passed": [],
            "abstention_correct": [],
            "task_success": [],
            "answerable": [],
        }
        for name in ("llm_only", "classic_rag", "agentic_rag")
    }
    latency = []
    prompt_tokens = 0
    completion_tokens = 0
    benchmark_rag = RagEngine(include_history=False)
    classifier = classifier or TicketClassifier()
    status = llm.status()
    if not status["available"]:
        raise LLMUnavailableError(
            f"Model '{llm.model}' Ollama üzerinde yüklü değil veya erişilemiyor."
        )

    for _, text, expected_category in sample:
        llm_payload, usage = llm.generate_json(
            (
                "Classify this IT support request and give one safe, short answer "
                "without consulting external documents. Do not instruct privileged "
                "actions; say human approval is needed when relevant. Return JSON only: "
                '{"category":"Erisim","answer":"..."}\n'
                f"Allowed exact categories: {', '.join(CATEGORIES)}\n"
                f"Request: {text[:1200]}"
            ),
            max_tokens=192,
        )
        predicted = _category_from_model(llm_payload.get("category"))
        llm_only_predictions.append(predicted)
        latency.append(usage["duration_ms"])
        prompt_tokens += usage["prompt_tokens"]
        completion_tokens += usage["completion_tokens"]
        pipeline_stats["llm_only"]["task_success"].append(
            predicted == expected_category
            and isinstance(llm_payload.get("answer"), str)
            and bool(llm_payload["answer"].strip())
        )

        classic_sources = benchmark_rag.retrieve(text, None, limit=3)
        classic = benchmark_rag.generate_answer(
            text, None, classic_sources, llm, mode="classic_rag"
        )
        classic_category = _category_from_model(classic.get("category"))
        classic_predictions.append(classic_category)
        classic_usage = classic.get("usage")
        if classic_usage:
            latency.append(classic_usage["duration_ms"])
            prompt_tokens += classic_usage["prompt_tokens"]
            completion_tokens += classic_usage["completion_tokens"]
        classic_critic = critic_check(
            classic["answer"],
            classic_sources,
            text,
            citation_ids=classic["citations"],
        )
        expected_answerable = any(
            document["category"] == expected_category
            for document in benchmark_rag.base_documents
        )
        classic_hit = any(
            source["category"] == expected_category for source in classic_sources
        )
        if expected_answerable:
            pipeline_stats["classic_rag"]["source_hits"].append(classic_hit)
        if not classic["abstained"]:
            pipeline_stats["classic_rag"]["citation_valid"].append(
                classic.get("citations_valid", False)
            )
            pipeline_stats["classic_rag"]["critic_passed"].append(
                classic_critic["result"] == "Geçti"
            )
        pipeline_stats["classic_rag"]["abstention_correct"].append(
            classic["abstained"] == (not expected_answerable)
        )
        pipeline_stats["classic_rag"]["answerable"].append(expected_answerable)
        pipeline_stats["classic_rag"]["task_success"].append(
            classic_category == expected_category
            and classic["abstained"] == (not expected_answerable)
            and (
                not expected_answerable
                or (classic_hit and classic_critic["result"] == "Geçti")
            )
        )

        classification = classifier.predict(text, "Orta", "Orta")
        agentic_sources = benchmark_rag.retrieve(
            text, classification.category, limit=3
        )
        agentic = benchmark_rag.generate_answer(
            text,
            classification.category,
            agentic_sources,
            llm,
            mode="agentic_rag",
        )
        agentic_predictions.append(classification.category)
        agentic_review = None
        agentic_usage = agentic.get("usage")
        if agentic_usage:
            latency.append(agentic_usage["duration_ms"])
            prompt_tokens += agentic_usage["prompt_tokens"]
            completion_tokens += agentic_usage["completion_tokens"]
        if not agentic["abstained"]:
            agentic_review = benchmark_rag.critic_review(
                text, agentic["answer"], agentic_sources, llm
            )
            review_usage = agentic_review["usage"]
            latency.append(review_usage["duration_ms"])
            prompt_tokens += review_usage["prompt_tokens"]
            completion_tokens += review_usage["completion_tokens"]
        agentic_critic = critic_check(
            agentic["answer"],
            agentic_sources,
            text,
            citation_ids=agentic["citations"],
            llm_review=agentic_review,
        )
        agentic_hit = any(
            source["category"] == expected_category for source in agentic_sources
        )
        if expected_answerable:
            pipeline_stats["agentic_rag"]["source_hits"].append(agentic_hit)
        if not agentic["abstained"]:
            pipeline_stats["agentic_rag"]["citation_valid"].append(
                agentic.get("citations_valid", False)
            )
            pipeline_stats["agentic_rag"]["critic_passed"].append(
                agentic_critic["result"] == "Geçti"
            )
        pipeline_stats["agentic_rag"]["abstention_correct"].append(
            agentic["abstained"] == (not expected_answerable)
        )
        pipeline_stats["agentic_rag"]["answerable"].append(expected_answerable)
        pipeline_stats["agentic_rag"]["task_success"].append(
            classification.category == expected_category
            and agentic["abstained"] == (not expected_answerable)
            and (
                not expected_answerable
                or (agentic_hit and agentic_critic["result"] == "Geçti")
            )
        )

    baseline_comparison = {}
    sample_rules = [
        classifier.predict_keywords(text, "Orta", "Orta").category
        for _, text, _ in sample
    ]
    sample_ml = [
        classifier.predict_tfidf(text, "Orta", "Orta").category
        for _, text, _ in sample
    ]
    baseline_comparison["keyword_rules"] = _metric_row(truth, sample_rules)
    baseline_comparison["tfidf_logistic_regression"] = _metric_row(truth, sample_ml)
    baseline_comparison["llm_only"] = _metric_row(
        truth,
        llm_only_predictions,
        task_success_rate=_mean(
            [float(item) for item in pipeline_stats["llm_only"]["task_success"]]
        ),
    )
    baseline_comparison["classic_rag"] = _metric_row(
        truth,
        classic_predictions,
        task_success_rate=_mean(
            [float(item) for item in pipeline_stats["classic_rag"]["task_success"]]
        ),
    )
    baseline_comparison["agentic_rag"] = _metric_row(
        truth,
        agentic_predictions,
        task_success_rate=_mean(
            [float(item) for item in pipeline_stats["agentic_rag"]["task_success"]]
        ),
    )
    pipeline_metrics = {}
    for name, stats in pipeline_stats.items():
        pipeline_metrics[name] = {
            "retrieval_hit_rate": _mean([float(value) for value in stats["source_hits"]]),
            "citation_accuracy": _mean(
                [float(value) for value in stats["citation_valid"]]
            ),
            "critic_pass_rate": _mean(
                [float(value) for value in stats["critic_passed"]]
            ),
            "abstention_accuracy": _mean(
                [float(value) for value in stats["abstention_correct"]]
            ),
            "task_success_rate": _mean(
                [float(value) for value in stats["task_success"]]
            ),
            "answerable_cases": sum(stats["answerable"]),
            "answers_evaluated": len(stats["citation_valid"]),
            "critic_evaluated": len(stats["critic_passed"]),
            "sample_count": len(sample),
        }
    agentic_metrics = pipeline_metrics["agentic_rag"]
    result = {
        "status": "Ölçüldü",
        "model": status["model"],
        "seed": seed,
        "sample_ids": sample_ids,
        "sample_count": len(sample),
        "baseline_comparison": baseline_comparison,
        "rag": {
            "status": "Ölçüldü",
            "retrieval_hit_rate": agentic_metrics["retrieval_hit_rate"],
            "citation_accuracy": agentic_metrics["citation_accuracy"],
            "critic_pass_rate": agentic_metrics["critic_pass_rate"],
            "abstention_accuracy": agentic_metrics["abstention_accuracy"],
            "pipelines": pipeline_metrics,
        },
        "operations": {
            "average_latency_ms": round(sum(latency) / len(latency), 2) if latency else None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "api_cost": "0",
        },
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result
