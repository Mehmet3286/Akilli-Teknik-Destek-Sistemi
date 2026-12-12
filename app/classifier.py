import csv
import inspect
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


DATASET_CATEGORY_MAP = {
    "Active Directory": "Erisim",
    "Fileservice": "Erisim",
    "EOL": "Donanim",
    "Computer-Services": "Donanim",
    "O365": "Yazilim",
    "Software": "Yazilim",
    "Support general": "Diger",
}

TRAINING_TEXTS = [
    "bilgisayar acilmiyor ekran kapali sarj yok bilgisayar yanmiyor",
    "masaustu bilgisayar coktu ram donanim diski",
    "monitor sinyal almiyor ekran siyah",
    "internet baglantisi yok wifi kopuyor vpn calismiyor",
    "network kablosu hatali ip adresi alinamiyor",
    "yazici cikti vermiyor kagit sikisti toner bitti",
    "yazici cevrimdisi ve kuyruk donuyor",
    "sifrem kilitlendi hesaba giris yapamiyorum parola",
    "hesap kilidini acin yetki tanimlayin",
    "excel dosyasini acamiyorum uygulama hata veriyor",
    "kurumsal yazilimda hata kodu ve crash",
    "genel destek talebi icin yardim ve bilgi gerekiyor",
]
TRAINING_LABELS = [
    "Donanim", "Donanim", "Donanim",
    "Ag", "Ag",
    "Yazdirma", "Yazdirma",
    "Erisim", "Erisim",
    "Yazilim", "Yazilim", "Diger",
]
TURKISH_KEYWORDS = {
    "Donanim": ("bilgisayar", "masaustu", "ekran", "sarj", "donanim"),
    "Ag": ("bağlantı", "baglanti", "ağ", "ag ", "kopuyor", "kablolu", "kablosuz"),
    "Yazdirma": ("yazici", "yazıcı", "kagit", "kağıt", "kuyruk", "çıktı", "cikti"),
    "Erisim": ("sifre", "şifre", "parola", "kilit", "yetki", "hesap", "giris", "erişim", "erisim"),
    "Yazilim": ("uygulama", "yazılım", "yazilim", "hata", "açılmıyor", "acilmiyor"),
}
KEYWORDS = {
    "Donanim": (
        "bilgisayar", "masaustu", "monitor", "ekran", "sarj", "disk",
        "donanim", "computer", "hardware", "laptop", "desktop", "eol",
    ),
    "Ag": (
        "internet", "wifi", "ağ", "ag ", "vpn", "network", "ip", "router",
    ),
    "Yazdirma": (
        "yazici", "yazıcı", "printer", "printing", "print", "toner", "kagit", "kağıt",
    ),
    "Erisim": (
        "sifre", "şifre", "parola", "kilit", "yetki", "hesap", "giris",
        "access", "password", "permission", "active directory", "fileservice",
        "file share", "account",
    ),
    "Yazilim": (
        "uygulama", "yazılım", "yazilim", "program", "hata", "excel", "crash",
        "software", "o365", "office", "outlook", "microsoft",
    ),
    "Diger": ("support general", "general support"),
}
TEAMS = {
    "Donanim": "Donanim Destek Ekibi",
    "Ag": "Ag ve Altyapi Ekibi",
    "Yazdirma": "Cihaz ve Yazici Destegi",
    "Erisim": "Kimlik ve Yetkilendirme Ekibi",
    "Yazilim": "Kurumsal Yazilim Ekibi",
    "Diger": "Genel Destek Ekibi",
}


def map_dataset_category(category: str) -> str:
    try:
        return DATASET_CATEGORY_MAP[category]
    except KeyError as exc:
        raise ValueError(f"Desteklenmeyen Zenodo kategorisi: {category}") from exc


def load_zenodo_examples(split: str) -> list[tuple[str, str, str]]:
    if split not in {"train", "test"}:
        raise ValueError("split yalnızca 'train' veya 'test' olabilir")

    data_dir = Path(__file__).resolve().parent.parent / "data"
    text_path = data_dir / f"X_{split}.csv"
    label_path = data_dir / f"y_{split}.csv"
    with text_path.open(encoding="utf-8-sig", newline="") as stream:
        text_rows = {row["id"]: row["text"] for row in csv.DictReader(stream)}
    with label_path.open(encoding="utf-8-sig", newline="") as stream:
        label_rows = {row["id"]: row["category_truth"] for row in csv.DictReader(stream)}

    if text_rows.keys() != label_rows.keys():
        raise ValueError(f"{split} metinleri ile etiketleri eşleşmiyor")

    return [
        (ticket_id, text, map_dataset_category(label_rows[ticket_id]))
        for ticket_id, text in text_rows.items()
        if text.strip()
    ]


def load_zenodo_split(split: str) -> list[tuple[str, str]]:
    return [
        (text, category)
        for _, text, category in load_zenodo_examples(split)
    ]


@dataclass
class ClassificationResult:
    category: str
    priority: str
    team: str
    confidence: float


class TicketClassifier:
    def __init__(self) -> None:
        self.training_rows = list(zip(TRAINING_TEXTS, TRAINING_LABELS))
        self.training_rows.extend(load_zenodo_split("train"))
        texts, labels = zip(*self.training_rows)
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=2,
            max_features=150_000,
            sublinear_tf=True,
        )
        training_matrix = self.vectorizer.fit_transform(texts)
        regularization = (
            {"alpha": 0.2}
            if "alpha" in inspect.signature(LogisticRegression).parameters
            else {"C": 5.0}
        )
        self.model = LogisticRegression(
            **regularization,
            class_weight="balanced",
            max_iter=500,
            random_state=42,
        )
        self.model.fit(training_matrix, labels)

    @staticmethod
    def _priority(impact: str, urgency: str) -> str:
        matrix = {
            ("Yuksek", "Yuksek"): "Kritik",
            ("Yuksek", "Orta"): "Yuksek",
            ("Yuksek", "Dusuk"): "Orta",
            ("Orta", "Yuksek"): "Yuksek",
            ("Orta", "Orta"): "Orta",
            ("Orta", "Dusuk"): "Dusuk",
            ("Dusuk", "Yuksek"): "Orta",
            ("Dusuk", "Orta"): "Dusuk",
            ("Dusuk", "Dusuk"): "Dusuk",
        }
        return matrix.get((impact, urgency), "Orta")

    def _result(
        self, category: str, impact: str, urgency: str, confidence: float
    ) -> ClassificationResult:
        return ClassificationResult(
            category,
            self._priority(impact, urgency),
            TEAMS[category],
            round(min(0.95, max(0.20, confidence)), 3),
        )

    @staticmethod
    def _keyword_scores(text: str) -> dict[str, int]:
        normalized = text.lower()
        return {
            category: sum(normalized.count(word) for word in words)
            for category, words in KEYWORDS.items()
        }

    def predict_keywords(self, text: str, impact: str, urgency: str) -> ClassificationResult:
        scores = self._keyword_scores(text)
        category = max(scores, key=lambda label: (scores[label], label))
        confidence = 0.20 if scores[category] == 0 else 0.55 + 0.08 * scores[category]
        if scores[category] == 0:
            category = "Diger"
        return self._result(category, impact, urgency, confidence)

    def rank_tfidf(self, text: str) -> list[tuple[str, float]]:
        probabilities = self.model.predict_proba(self.vectorizer.transform([text]))[0]
        return sorted(
            zip(self.model.classes_, probabilities.tolist()),
            key=lambda item: (-item[1], item[0]),
        )

    def predict_tfidf(self, text: str, impact: str, urgency: str) -> ClassificationResult:
        ranked = self.rank_tfidf(text)
        category, confidence = ranked[0]
        return self._result(category, impact, urgency, confidence)

    def predict(self, text: str, impact: str, urgency: str) -> ClassificationResult:
        model_result = self.predict_tfidf(text, impact, urgency)
        normalized = text.lower()
        local_scores = {
            category: sum(normalized.count(word) for word in words)
            for category, words in TURKISH_KEYWORDS.items()
        }
        keyword_category = max(local_scores, key=lambda label: (local_scores[label], label))
        if local_scores[keyword_category] > 0:
            confidence = max(
                model_result.confidence,
                0.55 + 0.08 * local_scores[keyword_category],
            )
            return self._result(keyword_category, impact, urgency, confidence)
        return model_result
