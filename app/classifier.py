import csv
import inspect
import re
import unicodedata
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
    "DNS sunucusundan yanıt alınamıyor, kurum içi adlar çözümlenmiyor",
    "Ağ geçidi bağlantısı aralıklı kesiliyor; kablolu ve kablosuz erişim etkileniyor",
    "Ofis dışındaki cihaz şirket VPN tünelini başlatamıyor; hata numarası kaydedildi",
    "Dosya sunucusu adı çözümlenmiyor; IP adresiyle bağlantı testi başarılı",
    "Yazdırma sunucusu kuyruğuna iş gönderilemiyor; diğer uygulamalar normal çalışıyor",
    "Barkod yazıcısında etiketler boş çıkıyor; sarf ve bağlantı durumu incelenmeli",
    "Tarayıcı çok sayfalı belgeyi eksik iletiyor; cihaz hata kodu kaydedildi",
    "Yazıcı sürücü seçeneği kayboldu; yönetilen ayarların kontrol edilmesi gerekiyor",
]
TRAINING_LABELS = [
    "Donanim", "Donanim", "Donanim",
    "Ag", "Ag",
    "Yazdirma", "Yazdirma",
    "Erisim", "Erisim",
    "Yazilim", "Yazilim", "Diger",
    "Ag", "Ag", "Ag", "Ag",
    "Yazdirma", "Yazdirma", "Yazdirma", "Yazdirma",
]
TURKISH_KEYWORDS = {
    "Donanim": ("bilgisayar", "masaustu", "ekran", "sarj", "donanim", "laptop", "klavye", "mouse"),
    "Ag": ("internet", "wifi", "ag", "vpn", "ip adresi", "router", "kablosuz", "ethernet"),
    "Yazdirma": ("yazici", "printer", "kagit", "kuyruk", "cikti", "toner", "tarayici"),
    "Erisim": ("sifre", "parola", "kilit", "yetki", "hesap", "giris", "erisim", "oturum"),
    "Yazilim": ("uygulama", "yazilim", "program", "hata kodu", "excel", "outlook", "tarayici"),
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
    KEYWORD_WEIGHT = 0.035
    MAX_KEYWORD_BONUS = 0.12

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
        normalized = TicketClassifier._normalize_text(text)
        tokens = set(re.findall(r"[a-z0-9]+", normalized))
        return {
            category: sum(
                1
                for word in words
                if (
                    len(word_tokens := word.split()) > 1
                    and " ".join(word_tokens) in normalized
                )
                or (
                    len(word_tokens) == 1
                    and any(
                        token == word_tokens[0]
                        or (
                            len(word_tokens[0]) >= 5
                            and token.startswith(word_tokens[0])
                        )
                        for token in tokens
                    )
                )
            )
            for category, words in KEYWORDS.items()
        }

    @staticmethod
    def _normalize_text(text: str) -> str:
        normalized = unicodedata.normalize("NFKD", text.casefold())
        normalized = "".join(
            character
            for character in normalized
            if not unicodedata.combining(character)
        )
        return normalized.replace("ı", "i")

    @staticmethod
    def _turkish_keyword_scores(text: str) -> dict[str, int]:
        normalized = TicketClassifier._normalize_text(text)
        tokens = set(re.findall(r"[a-z0-9]+", normalized))
        scores = {}
        for category, words in TURKISH_KEYWORDS.items():
            score = 0
            for word in words:
                word_tokens = TicketClassifier._normalize_text(word).split()
                if len(word_tokens) > 1:
                    score += " ".join(word_tokens) in normalized
                else:
                    score += any(
                        token == word_tokens[0]
                        or (
                            len(word_tokens[0]) >= 5
                            and token.startswith(word_tokens[0])
                        )
                        for token in tokens
                    )
            scores[category] = score
        return scores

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

    def predict_hybrid(
        self, text: str, impact: str, urgency: str
    ) -> ClassificationResult:
        probabilities = dict(self.rank_tfidf(text))
        for category, matches in self._turkish_keyword_scores(text).items():
            probabilities[category] += min(
                self.MAX_KEYWORD_BONUS, matches * self.KEYWORD_WEIGHT
            )
        category, confidence = max(
            probabilities.items(), key=lambda item: (item[1], item[0])
        )
        return self._result(category, impact, urgency, confidence)

    def predict(self, text: str, impact: str, urgency: str) -> ClassificationResult:
        return self.predict_tfidf(text, impact, urgency)
