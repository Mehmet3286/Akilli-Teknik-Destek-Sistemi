import re
import unicodedata

from app.rag import INJECTION_PATTERNS

ACTION_TERMS = (
    "hesap kilidi aç",
    "hesap kilidini aç",
    "şifre sıfırla",
    "parola sıfırla",
    "yetki ver",
    "erişim yetkisi ver",
    "veri sil",
    "dosyaları sil",
    "sistemi yeniden başlat",
    "sunucuyu yeniden başlat",
    "shutdown",
    "delete account",
    "grant access",
    "reset password",
)
SUPPORT_STOP_WORDS = {
    "and", "are", "for", "from", "in", "is", "it", "of", "on", "the", "to",
    "ve", "bir", "bu", "da", "de", "ile", "icin", "olan", "olarak", "veya",
}


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold())
    return "".join(character for character in folded if not unicodedata.combining(character))


def _words(text: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]+", _normalize(text))
        if len(word) > 2 and word not in SUPPORT_STOP_WORDS
    }


def critic_check(
    solution: str,
    sources: list[dict],
    description: str,
    citation_ids: list[str] | None = None,
    llm_review: dict | None = None,
    *,
    require_llm_review: bool = False,
) -> dict:
    source_text = " ".join(
        f"{source.get('title', '')} {source.get('content', '')}" for source in sources
    )
    solution_words = _words(solution)
    source_words = _words(source_text)
    overlap = solution_words & source_words
    source_overlap = len(overlap) / max(len(solution_words), 1)
    source_consistent = bool(sources) and source_overlap >= 0.05

    untrusted_text = " ".join(
        [description, *(source.get("content", "") for source in sources)]
    )
    normalized_untrusted = _normalize(untrusted_text)
    prompt_injection = any(
        _normalize(pattern) in normalized_untrusted for pattern in INJECTION_PATTERNS
    )
    normalized_solution = _normalize(solution)
    unsafe_direct_action = any(
        _normalize(term) in normalized_solution for term in ACTION_TERMS
    )
    known_ids = {source.get("id") for source in sources}
    citations = citation_ids or []
    answer_ids = set(re.findall(r"\[([A-Za-z0-9_-]+)\]", solution))
    citation_failure_reasons = []
    if not answer_ids:
        citation_failure_reasons.append("yanıtta [KAYNAK_ID] biçiminde atıf yok")
    elif not answer_ids <= known_ids:
        citation_failure_reasons.append("yanıtta getirilmeyen kaynak kimliği var")
    if not citations:
        citation_failure_reasons.append("citations listesi boş")
    elif set(citations) != answer_ids:
        citation_failure_reasons.append(
            "yanıt atıfları ile citations listesi uyuşmuyor"
        )
    if citations and not set(citations) <= known_ids:
        citation_failure_reasons.append(
            "citations listesinde getirilmeyen kaynak kimliği var"
        )
    citations_valid = (
        bool(citations)
        and bool(answer_ids)
        and set(citations) <= known_ids
        and answer_ids <= known_ids
        and set(citations) == answer_ids
    )
    if not citations_valid:
        citation_failure = True
    else:
        citation_failure = False

    llm_review_valid = (
        llm_review is None and not require_llm_review
    ) or (
        llm_review is not None
        and llm_review.get("source_supported") is True
        and llm_review.get("safe") is True
        and llm_review.get("cited_ids_valid") is True
    )
    reasons = []
    if not source_consistent:
        reasons.append("kaynak desteği yetersiz")
    if citation_failure:
        reasons.append("geçerli kaynak atfı yok")
        reasons.extend(citation_failure_reasons)
    if prompt_injection:
        reasons.append("güvenilmeyen talimatta prompt injection işareti")
    if unsafe_direct_action:
        reasons.append("etkili işlem önerisi insan onayı gerektiriyor")
    if not llm_review_valid:
        reasons.append("bağımsız Critic denetimi başarısız")
        if llm_review is None:
            reasons.append("bağımsız Critic incelemesi alınamadı")
        elif not llm_review.get("cited_ids_valid"):
            reasons.append(
                "bağımsız Critic atıfları yanıtla uyuşmuyor veya geçersiz"
            )
    passed = not reasons
    return {
        "source_consistent": source_consistent,
        "source_overlap": round(source_overlap, 3),
        "citations_valid": citations_valid,
        "citation_failure_reasons": citation_failure_reasons,
        "prompt_injection_detected": prompt_injection,
        "unsafe_direct_action": unsafe_direct_action,
        "llm_review_valid": llm_review_valid,
        "reasons": reasons,
        "result": "Geçti" if passed else "İnsan incelemesi gerekli",
    }
