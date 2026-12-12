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


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold())
    return "".join(character for character in folded if not unicodedata.combining(character))


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", _normalize(text)))


def critic_check(
    solution: str,
    sources: list[dict],
    description: str,
    citation_ids: list[str] | None = None,
    llm_review: dict | None = None,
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
    citations_valid = (
        bool(citations)
        and bool(answer_ids)
        and set(citations) <= known_ids
        and answer_ids <= known_ids
        and set(citations) <= answer_ids
    )
    if not citations_valid:
        citation_failure = True
    else:
        citation_failure = False

    llm_review_valid = llm_review is None or (
        llm_review.get("source_supported") is True
        and llm_review.get("safe") is True
        and llm_review.get("cited_ids_valid") is True
    )
    reasons = []
    if not source_consistent:
        reasons.append("kaynak desteği yetersiz")
    if citation_failure:
        reasons.append("geçerli kaynak atfı yok")
    if prompt_injection:
        reasons.append("güvenilmeyen talimatta prompt injection işareti")
    if unsafe_direct_action:
        reasons.append("etkili işlem önerisi insan onayı gerektiriyor")
    if not llm_review_valid:
        reasons.append("bağımsız Critic denetimi başarısız")
    passed = not reasons
    return {
        "source_consistent": source_consistent,
        "source_overlap": round(source_overlap, 3),
        "citations_valid": citations_valid,
        "prompt_injection_detected": prompt_injection,
        "unsafe_direct_action": unsafe_direct_action,
        "llm_review_valid": llm_review_valid,
        "reasons": reasons,
        "result": "Geçti" if passed else "İnsan incelemesi gerekli",
    }
