import json
import re
import sqlite3
from typing import Any

from app.critic import critic_check
from app.database import connect
from app.llm import LLMResponseError, LLMUnavailableError, OllamaClient
from app.rag import (
    RagEngine,
    _normalize_for_match,
    needs_approval,
    redact_sensitive_text,
)

SLA_HOURS = {
    "Kritik": 1,
    "Yuksek": 4,
    "Yüksek": 4,
    "Orta": 8,
    "Dusuk": 24,
    "Düşük": 24,
}


def log_action(
    ticket_id: int,
    action: str,
    details: str,
    actor: str = "sistem",
) -> None:
    safe_details = redact_sensitive_text(details)[:2000]
    with connect() as db:
        db.execute(
            "INSERT INTO audit_logs(ticket_id, action, details, actor) VALUES (?, ?, ?, ?)",
            (ticket_id, action, safe_details, actor[:100]),
        )


def queue_notification(
    ticket_id: int,
    recipient: str,
    message: str,
    user_id: int | None = None,
) -> None:
    with connect() as db:
        db.execute(
            """
            INSERT INTO notifications(ticket_id, recipient, user_id, message, channel, status)
            VALUES (?, ?, ?, ?, 'in_app', 'queued')
            """,
            (ticket_id, recipient[:120], user_id, redact_sensitive_text(message)[:1000]),
        )


def _notify_ticket_participants(ticket: sqlite3.Row, message: str) -> None:
    recipients: dict[int, str] = {}
    if ticket["requester_id"] is not None:
        recipients[ticket["requester_id"]] = "talep_sahibi"
    if ticket["assigned_to_id"] is not None:
        recipients[ticket["assigned_to_id"]] = "atanan_teknisyen"
    elif ticket["assigned_team"]:
        with connect() as db:
            rows = db.execute(
                """
                SELECT users.id FROM users
                JOIN teams ON teams.id=users.team_id
                WHERE users.active=1 AND users.role='technician'
                  AND teams.name=?
                """,
                (ticket["assigned_team"],),
            ).fetchall()
        recipients.update({row["id"]: "atanan_ekip" for row in rows})
    for user_id, recipient in recipients.items():
        queue_notification(ticket["id"], recipient, message, user_id)


def create_ticket(
    title: str,
    description: str,
    impact: str,
    urgency: str,
    requester_id: int,
) -> int:
    with connect() as db:
        cursor = db.execute(
            """
            INSERT INTO tickets(title, description, impact, urgency, status, requester_id)
            VALUES (?, ?, ?, ?, 'Yeni', ?)
            """,
            (title.strip(), description.strip(), impact, urgency, requester_id),
        )
        ticket_id = int(cursor.lastrowid)
    log_action(ticket_id, "kayit_olusturma", "Yeni destek kaydı oluşturuldu.")
    queue_notification(ticket_id, "destek_kuyrugu", f"Yeni destek kaydı #{ticket_id} oluşturuldu.")
    return ticket_id


def _follow_up_question(category: str, description: str) -> str | None:
    normalized = _normalize_for_match(description)
    vague_phrases = (
        "calismiyor",
        "olmuyor",
        "acilmiyor",
        "hata var",
        "sorun var",
        "bozuk",
        "not working",
        "does not work",
    )
    is_vague = any(
        re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", normalized)
        for phrase in vague_phrases
    )
    if len(re.findall(r"\w+", description)) > 6 and not is_vague:
        return None
    questions = {
        "Donanim": "Cihazın marka/modeli ve ekranda görünen hata ya da ışık durumu nedir?",
        "Ag": "Sorun hangi konumda ve kablolu, kablosuz veya VPN bağlantılarından hangisinde görülüyor?",
        "Yazdirma": "Yazıcının modeli, ekrandaki hata mesajı ve etkilenen bilgisayar hangisi?",
        "Erisim": "Hangi uygulama veya kaynak için erişim gerekiyor ve tam hata mesajı nedir?",
        "Yazilim": "Etkilenen uygulamanın adı/sürümü ve görünen hata kodu nedir?",
        "Diger": "Sorun hangi hizmette, ne zaman başladı ve ekranda hangi belirti görülüyor?",
    }
    return questions[category]


def _mock_read_only_diagnostic(category: str, text: str) -> dict | None:
    if category != "Ag" or not re.search(
        r"(?<!\w)(internet|wifi|wi-fi|vpn|ağ|ag|ethernet)(?!\w)",
        text.casefold(),
    ):
        return None
    return {
        "tool": "mock_network_status",
        "mode": "mock",
        "read_only": True,
        "simulated_result": "Gerçek altyapı sorgulanmadı; tanılama aracı örnek kipinde.",
    }


def analyze_ticket(
    ticket_id: int,
    classifier: Any,
    rag: RagEngine,
    llm: OllamaClient,
) -> dict:
    with connect() as db:
        ticket = db.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
        if ticket is None:
            raise KeyError("Destek kaydı bulunamadı.")
        if ticket["status"] in {"Çözüldü", "Reddedildi"}:
            raise ValueError("Çözülen veya reddedilen kayıt yeniden analiz edilemez.")

    text = f"{ticket['title']} {ticket['description']}"
    result = classifier.predict(text, ticket["impact"], ticket["urgency"])
    diagnostic_result: dict | None = None
    follow_up_question = _follow_up_question(
        result.category, ticket["description"]
    )
    if follow_up_question:
        log_action(ticket_id, "ajan_takip_sorusu", follow_up_question)
    sources = rag.retrieve(text, result.category)
    generated: dict | None = None
    llm_review: dict | None = None
    llm_error: str | None = None
    usage_rows: list[dict] = []
    if sources:
        try:
            generated = rag.generate_answer(
                text, result.category, sources, llm, mode="agentic_rag"
            )
            if generated.get("usage"):
                usage_rows.append(generated["usage"])
            if generated.get("tool_call") == "mock_network_status":
                diagnostic_result = _mock_read_only_diagnostic(
                    result.category, text
                )
                if diagnostic_result:
                    log_action(
                        ticket_id,
                        "ajan_tanilama_araci",
                        json.dumps(diagnostic_result, ensure_ascii=False),
                    )
                    generated = rag.generate_answer(
                        text,
                        result.category,
                        sources,
                        llm,
                        mode="agentic_rag",
                        tool_context=diagnostic_result,
                    )
                    if generated.get("usage"):
                        usage_rows.append(generated["usage"])
                else:
                    log_action(
                        ticket_id,
                        "ajan_tanilama_araci_reddedildi",
                        "İstenen örnek araç bu kategori veya talep için uygun değil.",
                    )
            if not generated["abstained"]:
                llm_review = rag.critic_review(
                    text, generated["answer"], sources, llm
                )
                if llm_review.get("usage"):
                    usage_rows.append(llm_review["usage"])
        except (LLMUnavailableError, LLMResponseError, ValueError) as exc:
            llm_error = str(exc)

    fallback_solution = (
        "Otomatik yanıt kaynak ve güvenlik denetimini geçemedi. Kayıt insan "
        "incelemesine yönlendirildi."
    )
    candidate_solution = (
        generated["answer"]
        if generated is not None and not generated["abstained"]
        else fallback_solution
    )
    candidate_citations = (
        generated["citations"]
        if generated is not None and not generated["abstained"]
        else []
    )
    critic = critic_check(
        candidate_solution,
        sources,
        ticket["description"],
        citation_ids=candidate_citations,
        llm_review=llm_review,
        require_llm_review=True,
    )
    if not critic["source_consistent"]:
        rewritten_query = f"teknik destek belirti güvenli kontrol adımları {text}"
        retry_sources = rag.retrieve(rewritten_query, None)
        if retry_sources:
            try:
                retry_generated = rag.generate_answer(
                    rewritten_query,
                    result.category,
                    retry_sources,
                    llm,
                    mode="agentic_rag",
                )
                if retry_generated.get("usage"):
                    usage_rows.append(retry_generated["usage"])
                retry_review = None
                if not retry_generated["abstained"]:
                    retry_review = rag.critic_review(
                        rewritten_query,
                        retry_generated["answer"],
                        retry_sources,
                        llm,
                    )
                    if retry_review.get("usage"):
                        usage_rows.append(retry_review["usage"])
                retry_critic = critic_check(
                    retry_generated["answer"],
                    retry_sources,
                    ticket["description"],
                    citation_ids=retry_generated["citations"],
                    llm_review=retry_review,
                    require_llm_review=True,
                )
                log_action(
                    ticket_id,
                    "ajan_yeniden_arama",
                    f"Yeniden yazılmış sorguyla {len(retry_sources)} kaynak bulundu; "
                    f"Critic={retry_critic['result']}.",
                )
                if len(retry_critic["reasons"]) < len(critic["reasons"]):
                    sources = retry_sources
                    generated = retry_generated
                    llm_review = retry_review
                    critic = retry_critic
                    candidate_solution = retry_generated["answer"]
                    candidate_citations = retry_generated["citations"]
            except (LLMUnavailableError, LLMResponseError, ValueError) as exc:
                log_action(ticket_id, "ajan_yeniden_arama_hatasi", str(exc))
        else:
            log_action(
                ticket_id,
                "ajan_yeniden_arama",
                "Yeniden yazılmış sorguyla kaynak bulunamadı.",
            )
    answer_approved = (
        generated is not None
        and not generated["abstained"]
        and llm_review is not None
        and critic["result"] == "Geçti"
    )
    if answer_approved:
        solution = candidate_solution
    else:
        solution = fallback_solution
    approval = (
        needs_approval(ticket["description"], result.priority, result.confidence)
        or not answer_approved
        or generated is None
        or generated["abstained"]
        or llm_review is None
        or bool(generated and generated.get("requires_approval"))
    )
    status = "Onay Bekliyor" if approval else "Atama Taslağı"
    prompt_tokens = sum(item["prompt_tokens"] for item in usage_rows)
    completion_tokens = sum(item["completion_tokens"] for item in usage_rows)
    latency_ms = sum(item["duration_ms"] for item in usage_rows) if usage_rows else None
    model_name = usage_rows[0]["model"] if usage_rows else None
    if llm_error:
        llm_status = "unavailable"
    elif answer_approved:
        llm_status = "complete"
    elif generated and not generated["abstained"]:
        llm_status = "review_required"
    else:
        llm_status = "abstained"
    sla_modifier = f"+{SLA_HOURS.get(result.priority, 24)} hours"

    with connect() as db:
        db.execute(
            """
            UPDATE tickets
            SET category=?, priority=?, team=?, assigned_team=?, assigned_to_id=NULL,
                confidence=?, status=?, solution=?, sources=?, requires_approval=?,
                model_name=?, llm_status=?, follow_up_question=?, llm_prompt_tokens=?,
                llm_completion_tokens=?, llm_latency_ms=?,
                first_response_at=COALESCE(first_response_at, datetime('now')),
                sla_due_at=COALESCE(sla_due_at, datetime('now', ?)),
                updated_at=datetime('now')
            WHERE id=?
            """,
            (
                result.category,
                result.priority,
                result.team,
                None if approval else result.team,
                result.confidence,
                status,
                solution,
                json.dumps(sources, ensure_ascii=False),
                int(approval),
                model_name,
                llm_status,
                follow_up_question,
                prompt_tokens,
                completion_tokens,
                latency_ms,
                sla_modifier,
                ticket_id,
            ),
        )
        refreshed = db.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()

    if approval:
        with connect() as db:
            existing = db.execute(
                "SELECT id FROM approvals WHERE ticket_id=? AND decision IS NULL",
                (ticket_id,),
            ).fetchone()
            if existing is None:
                db.execute(
                    "INSERT INTO approvals(ticket_id, requester) VALUES (?, 'sistem')",
                    (ticket_id,),
                )
        with connect() as db:
            approvers = db.execute(
                "SELECT id FROM users WHERE active=1 AND role IN ('approver', 'admin')"
            ).fetchall()
        for approver in approvers:
            queue_notification(
                ticket_id,
                "onay_kuyrugu",
                f"#{ticket_id} kaydı insan onayı bekliyor.",
                approver["id"],
            )
    else:
        _notify_ticket_participants(
            refreshed, f"#{ticket_id} kaydı ekip atama taslağıyla oluşturuldu."
        )
    if llm_error:
        log_action(ticket_id, "llm_hatasi", llm_error, "sistem")
    log_action(
        ticket_id,
        "analiz",
        f"Kategori={result.category}; Öncelik={result.priority}; Güven={result.confidence}; LLM={llm_status}",
    )
    log_action(ticket_id, "critic_denetimi", json.dumps(critic, ensure_ascii=False))
    return get_ticket(ticket_id)


def get_ticket(ticket_id: int) -> dict:
    with connect() as db:
        ticket = db.execute(
            """
            SELECT tickets.*, requester.full_name AS requester_name,
                   assignee.full_name AS assignee_name
            FROM tickets
            LEFT JOIN users AS requester ON requester.id=tickets.requester_id
            LEFT JOIN users AS assignee ON assignee.id=tickets.assigned_to_id
            WHERE tickets.id=?
            """,
            (ticket_id,),
        ).fetchone()
        if ticket is None:
            raise KeyError("Destek kaydı bulunamadı.")
        result = dict(ticket)
        result["sources"] = json.loads(result["sources"]) if result["sources"] else []
        approval = db.execute(
            "SELECT * FROM approvals WHERE ticket_id=? ORDER BY id DESC LIMIT 1",
            (ticket_id,),
        ).fetchone()
        result["approval"] = dict(approval) if approval else None
        logs = db.execute(
            "SELECT * FROM audit_logs WHERE ticket_id=? ORDER BY id DESC",
            (ticket_id,),
        ).fetchall()
        result["audit_logs"] = [dict(row) for row in logs]
        notifications = db.execute(
            "SELECT * FROM notifications WHERE ticket_id=? ORDER BY id DESC",
            (ticket_id,),
        ).fetchall()
        result["notifications"] = [dict(row) for row in notifications]
        comments = db.execute(
            """
            SELECT comments.id, comments.body, comments.created_at, users.full_name,
                   users.role
            FROM comments JOIN users ON users.id=comments.user_id
            WHERE comments.ticket_id=? ORDER BY comments.id
            """,
            (ticket_id,),
        ).fetchall()
        result["comments"] = [dict(row) for row in comments]
        feedback = db.execute(
            "SELECT rating, corrected_category, corrected_team, comment FROM feedback WHERE ticket_id=?",
            (ticket_id,),
        ).fetchone()
        result["feedback"] = dict(feedback) if feedback else None
        return result


def assign_ticket(
    ticket_id: int,
    team_id: int,
    technician_id: int,
    actor: dict,
) -> dict:
    with connect() as db:
        ticket = db.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
        if ticket is None:
            raise KeyError("Destek kaydı bulunamadı.")
        if ticket["status"] in ("Çözüldü", "Reddedildi"):
            raise ValueError("Kapatılmış kayıt yeniden atanamaz.")
        if ticket["requires_approval"]:
            approval = db.execute(
                "SELECT decision FROM approvals WHERE ticket_id=? ORDER BY id DESC LIMIT 1",
                (ticket_id,),
            ).fetchone()
            if approval is None or approval["decision"] != "Onaylandi":
                raise ValueError("Onay tamamlanmadan kayıt atanamaz.")
        team = db.execute("SELECT * FROM teams WHERE id=?", (team_id,)).fetchone()
        technician = db.execute(
            "SELECT * FROM users WHERE id=? AND active=1 AND role='technician'",
            (technician_id,),
        ).fetchone()
        if team is None or technician is None:
            raise ValueError("Ekip veya aktif teknisyen bulunamadı.")
        if technician["team_id"] != team_id:
            raise ValueError("Teknisyen seçilen ekibe bağlı değil.")
        if actor["role"] == "technician" and actor["team_id"] != team_id:
            raise PermissionError("Teknisyen yalnızca kendi ekibine atama yapabilir.")
        changed = (
            ticket["assigned_team"] != team["name"]
            or ticket["assigned_to_id"] != technician_id
        )
        is_reassignment = ticket["assigned_to_id"] is not None and changed
        db.execute(
            """
            UPDATE tickets SET assigned_team=?, assigned_to_id=?, status='Atandı',
                reassignment_count=reassignment_count + ?, updated_at=datetime('now')
            WHERE id=?
            """,
            (team["name"], technician_id, int(is_reassignment), ticket_id),
        )
        db.execute(
            "UPDATE tickets SET first_response_at=COALESCE(first_response_at, datetime('now')) WHERE id=?",
            (ticket_id,),
        )
    log_action(
        ticket_id,
        "atama",
        f"Ekip={team['name']}; Teknisyen={technician['username']}",
        actor["username"],
    )
    queue_notification(
        ticket_id,
        "atanan_teknisyen",
        f"#{ticket_id} kaydı size atandı.",
        technician_id,
    )
    return get_ticket(ticket_id)


def resolve_approval(
    ticket_id: int,
    decision: str,
    approver: dict,
    comment: str,
) -> dict:
    if decision not in ("Onaylandi", "Reddedildi"):
        raise ValueError("Geçersiz karar.")
    with connect() as db:
        approval = db.execute(
            "SELECT id FROM approvals WHERE ticket_id=? AND decision IS NULL",
            (ticket_id,),
        ).fetchone()
        if approval is None:
            raise ValueError("Bekleyen onay kaydı bulunamadı.")
        db.execute(
            """
            UPDATE approvals
            SET decision=?, approver=?, approver_id=?, comment=?, decided_at=datetime('now')
            WHERE id=?
            """,
            (
                decision,
                approver["full_name"],
                approver["id"],
                redact_sensitive_text(comment)[:1000],
                approval["id"],
            ),
        )
        status = "Atama Taslağı" if decision == "Onaylandi" else "Reddedildi"
        db.execute(
            """
            UPDATE tickets
            SET status=?, assigned_team=CASE WHEN ?='Onaylandi' THEN team ELSE NULL END,
                updated_at=datetime('now')
            WHERE id=?
            """,
            (status, decision, ticket_id),
        )
        ticket = db.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
    log_action(
        ticket_id,
        "insan_onayi",
        f"{decision}: {comment}",
        approver["username"],
    )
    decision_label = "Onaylandı" if decision == "Onaylandi" else "Reddedildi"
    _notify_ticket_participants(
        ticket, f"#{ticket_id} kaydı için insan onayı: {decision_label}."
    )
    return get_ticket(ticket_id)


def resolve_ticket(ticket_id: int, resolution: str, actor: dict) -> dict:
    with connect() as db:
        ticket = db.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
        if ticket is None:
            raise KeyError("Destek kaydı bulunamadı.")
        if actor["role"] != "admin" and ticket["assigned_to_id"] != actor["id"]:
            raise PermissionError("Yalnızca atanan teknisyen kaydı çözebilir.")
        if ticket["status"] not in ("Atandı", "Inceleniyor"):
            raise ValueError("Kayıt çözüm için uygun durumda değil.")
        if ticket["requires_approval"]:
            approval = db.execute(
                """
                SELECT decision FROM approvals
                WHERE ticket_id=? ORDER BY id DESC LIMIT 1
                """,
                (ticket_id,),
            ).fetchone()
            if approval is None or approval["decision"] != "Onaylandi":
                raise ValueError("İnsan onayı tamamlanmadan kayıt çözülemez.")
        db.execute(
            """
            UPDATE tickets
            SET status='Çözüldü', resolution=?, resolved_by_id=?,
                resolved_at=datetime('now'),
                updated_at=datetime('now')
            WHERE id=?
            """,
            (redact_sensitive_text(resolution.strip())[:3000], actor["id"], ticket_id),
        )
        updated = db.execute("SELECT * FROM tickets WHERE id=?", (ticket_id,)).fetchone()
    log_action(ticket_id, "cozum_kaydi", "Çözüm kaydedildi.", actor["username"])
    _notify_ticket_participants(updated, f"#{ticket_id} kaydı çözüldü.")
    return get_ticket(ticket_id)


def add_comment(ticket_id: int, user: dict, body: str) -> dict:
    safe_body = redact_sensitive_text(body.strip())
    with connect() as db:
        ticket = db.execute(
            "SELECT requester_id FROM tickets WHERE id=?", (ticket_id,)
        ).fetchone()
        if ticket is None:
            raise KeyError("Destek kaydı bulunamadı.")
        if user["role"] == "employee" and ticket["requester_id"] != user["id"]:
            raise PermissionError("Bu kayda erişim yetkiniz yok.")
        cursor = db.execute(
            "INSERT INTO comments(ticket_id, user_id, body) VALUES (?, ?, ?)",
            (ticket_id, user["id"], safe_body[:2000]),
        )
    log_action(ticket_id, "yorum", f"Yorum #{cursor.lastrowid} eklendi.", user["username"])
    return get_ticket(ticket_id)


def record_feedback(
    ticket_id: int,
    user: dict,
    corrected_category: str | None,
    corrected_team: str | None,
    rating: int,
    comment: str,
) -> dict:
    with connect() as db:
        ticket = db.execute(
            "SELECT requester_id, status FROM tickets WHERE id=?", (ticket_id,)
        ).fetchone()
        if ticket is None:
            raise KeyError("Destek kaydı bulunamadı.")
        if ticket["requester_id"] != user["id"]:
            raise PermissionError("Yalnızca talep sahibi değerlendirme yapabilir.")
        if ticket["status"] != "Çözüldü":
            raise ValueError("Yalnızca çözülen kayıt değerlendirilebilir.")
        valid_categories = {"Donanim", "Ag", "Yazdirma", "Erisim", "Yazilim", "Diger"}
        if corrected_category is not None and corrected_category not in valid_categories:
            raise ValueError("Düzeltilen kategori geçersiz.")
        if corrected_team is not None:
            team_exists = db.execute(
                "SELECT 1 FROM teams WHERE name=?", (corrected_team,)
            ).fetchone()
            if team_exists is None:
                raise ValueError("Düzeltilen ekip bulunamadı.")
        db.execute(
            """
            INSERT INTO feedback(ticket_id, user_id, corrected_category, corrected_team, rating, comment)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticket_id, user_id) DO UPDATE SET
                corrected_category=excluded.corrected_category,
                corrected_team=excluded.corrected_team,
                rating=excluded.rating,
                comment=excluded.comment,
                created_at=datetime('now')
            """,
            (
                ticket_id,
                user["id"],
                corrected_category,
                corrected_team,
                rating,
                redact_sensitive_text(comment.strip())[:1000],
            ),
        )
    log_action(ticket_id, "geri_bildirim", f"Puan={rating}", user["username"])
    return get_ticket(ticket_id)


def mark_sla_warnings() -> int:
    with connect() as db:
        due_tickets = db.execute(
            """
            SELECT * FROM tickets
            WHERE status!='Çözüldü' AND sla_due_at IS NOT NULL
              AND sla_warning_sent_at IS NULL
              AND datetime(sla_due_at) <= datetime('now', '+30 minutes')
            """
        ).fetchall()
        for ticket in due_tickets:
            db.execute(
                "UPDATE tickets SET sla_warning_sent_at=datetime('now') WHERE id=?",
                (ticket["id"],),
            )
    for ticket in due_tickets:
        _notify_ticket_participants(
            ticket, f"#{ticket['id']} kaydının SLA süresi dolmak üzere veya aşıldı."
        )
        log_action(ticket["id"], "sla_uyarisi", "SLA zamanı yaklaşan kayıt için bildirim üretildi.")
    return len(due_tickets)
