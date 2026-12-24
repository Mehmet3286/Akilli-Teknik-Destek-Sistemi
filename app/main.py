import os
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.auth import (
    SESSION_COOKIE,
    SESSION_HOURS,
    create_initial_admin,
    create_user,
    get_session_user,
    list_users,
    login,
    logout,
    user_count,
)
from app.classifier import TicketClassifier
from app.database import connect, dict_rows, init_db
from app.evaluation import (
    BENCHMARK_PATH,
    SAMPLE_SIZE,
    TURKISH_BENCHMARK_PATH,
    evaluate,
    run_llm_benchmark,
)
from app.llm import OllamaClient
from app.rag import RagEngine
from app.workflow import (
    add_comment,
    analyze_ticket,
    assign_ticket,
    create_ticket,
    get_ticket,
    mark_sla_warnings,
    record_feedback,
    resolve_approval,
    resolve_ticket,
)

app = FastAPI(title="Akıllı Teknik Destek Sistemi")
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")

init_db()
classifier = TicketClassifier()
llm_client = OllamaClient()
rag_engine = RagEngine()
rag_engine.refresh_history()


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=10, max_length=256)


class AdminSetup(Credentials):
    full_name: str = Field(min_length=1, max_length=100)


class UserCreate(Credentials):
    full_name: str = Field(min_length=1, max_length=100)
    role: Literal["employee", "technician", "approver"]
    team_id: int | None = None


class TicketCreate(BaseModel):
    title: str = Field(min_length=3, max_length=160)
    description: str = Field(min_length=10, max_length=3000)
    impact: Literal["Dusuk", "Orta", "Yuksek"] = "Orta"
    urgency: Literal["Dusuk", "Orta", "Yuksek"] = "Orta"


class ApprovalDecision(BaseModel):
    decision: Literal["Onaylandi", "Reddedildi"]
    comment: str = Field(max_length=1000, default="")


class Resolution(BaseModel):
    resolution: str = Field(min_length=3, max_length=3000)


class Assignment(BaseModel):
    team_id: int
    technician_id: int


class CommentCreate(BaseModel):
    body: str = Field(min_length=1, max_length=2000)


class TicketFeedback(BaseModel):
    corrected_category: str | None = None
    corrected_team: str | None = None
    rating: int = Field(ge=1, le=5)
    comment: str = Field(max_length=1000, default="")


class EvaluationRun(BaseModel):
    sample_size: int = Field(default=SAMPLE_SIZE, ge=SAMPLE_SIZE, le=102)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


def current_user(request: Request) -> dict:
    user = get_session_user(request.cookies.get(SESSION_COOKIE))
    if user is None:
        raise HTTPException(status_code=401, detail="Oturum açmanız gerekiyor.")
    return user


def require_roles(*roles: str):
    def dependency(user: dict = Depends(current_user)) -> dict:
        if user["role"] not in roles and user["role"] != "admin":
            raise HTTPException(status_code=403, detail="Bu işlem için yetkiniz yok.")
        return user

    return dependency


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=SESSION_HOURS * 3600,
        httponly=True,
        secure=os.getenv("COOKIE_SECURE", "").lower() in {"1", "true", "yes"},
        samesite="strict",
        path="/",
    )


def _ticket_access(ticket: dict, user: dict) -> None:
    if user["role"] in {"admin", "technician"}:
        return
    if user["role"] == "approver" and ticket["status"] == "Onay Bekliyor":
        return
    if ticket["requester_id"] == user["id"]:
        return
    raise HTTPException(status_code=403, detail="Bu kayda erişim yetkiniz yok.")


def _tickets_for_user(status: str | None, user: dict) -> list[dict]:
    clauses = []
    parameters: list = []
    if status:
        clauses.append("status=?")
        parameters.append(status)
    if user["role"] == "employee":
        clauses.append("requester_id=?")
        parameters.append(user["id"])
    elif user["role"] == "approver":
        clauses.append("(status='Onay Bekliyor' OR requester_id=?)")
        parameters.append(user["id"])
    query = "SELECT * FROM tickets"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY id DESC"
    with connect() as db:
        rows = db.execute(query, parameters).fetchall()
    return dict_rows(rows)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/api/session")
def session_status(request: Request):
    return {
        "setup_required": user_count() == 0,
        "user": get_session_user(request.cookies.get(SESSION_COOKIE)),
    }


@app.post("/api/setup")
def setup(payload: AdminSetup, response: Response):
    try:
        user = create_initial_admin(
            payload.username, payload.full_name, payload.password
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session = login(payload.username, payload.password)
    if session is None:
        raise HTTPException(status_code=500, detail="Yönetici oturumu oluşturulamadı.")
    _set_session_cookie(response, session[0])
    return {"user": user}


@app.post("/api/login")
def sign_in(payload: Credentials, response: Response):
    session = login(payload.username, payload.password)
    if session is None:
        raise HTTPException(status_code=401, detail="Kullanıcı adı veya parola hatalı.")
    _set_session_cookie(response, session[0])
    return {"user": session[1]}


@app.post("/api/logout")
def sign_out(request: Request, response: Response):
    logout(request.cookies.get(SESSION_COOKIE))
    response.delete_cookie(SESSION_COOKIE, path="/", samesite="strict")
    return {"ok": True}


@app.get("/api/users")
def users(_: dict = Depends(require_roles("admin"))):
    return {"users": list_users()}


@app.post("/api/users", status_code=201)
def add_user(payload: UserCreate, user: dict = Depends(require_roles("admin"))):
    try:
        created = create_user(
            payload.username,
            payload.full_name,
            payload.password,
            payload.role,
            payload.team_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"user": created}


@app.get("/api/teams")
def teams(_: dict = Depends(current_user)):
    with connect() as db:
        rows = db.execute("SELECT id, name, category FROM teams ORDER BY name").fetchall()
    return {"teams": dict_rows(rows)}


@app.get("/api/users/technicians")
def technicians(_: dict = Depends(require_roles("technician"))):
    with connect() as db:
        rows = db.execute(
            """
            SELECT id, username, full_name, team_id FROM users
            WHERE active=1 AND role='technician' ORDER BY full_name
            """
        ).fetchall()
    return {"technicians": dict_rows(rows)}


@app.post("/api/tickets", status_code=201)
def create(payload: TicketCreate, user: dict = Depends(current_user)):
    ticket_id = create_ticket(
        payload.title,
        payload.description,
        payload.impact,
        payload.urgency,
        user["id"],
    )
    try:
        ticket = analyze_ticket(ticket_id, classifier, rag_engine, llm_client)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=f"Kayıt analiz edilemedi: {exc}") from exc
    return {"ticket": ticket}


@app.get("/api/tickets")
def list_tickets(status: str | None = None, user: dict = Depends(current_user)):
    return {"tickets": _tickets_for_user(status, user)}


@app.get("/api/tickets/{ticket_id}")
def ticket_detail(ticket_id: int, user: dict = Depends(current_user)):
    try:
        ticket = get_ticket(ticket_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _ticket_access(ticket, user)
    return {"ticket": ticket}


@app.post("/api/tickets/{ticket_id}/analyze")
def reanalyze(
    ticket_id: int,
    user: dict = Depends(require_roles("technician")),
):
    try:
        ticket = analyze_ticket(ticket_id, classifier, rag_engine, llm_client)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=f"Kayıt analiz edilemedi: {exc}") from exc
    return {"ticket": ticket}


@app.post("/api/tickets/{ticket_id}/assignment")
def assignment(
    ticket_id: int,
    payload: Assignment,
    user: dict = Depends(require_roles("technician")),
):
    try:
        return {
            "ticket": assign_ticket(
                ticket_id, payload.team_id, payload.technician_id, user
            )
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/tickets/{ticket_id}/approval")
def approval(
    ticket_id: int,
    payload: ApprovalDecision,
    user: dict = Depends(require_roles("approver")),
):
    try:
        return {
            "ticket": resolve_approval(
                ticket_id, payload.decision, user, payload.comment
            )
        }
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/tickets/{ticket_id}/resolve")
def resolve(
    ticket_id: int,
    payload: Resolution,
    user: dict = Depends(require_roles("technician")),
):
    try:
        ticket = resolve_ticket(ticket_id, payload.resolution, user)
        rag_engine.refresh_history()
        return {"ticket": ticket}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/tickets/{ticket_id}/comments")
def comment(
    ticket_id: int,
    payload: CommentCreate,
    user: dict = Depends(current_user),
):
    try:
        ticket = get_ticket(ticket_id)
        _ticket_access(ticket, user)
        return {"ticket": add_comment(ticket_id, user, payload.body)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.post("/api/tickets/{ticket_id}/feedback")
def feedback(
    ticket_id: int,
    payload: TicketFeedback,
    user: dict = Depends(current_user),
):
    try:
        ticket = get_ticket(ticket_id)
        _ticket_access(ticket, user)
        return {
            "ticket": record_feedback(
                ticket_id,
                user,
                payload.corrected_category,
                payload.corrected_team,
                payload.rating,
                payload.comment,
            )
        }
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/notifications")
def notifications(user: dict = Depends(current_user)):
    with connect() as db:
        rows = db.execute(
            """
            SELECT id, ticket_id, message, status, created_at
            FROM notifications
            WHERE user_id=? ORDER BY id DESC LIMIT 100
            """,
            (user["id"],),
        ).fetchall()
    return {"notifications": dict_rows(rows)}


@app.get("/api/dashboard")
def dashboard(_: dict = Depends(require_roles("technician"))):
    mark_sla_warnings()
    with connect() as db:
        total = db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        open_count = db.execute(
            "SELECT COUNT(*) FROM tickets WHERE status!='Çözüldü'"
        ).fetchone()[0]
        approvals = db.execute(
            "SELECT COUNT(*) FROM approvals WHERE decision IS NULL"
        ).fetchone()[0]
        overdue = db.execute(
            """
            SELECT COUNT(*) FROM tickets
            WHERE status!='Çözüldü' AND sla_due_at IS NOT NULL
              AND datetime(sla_due_at) < datetime('now')
            """
        ).fetchone()[0]
        operations = db.execute(
            """
            SELECT COALESCE(AVG((julianday(updated_at)-julianday(created_at))*24), 0)
                AS avg_resolution_hours,
                   COALESCE(SUM(reassignment_count), 0) AS reassignments
            FROM tickets WHERE status='Çözüldü'
            """
        ).fetchone()
        corrections = db.execute(
            """
            SELECT COUNT(*) FROM feedback
            JOIN tickets ON tickets.id=feedback.ticket_id
            WHERE (feedback.corrected_category IS NOT NULL
                   AND feedback.corrected_category!=tickets.category)
               OR (feedback.corrected_team IS NOT NULL
                   AND feedback.corrected_team!=tickets.team)
            """
        ).fetchone()[0]
        ratings = db.execute("SELECT AVG(rating), COUNT(rating) FROM feedback").fetchone()
        categories = dict_rows(
            db.execute(
                """
                SELECT COALESCE(category, 'Siniflandirilmadi') AS name, COUNT(*) AS count
                FROM tickets GROUP BY category ORDER BY count DESC
                """
            )
        )
        weekly_row = db.execute(
            """
            SELECT COUNT(*) AS opened,
                   SUM(CASE WHEN status='Çözüldü' AND resolved_at IS NOT NULL
                                 AND datetime(resolved_at) >= datetime('now', '-7 days')
                                 AND datetime(resolved_at) <= datetime('now')
                            THEN 1 ELSE 0 END) AS resolved,
                   SUM(CASE WHEN status='Çözüldü' AND resolved_at IS NOT NULL
                                 AND datetime(resolved_at) >= datetime('now', '-7 days')
                                 AND datetime(resolved_at) <= datetime('now')
                                 AND sla_due_at IS NOT NULL
                                 AND datetime(resolved_at) <= datetime(sla_due_at)
                            THEN 1 ELSE 0 END) AS resolved_within_sla,
                   SUM(CASE WHEN status='Çözüldü' AND resolved_at IS NOT NULL
                                 AND datetime(resolved_at) >= datetime('now', '-7 days')
                                 AND datetime(resolved_at) <= datetime('now')
                                 AND sla_due_at IS NOT NULL
                                 AND datetime(resolved_at) > datetime(sla_due_at)
                            THEN 1 ELSE 0 END) AS resolved_after_sla,
                   SUM(CASE WHEN status!='Çözüldü' AND sla_due_at IS NOT NULL
                                 AND datetime(sla_due_at) < datetime('now')
                            THEN 1 ELSE 0 END) AS open_overdue
            FROM tickets
            """
        ).fetchone()
        recurring_issues = dict_rows(
            db.execute(
                """
                SELECT lower(trim(title)) AS title, COUNT(*) AS count
                FROM tickets
                WHERE datetime(created_at) >= datetime('now', '-7 days')
                GROUP BY lower(trim(title))
                HAVING COUNT(*) > 1
                ORDER BY count DESC, title
                LIMIT 10
                """
            ).fetchall()
        )
    return {
        "total": total,
        "open": open_count,
        "waiting_approvals": approvals,
        "overdue_sla": overdue,
        "average_resolution_hours": round(operations["avg_resolution_hours"], 2),
        "reassignments": operations["reassignments"],
        "human_corrections": corrections,
        "average_rating": round(ratings[0], 2) if ratings[0] is not None else None,
        "rating_count": ratings[1],
        "categories": categories,
        "weekly_report": {
            "period_days": 7,
            "opened": weekly_row["opened"] or 0,
            "resolved": weekly_row["resolved"] or 0,
            "resolved_within_sla": weekly_row["resolved_within_sla"] or 0,
            "resolved_after_sla": weekly_row["resolved_after_sla"] or 0,
            "open_overdue": weekly_row["open_overdue"] or 0,
            "recurring_issues": recurring_issues,
        },
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/llm/status")
def llm_status(_: dict = Depends(require_roles("technician"))):
    return llm_client.status()


@app.get("/api/evaluation")
def evaluation(_: dict = Depends(require_roles("technician"))):
    return {"evaluation": evaluate(llm_client, classifier)}


@app.post("/api/evaluation/run")
def run_evaluation(
    payload: EvaluationRun,
    _: dict = Depends(require_roles("technician")),
):
    try:
        for dataset, save_path in (
            ("multilingual", BENCHMARK_PATH),
            ("turkish", TURKISH_BENCHMARK_PATH),
        ):
            run_llm_benchmark(
                llm_client,
                classifier=classifier,
                sample_limit=payload.sample_size,
                seed=payload.seed,
                dataset=dataset,
                save_path=save_path,
            )
        return {"evaluation": evaluate(llm_client, classifier)}
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
