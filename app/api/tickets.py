from collections.abc import Sequence

from fastapi import APIRouter, HTTPException, Response, status
from sqlalchemy import Select, select
from starlette.concurrency import run_in_threadpool

from app.ai.classification import classify_ticket
from app.api.dependencies import CurrentUser, DbSession
from app.api.llm import ConfiguredLlmProvider, observe_ai_operation
from app.models.ticket import Ticket, TicketCategory, TicketPriority, TicketStatus
from app.models.user import User
from app.schemas.ticket import (
    TicketClassification,
    TicketClassificationRequest,
    TicketCreate,
    TicketRead,
    TicketUpdate,
)

router = APIRouter(
    prefix="/tickets",
    tags=["Tickets"],
)


def visible_tickets(user: User) -> Select[tuple[Ticket]]:
    statement = select(Ticket)
    if user.role != "admin":
        statement = statement.where(Ticket.owner_id == user.id)
    return statement


def get_visible_ticket(ticket_id: int, db: DbSession, user: User) -> Ticket:
    ticket = db.scalar(visible_tickets(user).where(Ticket.id == ticket_id))
    if ticket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Ticket not found"
        )
    return ticket


@router.post(
    "/classify",
    response_model=TicketClassification,
    description="Suggest a title, category, and priority from the description without creating a ticket.",
    responses={503: {"description": "The classification provider is unavailable"}},
)
async def preview_ticket_classification(
    data: TicketClassificationRequest,
    response: Response,
    _current_user: CurrentUser,
    db: DbSession,
    provider: ConfiguredLlmProvider,
) -> TicketClassification:
    # Authentication opened a read transaction. Release it before calling the LLM.
    await run_in_threadpool(db.rollback)
    with observe_ai_operation("ticket_classification", provider):
        suggestion = await classify_ticket(data.description, provider)
    response.headers["Cache-Control"] = "no-store"
    return suggestion


@router.post(
    "/",
    response_model=TicketRead,
    status_code=status.HTTP_201_CREATED,
)
def create_ticket(
    data: TicketCreate, db: DbSession, current_user: CurrentUser
) -> Ticket:
    ticket = Ticket(**data.model_dump(), owner_id=current_user.id)

    db.add(ticket)
    db.commit()
    db.refresh(ticket)

    return ticket


@router.get("/", response_model=list[TicketRead])
def list_tickets(
    db: DbSession,
    current_user: CurrentUser,
    status: TicketStatus | None = None,
    category: TicketCategory | None = None,
    priority: TicketPriority | None = None,
) -> Sequence[Ticket]:
    statement = visible_tickets(current_user)
    if status is not None:
        statement = statement.where(Ticket.status == status)
    if category is not None:
        statement = statement.where(Ticket.category == category)
    if priority is not None:
        statement = statement.where(Ticket.priority == priority)
    return db.scalars(statement.order_by(Ticket.id)).all()


@router.get("/{ticket_id}", response_model=TicketRead)
def get_ticket(ticket_id: int, db: DbSession, current_user: CurrentUser) -> Ticket:
    return get_visible_ticket(ticket_id, db, current_user)


@router.patch("/{ticket_id}", response_model=TicketRead)
def update_ticket(
    ticket_id: int, data: TicketUpdate, db: DbSession, current_user: CurrentUser
) -> Ticket:
    ticket = get_visible_ticket(ticket_id, db, current_user)
    for field, value in data.items():
        setattr(ticket, field, value)
    db.commit()
    db.refresh(ticket)
    return ticket


@router.delete("/{ticket_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_ticket(ticket_id: int, db: DbSession, current_user: CurrentUser) -> Response:
    ticket = get_visible_ticket(ticket_id, db, current_user)
    db.delete(ticket)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
