from typing import Literal

from sqlalchemy import CheckConstraint, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

TicketStatus = Literal["open", "in_progress", "closed"]
TicketCategory = Literal["access", "network", "hardware", "software", "other"]
TicketPriority = Literal["low", "medium", "high"]


class Ticket(Base):
    __tablename__ = "tickets"

    __table_args__ = (
        CheckConstraint(
            "status IN ('open', 'in_progress', 'closed')",
            name="ck_ticket_status",
        ),
        CheckConstraint(
            "category IN ('access', 'network', 'hardware', 'software', 'other')",
            name="ck_ticket_category",
        ),
        CheckConstraint(
            "priority IN ('low', 'medium', 'high')", name="ck_ticket_priority"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)

    title: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    description: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    status: Mapped[TicketStatus] = mapped_column(
        String(20),
        default="open",
        server_default="open",
        nullable=False,
    )
    category: Mapped[TicketCategory | None] = mapped_column(String(20))
    priority: Mapped[TicketPriority | None] = mapped_column(String(10))
    owner_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", name="fk_tickets_owner_id_users"), index=True
    )
