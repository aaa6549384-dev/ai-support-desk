from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing_extensions import TypedDict

from app.models.ticket import TicketCategory, TicketPriority, TicketStatus

TicketTitle = Annotated[str, Field(min_length=3, max_length=200, pattern=r"^[^\x00]+$")]
TicketDescription = Annotated[str, Field(min_length=1, pattern=r"^[^\x00]+$")]


class TicketCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: TicketTitle
    description: TicketDescription
    category: TicketCategory | None = None
    priority: TicketPriority | None = None


class TicketClassificationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    description: Annotated[
        TicketDescription, StringConstraints(strip_whitespace=True, max_length=4000)
    ]


class TicketClassification(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    title: Annotated[TicketTitle, StringConstraints(strip_whitespace=True)]
    category: TicketCategory
    priority: TicketPriority


class TicketUpdate(TypedDict, total=False):
    __pydantic_config__ = ConfigDict(extra="forbid")

    title: TicketTitle
    description: TicketDescription
    status: TicketStatus
    category: TicketCategory | None
    priority: TicketPriority | None


class TicketRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    description: str
    status: TicketStatus
    category: TicketCategory | None
    priority: TicketPriority | None
    owner_id: int | None
