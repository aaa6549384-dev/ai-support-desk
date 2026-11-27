"""Store user-confirmed ticket classifications.

Revision ID: 2f5de4c98a73
Revises: 877f2e80173b
"""

import sqlalchemy as sa
from alembic import op

revision = "2f5de4c98a73"
down_revision = "877f2e80173b"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("tickets", sa.Column("category", sa.String(20), nullable=True))
    op.add_column("tickets", sa.Column("priority", sa.String(10), nullable=True))
    op.create_check_constraint(
        "ck_ticket_category",
        "tickets",
        "category IN ('access', 'network', 'hardware', 'software', 'other')",
    )
    op.create_check_constraint(
        "ck_ticket_priority", "tickets", "priority IN ('low', 'medium', 'high')"
    )


def downgrade() -> None:
    op.drop_constraint("ck_ticket_priority", "tickets", type_="check")
    op.drop_constraint("ck_ticket_category", "tickets", type_="check")
    op.drop_column("tickets", "priority")
    op.drop_column("tickets", "category")
