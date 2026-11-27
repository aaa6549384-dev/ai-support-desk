"""Add users and ticket ownership.

Revision ID: 13a36d5e093a
Revises: 6eb2a4412a7e
"""

import sqlalchemy as sa
from alembic import op

revision = "13a36d5e093a"
down_revision = "6eb2a4412a7e"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("username", sa.String(64), nullable=False),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("role", sa.String(10), server_default="user", nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.UniqueConstraint("username", name="uq_users_username"),
        sa.CheckConstraint("role IN ('user', 'admin')", name="ck_user_role"),
    )
    op.add_column("tickets", sa.Column("owner_id", sa.Integer(), nullable=True))
    op.create_foreign_key(
        "fk_tickets_owner_id_users", "tickets", "users", ["owner_id"], ["id"]
    )
    op.create_index("ix_tickets_owner_id", "tickets", ["owner_id"])


def downgrade() -> None:
    op.drop_index("ix_tickets_owner_id", table_name="tickets")
    op.drop_constraint("fk_tickets_owner_id_users", "tickets", type_="foreignkey")
    op.drop_column("tickets", "owner_id")
    op.drop_table("users")
