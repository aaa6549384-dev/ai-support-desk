"""Make document publication explicit.

Revision ID: 877f2e80173b
Revises: 2ee9843af023
"""

import sqlalchemy as sa
from alembic import op

revision = "877f2e80173b"
down_revision = "2ee9843af023"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column(
            "is_published", sa.Boolean(), nullable=False, server_default=sa.false()
        ),
    )


def downgrade() -> None:
    op.drop_column("documents", "is_published")
