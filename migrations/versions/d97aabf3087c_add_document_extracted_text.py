"""Store extracted text for uploaded documents.

Revision ID: d97aabf3087c
Revises: 9fc5c4e151e0
"""

import sqlalchemy as sa
from alembic import op

revision = "d97aabf3087c"
down_revision = "9fc5c4e151e0"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("extracted_text", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("documents", "extracted_text")
