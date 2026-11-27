"""Create the documents table.

Revision ID: 9fc5c4e151e0
Revises: 13a36d5e093a
"""

import sqlalchemy as sa
from alembic import op

revision = "9fc5c4e151e0"
down_revision = "13a36d5e093a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "documents",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("media_type", sa.String(50), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("content", sa.LargeBinary(), nullable=False),
        sa.Column("uploaded_by_id", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("size_bytes > 0", name="ck_documents_positive_size"),
        sa.ForeignKeyConstraint(
            ["uploaded_by_id"], ["users.id"], name="fk_documents_uploaded_by_id_users"
        ),
    )


def downgrade() -> None:
    op.drop_table("documents")
