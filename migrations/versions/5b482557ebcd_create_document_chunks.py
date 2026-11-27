"""Store chunks and their source document positions.

Revision ID: 5b482557ebcd
Revises: d97aabf3087c
"""

import sqlalchemy as sa
from alembic import op

revision = "5b482557ebcd"
down_revision = "d97aabf3087c"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "document_chunks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            name="fk_document_chunks_document_id",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "document_id", "chunk_index", name="uq_document_chunks_document_index"
        ),
        sa.CheckConstraint(
            "chunk_index >= 0", name="ck_document_chunks_nonnegative_index"
        ),
        sa.CheckConstraint(
            "page_number IS NULL OR page_number >= 1",
            name="ck_document_chunks_positive_page",
        ),
        sa.CheckConstraint("length(text) > 0", name="ck_document_chunks_nonempty_text"),
    )


def downgrade() -> None:
    op.drop_table("document_chunks")
