"""Store a model identifier and vector on each indexed chunk.

Revision ID: 2ee9843af023
Revises: 5b482557ebcd
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import VECTOR

revision = "2ee9843af023"
down_revision = "5b482557ebcd"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("document_chunks", sa.Column("embedding", VECTOR(384), nullable=True))
    op.add_column(
        "document_chunks", sa.Column("embedding_model", sa.String(100), nullable=True)
    )
    op.create_check_constraint(
        "ck_document_chunks_embedding_model_pair",
        "document_chunks",
        "(embedding IS NULL) = (embedding_model IS NULL)",
    )


def downgrade() -> None:
    op.drop_constraint(
        "ck_document_chunks_embedding_model_pair", "document_chunks", type_="check"
    )
    op.drop_column("document_chunks", "embedding_model")
    op.drop_column("document_chunks", "embedding")
