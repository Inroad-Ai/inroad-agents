"""add conversation cards

Revision ID: c1db4ca10cf1
Revises: 3b4afc88bfd6
Create Date: 2026-12-15 23:44:12.576096

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'c1db4ca10cf1'
down_revision: Union[str, Sequence[str], None] = '3b4afc88bfd6'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # The cards a thread showed (drafts, approvals and their outcome), so a
    # reopened thread shows them too.
    op.add_column(
        "conversations",
        sa.Column(
            "cards",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        schema="agents",
    )


def downgrade() -> None:
    op.drop_column("conversations", "cards", schema="agents")
