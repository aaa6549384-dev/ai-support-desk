import os

import pytest
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError


def test_ticket_classification_migration_preserves_legacy_rows() -> None:
    database_url = os.getenv("TEST_POSTGRES_URL")
    if not database_url:
        pytest.skip("Set TEST_POSTGRES_URL to enable PostgreSQL migration checks")

    engine = create_engine(database_url, hide_parameters=True)
    try:
        assert engine.dialect.name == "postgresql"
        revision = ScriptDirectory.from_config(Config("alembic.ini")).get_revision(
            "2f5de4c98a73"
        )
        assert revision is not None
        with engine.connect() as connection, connection.begin() as transaction:
            connection.exec_driver_sql(
                "CREATE TEMP TABLE tickets (id integer PRIMARY KEY, title text NOT NULL)"
            )
            connection.exec_driver_sql("SET LOCAL search_path TO pg_temp, public")
            connection.exec_driver_sql(
                "INSERT INTO tickets VALUES (1, 'Legacy request')"
            )
            with Operations.context(MigrationContext.configure(connection)):
                revision.module.upgrade()

            row = connection.exec_driver_sql(
                "SELECT id, title, category, priority FROM tickets"
            ).one()
            assert tuple(row) == (1, "Legacy request", None, None)
            connection.exec_driver_sql(
                "UPDATE tickets SET category = 'network', priority = 'high' WHERE id = 1"
            )
            assert tuple(
                connection.exec_driver_sql(
                    "SELECT category, priority FROM tickets"
                ).one()
            ) == ("network", "high")
            with pytest.raises(IntegrityError), connection.begin_nested():
                connection.exec_driver_sql("UPDATE tickets SET category = 'invalid'")
            with pytest.raises(IntegrityError), connection.begin_nested():
                connection.exec_driver_sql("UPDATE tickets SET priority = 'invalid'")
            transaction.rollback()
    finally:
        engine.dispose()
