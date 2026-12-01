from datetime import datetime

import psycopg
from psycopg.types.json import Jsonb

from marginalia.agent.state import AgentResult


def save_run(
    conn: psycopg.Connection,
    result: AgentResult,
    started_at: datetime,
    finished_at: datetime,
    engine: str = "graph",
) -> int:
    """Saves the run and its steps in one transaction and returns the run id."""
    with conn.transaction():
        run_id = conn.execute(
            "INSERT INTO runs (question, engine, status, input_tokens, output_tokens,"
            " started_at, finished_at) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (
                result.question,
                engine,
                result.status,
                result.input_tokens,
                result.output_tokens,
                started_at,
                finished_at,
            ),
        ).fetchone()[0]
        for ordinal, step in enumerate(result.steps, start=1):
            conn.execute(
                "INSERT INTO run_steps (run_id, ordinal, name, input, output, input_tokens,"
                " output_tokens, duration_ms, error)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    run_id,
                    ordinal,
                    step.name,
                    Jsonb(step.input),
                    Jsonb(step.output),
                    step.input_tokens,
                    step.output_tokens,
                    step.duration_ms,
                    step.error,
                ),
            )
    return run_id
