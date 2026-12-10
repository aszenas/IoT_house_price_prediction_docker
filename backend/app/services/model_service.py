from ..database import get_connection


def get_models():
    """Retrieve available model configurations."""

    with get_connection() as conn:
        with conn.cursor() as cursor:

            cursor.execute("""
                SELECT
                    model_id,
                    model_name,
                    model_version,
                    algorithm,
                    hyperparameters,
                    features,
                    is_selected,
                    trained_at
                FROM models
                ORDER BY is_selected DESC,
                         model_version DESC,
                         model_name;
            """)

            return cursor.fetchall()

def get_model_metrics(
    model_id: int | None = None,
    split_type: str | None = None
):
    """Retrieve filtered model performance metrics."""

    conditions = []
    params = []

    if model_id is not None:
        conditions.append("m.model_id = %s")
        params.append(model_id)

    if split_type is not None:
        conditions.append("mm.split_type = %s")
        params.append(split_type)

    where_clause = (
        "WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    with get_connection() as conn:
        with conn.cursor() as cursor:

            cursor.execute(
                f"""
                SELECT
                    m.model_id,
                    m.model_name,
                    m.model_version,
                    m.is_selected,
                    mm.split_type,
                    mm.mae,
                    mm.rmse,
                    mm.r2
                FROM model_metrics mm
                JOIN models m
                    ON mm.model_id = m.model_id
                {where_clause}
                ORDER BY
                    m.model_name,
                    CASE mm.split_type
                        WHEN 'train' THEN 1
                        WHEN 'validation' THEN 2
                        WHEN 'test' THEN 3
                    END;
                """,
                params
            )

            return cursor.fetchall()


def get_model_evaluations(
    limit: int,
    offset: int,
    model_id: int | None = None
):
    """Retrieve paginated model evaluation results."""

    conditions = []
    params = []

    if model_id is not None:
        conditions.append("e.model_id = %s")
        params.append(model_id)

    where_clause = (
        "WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    with get_connection() as conn:
        with conn.cursor() as cursor:

            cursor.execute(
                f"""
                SELECT COUNT(*) AS total
                FROM model_evaluations e
                {where_clause};
                """,
                params
            )

            total = cursor.fetchone()["total"]

            cursor.execute(
                f"""
                SELECT
                    e.evaluation_id,
                    e.sample_id,
                    m.model_id,
                    m.model_name,
                    m.model_version,
                    p.split_type,
                    p.price AS actual_price,
                    e.predicted_price,
                    e.residual
                FROM model_evaluations e
                JOIN models m
                    ON e.model_id = m.model_id
                JOIN property_dataset p
                    ON e.sample_id = p.sample_id
                {where_clause}
                ORDER BY e.evaluation_id
                LIMIT %s OFFSET %s;
                """,
                [*params, limit, offset]
            )

            records = cursor.fetchall()

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "records": records
    }