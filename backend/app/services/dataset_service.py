from ..database import get_connection


def get_dataset(
    limit: int,
    offset: int,
    split_type: str | None = None,
    zipcode: str | None = None
):
    """Retrieve filtered and paginated property records."""

    conditions = []
    params = []

    if split_type is not None:
        conditions.append("split_type = %s")
        params.append(split_type)

    if zipcode is not None:
        conditions.append("zipcode = %s")
        params.append(zipcode)

    where_clause = (
        "WHERE " + " AND ".join(conditions)
        if conditions else ""
    )

    with get_connection() as conn:
        with conn.cursor() as cursor:

            cursor.execute(
                f"""
                SELECT COUNT(*) AS total
                FROM property_dataset
                {where_clause};
                """,
                params
            )

            total = cursor.fetchone()["total"]

            cursor.execute(
                f"""
                SELECT *
                FROM property_dataset
                {where_clause}
                ORDER BY sample_id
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


def get_dataset_statistics():
    """Retrieve aggregated property dataset statistics."""

    with get_connection() as conn:
        with conn.cursor() as cursor:

            # Overall dataset statistics
            cursor.execute("""
                SELECT
                    COUNT(*) AS total_records,
                    COUNT(DISTINCT property_id)
                        AS unique_properties,
                    COUNT(DISTINCT zipcode)
                        AS unique_zipcodes,
                    AVG(price) AS average_price,
                    MIN(price) AS min_price,
                    MAX(price) AS max_price,
                    PERCENTILE_CONT(0.5)
                        WITHIN GROUP (ORDER BY price)
                        AS median_price,
                    AVG(sqft_living) AS average_living_area,
                    AVG(bedrooms) AS average_bedrooms,
                    AVG(bathrooms) AS average_bathrooms
                FROM property_dataset;
            """)

            summary = cursor.fetchone()

            # Dataset split distribution
            cursor.execute("""
                SELECT
                    split_type,
                    COUNT(*) AS sample_count,
                    AVG(price) AS average_price
                FROM property_dataset
                GROUP BY split_type
                ORDER BY sample_count DESC;
            """)

            by_split = cursor.fetchall()

            # ZIP code statistics
            cursor.execute("""
                SELECT
                    zipcode,
                    COUNT(*) AS sample_count,
                    AVG(price) AS average_price,
                    AVG(sqft_living) AS average_living_area
                FROM property_dataset
                GROUP BY zipcode
                ORDER BY zipcode;
            """)

            by_zipcode = cursor.fetchall()

            # Bedroom distribution
            cursor.execute("""
                SELECT
                    bedrooms,
                    COUNT(*) AS sample_count,
                    AVG(price) AS average_price
                FROM property_dataset
                GROUP BY bedrooms
                ORDER BY bedrooms;
            """)

            by_bedrooms = cursor.fetchall()

            # Price distribution in $100,000 intervals
            cursor.execute("""
                SELECT
                    FLOOR(price / 100000)::integer
                        * 100000 AS price_from,
                    COUNT(*) AS sample_count
                FROM property_dataset
                GROUP BY 1
                ORDER BY 1;
            """)

            price_distribution = cursor.fetchall()

    return {
        "summary": summary,
        "by_split": by_split,
        "by_zipcode": by_zipcode,
        "by_bedrooms": by_bedrooms,
        "price_distribution": price_distribution
    }