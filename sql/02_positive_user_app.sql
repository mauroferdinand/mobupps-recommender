
-- PostgreSQL
-- Implicit positive-feedback feature engineering

CREATE TABLE positive_user_app AS
WITH weighted_events AS (
    SELECT
        user_id,
        app_id,
        event_time,
        CASE event_name
            WHEN 'af_install' THEN 3.0
            WHEN 'af_open' THEN 2.0
            WHEN 'af_complete_registration' THEN 4.0
            WHEN 'af_level_achieved' THEN 4.0
            WHEN 'af_purchase' THEN 5.0
            ELSE 0.0
        END AS event_weight
    FROM training_events
),
positive_aggregates AS (
    SELECT
        user_id,
        app_id,
        COUNT(*) AS positive_events,
        SUM(event_weight) AS raw_strength,
        MAX(event_time) AS last_positive_at
    FROM weighted_events
    WHERE event_weight > 0
    GROUP BY user_id, app_id
)
SELECT
    user_id,
    app_id,
    1 AS target,
    positive_events,
    raw_strength,
    1.0 + LN(1.0 + raw_strength) AS confidence,
    last_positive_at
FROM positive_aggregates;
