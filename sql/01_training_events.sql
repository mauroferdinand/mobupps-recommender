
-- PostgreSQL
-- Data validation and chronological training split

CREATE TABLE training_events AS
WITH valid_events AS (
    SELECT DISTINCT i.*
    FROM interactions AS i
    INNER JOIN users AS u
        ON i.user_id = u.user_id
    INNER JOIN apps AS a
        ON i.app_id = a.app_id
    WHERE i.user_id IS NOT NULL
      AND i.app_id IS NOT NULL
      AND i.event_time IS NOT NULL
),
ordered AS (
    SELECT
        v.*,
        ROW_NUMBER() OVER (
            PARTITION BY v.user_id
            ORDER BY
                v.event_time,
                v.app_id,
                v.event_name,
                v.bundle_id
        ) AS event_position,
        COUNT(*) OVER (
            PARTITION BY v.user_id
        ) AS user_event_count
    FROM valid_events AS v
)
SELECT
    user_id,
    app_id,
    event_time,
    event_name,
    interaction_type,
    duration_seconds,
    event_position,
    user_event_count
FROM ordered
WHERE user_event_count < 5
   OR event_position <= user_event_count
       - GREATEST(
           1,
           FLOOR(user_event_count * 0.20)::integer
       );
