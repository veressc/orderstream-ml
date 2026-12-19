-- One order lives in one shard. Retries reuse its payload and its partition key.
-- DuckDB's hash is deterministic for the pinned engine version.
WITH draws AS (
    SELECT i AS order_id,
           (hash(i, $seed, 'hour') % 24)::INTEGER AS order_hour,
           (hash(i, $seed, 'distance') % 600)::INTEGER + 1 AS distance_km,
           (hash(i, $seed, 'backlog') % 15)::INTEGER AS backlog_hours,
           (hash(i, $seed, 'items') % 8)::INTEGER + 1 AS items,
           (hash(i, $seed, 'promise') % 100)::INTEGER AS sla,
           ((hash(i, $seed, 'noise') % 1000000) + 0.5) / 1000000 AS u
    FROM range($start, $stop) AS t(i)
), bookings AS (
    SELECT *, TIMESTAMP '2026-01-01' + $day * INTERVAL '1 day'
                + order_hour * INTERVAL '1 hour' AS placed_at,
           CASE WHEN sla < 20 THEN 24 WHEN sla < 85 THEN 48 ELSE 72 END AS promised_hours
    FROM draws
), deliveries AS (
    SELECT *,
        -- The last term models disruptions unknown at checkout.
        greatest(2, least(96, round(
            7 + distance_km / 23 + backlog_hours + items * 0.6
            + 4 * (order_hour >= 16)::INTEGER
            + 5 * (isodow(placed_at) >= 6)::INTEGER
            + 6 * ln(u / (1 - u))
        )))::INTEGER AS actual_hours
    FROM bookings
)
SELECT order_id, placed_at, promised_hours, items,
       CASE WHEN order_id % 97 = 0 THEN -1 ELSE distance_km END AS distance_km,
       CASE WHEN order_id % 113 = 0 THEN NULL ELSE backlog_hours END AS backlog_hours,
       placed_at + actual_hours * INTERVAL '1 hour' AS delivered_at,
       retry
FROM deliveries CROSS JOIN (VALUES (0), (1)) AS attempts(retry)
WHERE retry = 0 OR order_id % 50 = 0
