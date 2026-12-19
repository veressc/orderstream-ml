-- The original event wins. Only replay copies are expected in this simulation.
WITH ranked AS (
    SELECT *, row_number() OVER (PARTITION BY order_id ORDER BY retry) AS rn
    FROM events
)
SELECT order_id, placed_at, distance_km, backlog_hours, items, promised_hours,
       (hour(placed_at) >= 16)::INTEGER AS evening,
       (isodow(placed_at) >= 6)::INTEGER AS weekend,
       (delivered_at > placed_at + promised_hours * INTERVAL '1 hour')::INTEGER AS late
FROM ranked
WHERE rn = 1
  AND distance_km BETWEEN 1 AND 600
  AND backlog_hours BETWEEN 0 AND 14
  AND items BETWEEN 1 AND 8
  AND promised_hours IN (24, 48, 72)
  AND delivered_at BETWEEN placed_at AND placed_at + INTERVAL '96 hours'
ORDER BY order_id
