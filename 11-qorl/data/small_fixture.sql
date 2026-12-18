-- Deterministic small-scale CI fixture for QORL (< 1 s load, read-only role qorl_ro).
-- Temporarily override read-only default during initdb bootstrap.
SET default_transaction_read_only = off;

CREATE EXTENSION IF NOT EXISTS pg_hint_plan;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'qorl_ro') THEN
        CREATE ROLE qorl_ro LOGIN PASSWORD 'qorl_ro';
    END IF;
END
$$;

ALTER ROLE qorl_ro SET default_transaction_read_only = on;

CREATE TABLE customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    region TEXT NOT NULL,
    tier TEXT NOT NULL,
    signup_year INTEGER NOT NULL
);

CREATE TABLE products (
    id INTEGER PRIMARY KEY,
    sku TEXT NOT NULL,
    category TEXT NOT NULL,
    supplier_region TEXT NOT NULL,
    list_price NUMERIC(10, 2) NOT NULL
);

CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    region TEXT NOT NULL,
    status TEXT NOT NULL,
    order_year INTEGER NOT NULL,
    total_cents INTEGER NOT NULL
);

CREATE TABLE line_items (
    id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(id),
    product_id INTEGER NOT NULL REFERENCES products(id),
    quantity INTEGER NOT NULL,
    unit_price NUMERIC(10, 2) NOT NULL,
    discount_pct INTEGER NOT NULL
);

-- Deterministic correlated data across 4 tables:
-- 2,000 customers, 500 products, 10,000 orders, 25,000 line_items.
INSERT INTO customers (id, name, region, tier, signup_year)
SELECT
    g,
    'customer_' || g,
    (ARRAY['north', 'south', 'east', 'west'])[(g % 4) + 1],
    CASE
        WHEN g % 4 = 3 AND g % 5 = 0 THEN 'platinum'
        WHEN g % 10 = 0 THEN 'gold'
        WHEN g % 3 = 0 THEN 'silver'
        ELSE 'standard'
    END,
    2018 + (g % 8)
FROM generate_series(1, 2000) AS g;

INSERT INTO products (id, sku, category, supplier_region, list_price)
SELECT
    g,
    'SKU-' || lpad(g::text, 5, '0'),
    (ARRAY['electronics', 'books', 'hardware', 'home', 'apparel'])[(g % 5) + 1],
    (ARRAY['north', 'south', 'east', 'west'])[(g % 4) + 1],
    ((10 + (g * 17) % 490) + ((g % 99) / 100.0))::numeric(10, 2)
FROM generate_series(1, 500) AS g;

INSERT INTO orders (id, customer_id, region, status, order_year, total_cents)
SELECT
    g,
    ((g * 37) % 2000) + 1,
    (ARRAY['north', 'south', 'east', 'west'])[(g % 4) + 1],
    CASE
        WHEN g % 20 = 0 THEN 'cancelled'
        WHEN g % 7 = 0 THEN 'pending'
        ELSE 'completed'
    END,
    2020 + (g % 6),
    500 + ((g * 131) % 95000)
FROM generate_series(1, 10000) AS g;

INSERT INTO line_items (id, order_id, product_id, quantity, unit_price, discount_pct)
SELECT
    g,
    ((g * 29) % 10000) + 1,
    ((g * 13) % 500) + 1,
    (g % 6) + 1,
    ((15 + (g * 23) % 300) + ((g % 50) / 100.0))::numeric(10, 2),
    (g % 5) * 5
FROM generate_series(1, 25000) AS g;

CREATE INDEX idx_customers_region_tier ON customers (region, tier);
CREATE INDEX idx_products_category ON products (category);
CREATE INDEX idx_orders_customer_id ON orders (customer_id);
CREATE INDEX idx_orders_region_status ON orders (region, status);
CREATE INDEX idx_line_items_order_id ON line_items (order_id);
CREATE INDEX idx_line_items_product_id ON line_items (product_id);

GRANT USAGE ON SCHEMA public TO qorl_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO qorl_ro;

VACUUM FREEZE ANALYZE;
