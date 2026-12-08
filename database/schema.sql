-- CommercePilot PostgreSQL 17/18 Reference Schema
-- Equivalent to SQLAlchemy models in database/models.py

CREATE TABLE IF NOT EXISTS products (
    product_id VARCHAR(64) PRIMARY KEY,
    sku VARCHAR(64),
    product_name VARCHAR(255) NOT NULL,
    category VARCHAR(128) NOT NULL,
    brand VARCHAR(128),
    list_price DOUBLE PRECISION NOT NULL DEFAULT 0,
    weight_g DOUBLE PRECISION,
    length_cm DOUBLE PRECISION,
    height_cm DOUBLE PRECISION,
    width_cm DOUBLE PRECISION,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(64) PRIMARY KEY,
    customer_unique_id VARCHAR(64),
    city VARCHAR(128),
    state VARCHAR(32),
    zip_code_prefix VARCHAR(16),
    segment VARCHAR(64),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS orders (
    order_id VARCHAR(64) PRIMARY KEY,
    customer_id VARCHAR(64) REFERENCES customers(customer_id),
    order_status VARCHAR(32) NOT NULL,
    order_purchase_timestamp TIMESTAMP NOT NULL,
    order_approved_at TIMESTAMP,
    channel VARCHAR(64) NOT NULL DEFAULT 'storefront',
    currency VARCHAR(8) NOT NULL DEFAULT 'USD'
);

CREATE TABLE IF NOT EXISTS order_items (
    id SERIAL PRIMARY KEY,
    order_id VARCHAR(64) NOT NULL REFERENCES orders(order_id),
    order_item_id INTEGER NOT NULL DEFAULT 1,
    product_id VARCHAR(64) NOT NULL REFERENCES products(product_id),
    seller_id VARCHAR(64),
    quantity INTEGER NOT NULL DEFAULT 1,
    unit_price DOUBLE PRECISION NOT NULL DEFAULT 0,
    freight_value DOUBLE PRECISION NOT NULL DEFAULT 0,
    discount_amount DOUBLE PRECISION NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS payments (
    id SERIAL PRIMARY KEY,
    order_id VARCHAR(64) NOT NULL REFERENCES orders(order_id),
    payment_sequential INTEGER NOT NULL DEFAULT 1,
    payment_type VARCHAR(64) NOT NULL,
    payment_installments INTEGER NOT NULL DEFAULT 1,
    payment_value DOUBLE PRECISION NOT NULL DEFAULT 0,
    gateway_fee DOUBLE PRECISION NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS deliveries (
    order_id VARCHAR(64) PRIMARY KEY REFERENCES orders(order_id),
    carrier_name VARCHAR(128) NOT NULL,
    origin_state VARCHAR(32),
    destination_state VARCHAR(32),
    dispatched_at TIMESTAMP,
    estimated_delivery_date TIMESTAMP,
    delivered_at TIMESTAMP,
    delivery_status VARCHAR(32) NOT NULL,
    review_score DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS product_costs (
    product_id VARCHAR(64) PRIMARY KEY REFERENCES products(product_id),
    cogs_unit DOUBLE PRECISION NOT NULL,
    packaging_cost_unit DOUBLE PRECISION NOT NULL DEFAULT 0,
    inbound_freight_unit DOUBLE PRECISION NOT NULL DEFAULT 0,
    supplier_name VARCHAR(128),
    lead_time_days INTEGER NOT NULL DEFAULT 14,
    effective_from TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS operating_expenses (
    id SERIAL PRIMARY KEY,
    order_id VARCHAR(64) REFERENCES orders(order_id),
    product_id VARCHAR(64) REFERENCES products(product_id),
    expense_date TIMESTAMP,
    platform_fee DOUBLE PRECISION NOT NULL DEFAULT 0,
    payment_processing_fee DOUBLE PRECISION NOT NULL DEFAULT 0,
    ad_spend DOUBLE PRECISION NOT NULL DEFAULT 0,
    fulfillment_fee DOUBLE PRECISION NOT NULL DEFAULT 0,
    shipping_subsidy DOUBLE PRECISION NOT NULL DEFAULT 0,
    allocated_overhead DOUBLE PRECISION NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS returns (
    return_id VARCHAR(64) PRIMARY KEY,
    order_id VARCHAR(64) NOT NULL REFERENCES orders(order_id),
    product_id VARCHAR(64) NOT NULL REFERENCES products(product_id),
    return_date TIMESTAMP NOT NULL,
    quantity_returned INTEGER NOT NULL DEFAULT 1,
    return_reason VARCHAR(128) NOT NULL,
    refund_amount DOUBLE PRECISION NOT NULL DEFAULT 0,
    restocking_cost DOUBLE PRECISION NOT NULL DEFAULT 0,
    is_resellable BOOLEAN NOT NULL DEFAULT TRUE,
    return_status VARCHAR(32) NOT NULL DEFAULT 'completed'
);

CREATE TABLE IF NOT EXISTS inventory (
    product_id VARCHAR(64) PRIMARY KEY REFERENCES products(product_id),
    stock_on_hand INTEGER NOT NULL DEFAULT 0,
    reserved_stock INTEGER NOT NULL DEFAULT 0,
    reorder_point INTEGER NOT NULL DEFAULT 20,
    safety_stock INTEGER NOT NULL DEFAULT 10,
    reorder_qty INTEGER NOT NULL DEFAULT 50,
    warehouse_location VARCHAR(64),
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS demand_forecasts (
    id SERIAL PRIMARY KEY,
    product_id VARCHAR(64) NOT NULL REFERENCES products(product_id),
    forecast_date TIMESTAMP NOT NULL,
    horizon_days INTEGER NOT NULL,
    predicted_units DOUBLE PRECISION NOT NULL,
    lower_bound DOUBLE PRECISION NOT NULL,
    upper_bound DOUBLE PRECISION NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS risk_predictions (
    id SERIAL PRIMARY KEY,
    entity_type VARCHAR(32) NOT NULL,
    entity_id VARCHAR(64) NOT NULL,
    risk_type VARCHAR(64) NOT NULL,
    risk_score DOUBLE PRECISION NOT NULL,
    risk_tier VARCHAR(16) NOT NULL,
    top_factors_json TEXT,
    model_name VARCHAR(64) NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
