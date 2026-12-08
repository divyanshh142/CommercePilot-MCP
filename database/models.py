"""SQLAlchemy 2.0 ORM models for CommercePilot."""

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for all CommercePilot database models."""


class Product(Base):
    __tablename__ = "products"

    product_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sku: Mapped[Optional[str]] = mapped_column(String(64), index=True)
    product_name: Mapped[str] = mapped_column(String(255))
    category: Mapped[str] = mapped_column(String(128), index=True)
    brand: Mapped[Optional[str]] = mapped_column(String(128))
    list_price: Mapped[float] = mapped_column(Float, default=0.0)
    weight_g: Mapped[Optional[float]] = mapped_column(Float)
    length_cm: Mapped[Optional[float]] = mapped_column(Float)
    height_cm: Mapped[Optional[float]] = mapped_column(Float)
    width_cm: Mapped[Optional[float]] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Customer(Base):
    __tablename__ = "customers"

    customer_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_unique_id: Mapped[Optional[str]] = mapped_column(String(64), index=True)
    city: Mapped[Optional[str]] = mapped_column(String(128))
    state: Mapped[Optional[str]] = mapped_column(String(32), index=True)
    zip_code_prefix: Mapped[Optional[str]] = mapped_column(String(16))
    segment: Mapped[Optional[str]] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Order(Base):
    __tablename__ = "orders"

    order_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("customers.customer_id"), index=True
    )
    order_status: Mapped[str] = mapped_column(String(32), index=True)
    order_purchase_timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    order_approved_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    channel: Mapped[str] = mapped_column(String(64), default="storefront")
    currency: Mapped[str] = mapped_column(String(8), default="USD")


class OrderItem(Base):
    __tablename__ = "order_items"
    __table_args__ = (
        Index("ix_order_items_order_product", "order_id", "product_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("orders.order_id"), index=True
    )
    order_item_id: Mapped[int] = mapped_column(Integer, default=1)
    product_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("products.product_id"), index=True
    )
    seller_id: Mapped[Optional[str]] = mapped_column(String(64), index=True)
    quantity: Mapped[int] = mapped_column(Integer, default=1)
    unit_price: Mapped[float] = mapped_column(Float, default=0.0)
    freight_value: Mapped[float] = mapped_column(Float, default=0.0)
    discount_amount: Mapped[float] = mapped_column(Float, default=0.0)


class Payment(Base):
    __tablename__ = "payments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("orders.order_id"), index=True
    )
    payment_sequential: Mapped[int] = mapped_column(Integer, default=1)
    payment_type: Mapped[str] = mapped_column(String(64))
    payment_installments: Mapped[int] = mapped_column(Integer, default=1)
    payment_value: Mapped[float] = mapped_column(Float, default=0.0)
    gateway_fee: Mapped[float] = mapped_column(Float, default=0.0)


class Delivery(Base):
    __tablename__ = "deliveries"

    order_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("orders.order_id"), primary_key=True
    )
    carrier_name: Mapped[str] = mapped_column(String(128), index=True)
    origin_state: Mapped[Optional[str]] = mapped_column(String(32))
    destination_state: Mapped[Optional[str]] = mapped_column(String(32), index=True)
    dispatched_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    estimated_delivery_date: Mapped[Optional[datetime]] = mapped_column(DateTime)
    delivered_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    delivery_status: Mapped[str] = mapped_column(String(32), index=True)
    review_score: Mapped[Optional[float]] = mapped_column(Float)


class ProductCost(Base):
    __tablename__ = "product_costs"

    product_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("products.product_id"), primary_key=True
    )
    cogs_unit: Mapped[float] = mapped_column(Float)
    packaging_cost_unit: Mapped[float] = mapped_column(Float, default=0.0)
    inbound_freight_unit: Mapped[float] = mapped_column(Float, default=0.0)
    supplier_name: Mapped[Optional[str]] = mapped_column(String(128))
    lead_time_days: Mapped[int] = mapped_column(Integer, default=14)
    effective_from: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class OperatingExpense(Base):
    __tablename__ = "operating_expenses"
    __table_args__ = (
        Index("ix_opex_order_product", "order_id", "product_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    order_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("orders.order_id"), index=True
    )
    product_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("products.product_id"), index=True
    )
    expense_date: Mapped[Optional[datetime]] = mapped_column(DateTime, index=True)
    platform_fee: Mapped[float] = mapped_column(Float, default=0.0)
    payment_processing_fee: Mapped[float] = mapped_column(Float, default=0.0)
    ad_spend: Mapped[float] = mapped_column(Float, default=0.0)
    fulfillment_fee: Mapped[float] = mapped_column(Float, default=0.0)
    shipping_subsidy: Mapped[float] = mapped_column(Float, default=0.0)
    allocated_overhead: Mapped[float] = mapped_column(Float, default=0.0)


class ReturnRecord(Base):
    __tablename__ = "returns"
    __table_args__ = (
        Index("ix_returns_order_product", "order_id", "product_id"),
    )

    return_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    order_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("orders.order_id"), index=True
    )
    product_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("products.product_id"), index=True
    )
    return_date: Mapped[datetime] = mapped_column(DateTime, index=True)
    quantity_returned: Mapped[int] = mapped_column(Integer, default=1)
    return_reason: Mapped[str] = mapped_column(String(128))
    refund_amount: Mapped[float] = mapped_column(Float, default=0.0)
    restocking_cost: Mapped[float] = mapped_column(Float, default=0.0)
    is_resellable: Mapped[bool] = mapped_column(Boolean, default=True)
    return_status: Mapped[str] = mapped_column(String(32), default="completed")


class Inventory(Base):
    __tablename__ = "inventory"

    product_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("products.product_id"), primary_key=True
    )
    stock_on_hand: Mapped[int] = mapped_column(Integer, default=0)
    reserved_stock: Mapped[int] = mapped_column(Integer, default=0)
    reorder_point: Mapped[int] = mapped_column(Integer, default=20)
    safety_stock: Mapped[int] = mapped_column(Integer, default=10)
    reorder_qty: Mapped[int] = mapped_column(Integer, default=50)
    warehouse_location: Mapped[Optional[str]] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class DemandForecast(Base):
    __tablename__ = "demand_forecasts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("products.product_id"), index=True
    )
    forecast_date: Mapped[datetime] = mapped_column(DateTime, index=True)
    horizon_days: Mapped[int] = mapped_column(Integer)
    predicted_units: Mapped[float] = mapped_column(Float)
    lower_bound: Mapped[float] = mapped_column(Float)
    upper_bound: Mapped[float] = mapped_column(Float)
    model_name: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class RiskPrediction(Base):
    __tablename__ = "risk_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entity_type: Mapped[str] = mapped_column(String(32), index=True)
    entity_id: Mapped[str] = mapped_column(String(64), index=True)
    risk_type: Mapped[str] = mapped_column(String(64), index=True)
    risk_score: Mapped[float] = mapped_column(Float)
    risk_tier: Mapped[str] = mapped_column(String(16))
    top_factors_json: Mapped[Optional[str]] = mapped_column(Text)
    model_name: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


def init_db(engine: Engine) -> None:
    """Create all tables if they do not exist."""
    Base.metadata.create_all(bind=engine)
