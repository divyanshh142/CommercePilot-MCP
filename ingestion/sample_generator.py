"""Deterministic synthetic e-commerce dataset generator for CommercePilot MVP."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import get_settings


PRODUCT_CATALOG = [
    # Stars: healthy gross & net margins
    ("PROD-001", "SKU-EL-101", "USB-C 10-in-1 Pro Hub", "Electronics", "VoltEdge", 59.99, 18.00, 1.40, 1.80, 0.08, 0.03, 185, 60, 1.003),
    ("PROD-002", "SKU-EL-102", "Noise-Cancel Studio Headphones", "Electronics", "AudioPeak", 149.00, 48.00, 2.50, 3.20, 0.11, 0.05, 95, 45, 1.004),
    ("PROD-003", "SKU-OF-201", "Aluminum Ergonomic Laptop Stand", "Office", "DeskCraft", 44.50, 12.50, 1.30, 1.60, 0.07, 0.02, 160, 50, 1.002),
    ("PROD-004", "SKU-HK-301", "Ceramic Pour-Over Coffee Set", "Home & Kitchen", "BrewHaus", 52.00, 15.00, 2.20, 2.40, 0.08, 0.04, 120, 40, 1.001),
    ("PROD-005", "SKU-FT-401", "Cork Alignment Yoga Mat", "Fitness", "ZenFlow", 68.00, 21.00, 2.00, 2.80, 0.09, 0.03, 110, 35, 1.002),
    ("PROD-006", "SKU-BC-501", "Vitamin C Barrier Serum 50ml", "Beauty & Care", "PureGlow", 38.00, 7.20, 0.90, 0.80, 0.10, 0.03, 210, 80, 1.003),
    ("PROD-007", "SKU-OF-202", "Mechanical Wireless Keyboard", "Office", "KeyForge", 119.00, 41.00, 2.10, 2.90, 0.09, 0.04, 80, 35, 1.002),
    ("PROD-008", "SKU-HK-302", "Insulated French Press 1L", "Home & Kitchen", "BrewHaus", 48.00, 15.50, 1.80, 2.10, 0.08, 0.03, 130, 45, 1.000),
    # Loss-making bestsellers ("revenue traps": high ad spend, returns, or subsidies)
    ("PROD-009", "SKU-EL-103", "FastFit Smart Watch X2", "Electronics", "PulseTech", 89.00, 44.00, 1.80, 2.50, 0.24, 0.22, 190, 75, 1.001),
    ("PROD-010", "SKU-FA-601", "Luxe Knit Running Shoes", "Fashion", "StrideLab", 79.00, 36.00, 2.20, 3.00, 0.22, 0.24, 175, 70, 1.000),
    ("PROD-011", "SKU-HK-303", "Portable Blender Mini USB", "Home & Kitchen", "BlendGo", 34.99, 17.50, 1.60, 2.20, 0.25, 0.19, 165, 65, 0.999),
    ("PROD-012", "SKU-FA-602", "Thermal Compression Jacket", "Fashion", "StrideLab", 64.00, 32.00, 1.90, 2.50, 0.20, 0.20, 115, 50, 0.998),
    # Mid-tier & reorder-urgent SKUs
    ("PROD-013", "SKU-EL-104", "MagSafe 3-in-1 Travel Charger", "Electronics", "VoltEdge", 54.00, 19.50, 1.20, 1.40, 0.12, 0.05, 150, 18, 1.005),
    ("PROD-014", "SKU-BC-502", "LED Red-Light Facial Wand", "Beauty & Care", "PureGlow", 92.00, 31.00, 1.70, 2.00, 0.16, 0.09, 75, 14, 1.004),
    ("PROD-015", "SKU-FT-402", "Adjustable Dumbbell Pair 24kg", "Fitness", "IronCore", 189.00, 79.00, 5.00, 12.00, 0.11, 0.06, 55, 12, 1.003),
    ("PROD-016", "SKU-OF-203", "Dual Monitor Gas-Spring Arm", "Office", "DeskCraft", 74.00, 27.00, 2.60, 4.20, 0.10, 0.04, 85, 22, 1.002),
    ("PROD-017", "SKU-HK-304", "Smart Kitchen Precision Scale", "Home & Kitchen", "BrewHaus", 29.99, 9.80, 1.00, 1.30, 0.11, 0.04, 145, 55, 1.001),
    ("PROD-018", "SKU-FA-603", "Merino Crew Everyday Socks 4pk", "Fashion", "WoolCraft", 32.00, 8.90, 0.80, 1.00, 0.06, 0.03, 200, 90, 1.002),
    ("PROD-019", "SKU-BC-503", "Peptide Overnight Recovery Mask", "Beauty & Care", "PureGlow", 46.00, 11.50, 1.00, 1.10, 0.13, 0.05, 105, 48, 1.001),
    ("PROD-020", "SKU-FT-403", "Resistance Fabric Booty Bands", "Fitness", "ZenFlow", 26.00, 6.80, 0.70, 0.90, 0.09, 0.04, 170, 65, 1.000),
]

CARRIERS = [
    ("SwiftShip", 0.05, 0.4),
    ("MetroExpress", 0.08, 0.8),
    ("PrimeAir", 0.06, 0.5),
    ("BudgetPost", 0.34, 3.6),  # Intentional logistics bottleneck
]

STATES = ["CA", "TX", "NY", "FL", "WA", "IL", "GA", "AZ"]


def generate_sample_dataset(
    output_dir: Path | None = None,
    num_days: int = 120,
    seed: int = 42,
) -> dict[str, Path]:
    """Generate realistic e-commerce CSV files in `data/sample/`."""
    settings = get_settings()
    target_dir = Path(output_dir) if output_dir else settings.sample_data_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    end_date = datetime(2026, 12, 1, 23, 0, 0)
    start_date = end_date - timedelta(days=num_days - 1)

    # 1. Products & Product Costs & Inventory
    product_rows = []
    cost_rows = []
    inventory_rows = []
    for (
        pid,
        sku,
        name,
        cat,
        brand,
        price,
        cogs,
        pkg,
        in_freight,
        _ad_ratio,
        _ret_prob,
        _daily_base,
        stock,
        _trend,
    ) in PRODUCT_CATALOG:
        product_rows.append(
            {
                "product_id": pid,
                "sku": sku,
                "product_name": name,
                "category": cat,
                "brand": brand,
                "list_price": price,
                "weight_g": round(float(rng.uniform(180, 2400)), 1),
                "length_cm": round(float(rng.uniform(12, 42)), 1),
                "height_cm": round(float(rng.uniform(4, 24)), 1),
                "width_cm": round(float(rng.uniform(10, 32)), 1),
                "created_at": (start_date - timedelta(days=60)).isoformat(),
            }
        )
        cost_rows.append(
            {
                "product_id": pid,
                "cogs_unit": cogs,
                "packaging_cost_unit": pkg,
                "inbound_freight_unit": in_freight,
                "supplier_name": f"{brand} Manufacturing",
                "lead_time_days": int(rng.choice([7, 10, 14, 21])),
                "effective_from": (start_date - timedelta(days=60)).isoformat(),
            }
        )
        inventory_rows.append(
            {
                "product_id": pid,
                "stock_on_hand": stock,
                "reserved_stock": int(rng.integers(2, 10)),
                "reorder_point": max(20, int(_daily_base * 0.14)),
                "safety_stock": max(10, int(_daily_base * 0.07)),
                "reorder_qty": max(50, int(_daily_base * 0.45)),
                "warehouse_location": "WH-WEST-01",
                "updated_at": end_date.isoformat(),
            }
        )

    # 2. Customers
    num_customers = 900
    customer_rows = []
    for i in range(1, num_customers + 1):
        state = str(rng.choice(STATES, p=[0.22, 0.16, 0.15, 0.14, 0.10, 0.09, 0.07, 0.07]))
        customer_rows.append(
            {
                "customer_id": f"CUST-{i:04d}",
                "customer_unique_id": f"UNIQ-{i:04d}",
                "city": f"City-{state}-{(i % 7) + 1}",
                "state": state,
                "zip_code_prefix": f"{10000 + (i * 37) % 89999}",
                "segment": str(rng.choice(["returning", "new", "vip"], p=[0.42, 0.45, 0.13])),
                "created_at": (start_date - timedelta(days=int(rng.integers(1, 90)))).isoformat(),
            }
        )

    # 3. Orders, Order Items, Payments, Deliveries, Operating Expenses, Returns
    order_rows = []
    item_rows = []
    payment_rows = []
    delivery_rows = []
    opex_rows = []
    return_rows = []

    order_counter = 1
    return_counter = 1

    catalog_lookup = {row[0]: row for row in PRODUCT_CATALOG}
    # Daily order generation across num_days
    for day_idx in range(num_days):
        cur_day = start_date + timedelta(days=day_idx)
        weekday_mult = 1.18 if cur_day.weekday() in (4, 5, 6) else 0.94

        for (
            pid,
            _sku,
            _name,
            cat,
            _brand,
            price,
            _cogs,
            _pkg,
            _in_freight,
            ad_ratio,
            ret_prob,
            daily_base,
            _stock,
            trend,
        ) in PRODUCT_CATALOG:
            # Convert 120-day demand scale into ~0.6 - 2.2 orders/day per SKU
            expected_orders = (daily_base / 115.0) * weekday_mult * (trend ** day_idx)
            n_orders = int(rng.poisson(expected_orders))
            for _ in range(n_orders):
                oid = f"ORD-{order_counter:06d}"
                order_counter += 1

                cust = customer_rows[int(rng.integers(0, len(customer_rows)))]
                order_ts = cur_day.replace(
                    hour=int(rng.integers(7, 23)),
                    minute=int(rng.integers(0, 60)),
                    second=int(rng.integers(0, 60)),
                )
                qty = int(rng.choice([1, 1, 1, 2, 3], p=[0.74, 0.10, 0.06, 0.07, 0.03]))
                discount = round(price * qty * float(rng.choice([0.0, 0.0, 0.05, 0.10])), 2)
                freight_charged = round(float(rng.choice([0.0, 4.99, 7.99])), 2)
                gross_line = round(price * qty - discount, 2)
                total_paid = round(gross_line + freight_charged, 2)

                # Carrier selection (BudgetPost often used for bulky/promo orders or far states)
                if pid in ("PROD-009", "PROD-010", "PROD-011", "PROD-015"):
                    carrier_idx = int(rng.choice([0, 1, 2, 3], p=[0.20, 0.20, 0.15, 0.45]))
                else:
                    carrier_idx = int(rng.choice([0, 1, 2, 3], p=[0.35, 0.25, 0.25, 0.15]))
                carrier_name, base_late_prob, avg_delay = CARRIERS[carrier_idx]
                route_penalty = 0.18 if cust["state"] in ("FL", "WA", "AZ") and carrier_name == "BudgetPost" else 0.0
                is_late = bool(rng.random() < min(0.85, base_late_prob + route_penalty))

                est_days = int(rng.integers(3, 7))
                est_delivery = order_ts + timedelta(days=est_days)
                if is_late:
                    delay_days = max(1, int(rng.poisson(avg_delay) + 1))
                    delivered_at = est_delivery + timedelta(days=delay_days)
                    delivery_status = "delivered_late"
                    review_score = float(rng.choice([1.0, 2.0, 3.0, 4.0], p=[0.35, 0.32, 0.23, 0.10]))
                else:
                    early_shift = int(rng.integers(0, 2))
                    delivered_at = est_delivery - timedelta(days=early_shift)
                    delivery_status = "delivered_on_time"
                    review_score = float(rng.choice([3.0, 4.0, 5.0], p=[0.08, 0.28, 0.64]))

                order_rows.append(
                    {
                        "order_id": oid,
                        "customer_id": cust["customer_id"],
                        "order_status": "delivered",
                        "order_purchase_timestamp": order_ts.isoformat(),
                        "order_approved_at": (order_ts + timedelta(minutes=18)).isoformat(),
                        "channel": str(rng.choice(["shopify", "amazon", "direct"], p=[0.50, 0.30, 0.20])),
                        "currency": "USD",
                    }
                )
                item_rows.append(
                    {
                        "order_id": oid,
                        "order_item_id": 1,
                        "product_id": pid,
                        "seller_id": "SELLER-MAIN",
                        "quantity": qty,
                        "unit_price": price,
                        "freight_value": freight_charged,
                        "discount_amount": discount,
                    }
                )
                pay_type = str(rng.choice(["credit_card", "debit_card", "wallet", "bnpl"], p=[0.58, 0.18, 0.16, 0.08]))
                gateway_fee = round(total_paid * (0.032 if pay_type == "bnpl" else 0.026) + 0.30, 2)
                payment_rows.append(
                    {
                        "order_id": oid,
                        "payment_sequential": 1,
                        "payment_type": pay_type,
                        "payment_installments": 3 if pay_type == "bnpl" else 1,
                        "payment_value": total_paid,
                        "gateway_fee": gateway_fee,
                    }
                )
                delivery_rows.append(
                    {
                        "order_id": oid,
                        "carrier_name": carrier_name,
                        "origin_state": "NV",
                        "destination_state": cust["state"],
                        "dispatched_at": (order_ts + timedelta(hours=14)).isoformat(),
                        "estimated_delivery_date": est_delivery.isoformat(),
                        "delivered_at": delivered_at.isoformat(),
                        "delivery_status": delivery_status,
                        "review_score": review_score,
                    }
                )

                # Operating expenses per order
                platform_fee = round(gross_line * 0.08, 2)
                ad_spend = round(gross_line * ad_ratio * float(rng.uniform(0.85, 1.25)), 2)
                actual_ship_cost = round(float(rng.uniform(5.5, 11.5)) + (3.5 if pid == "PROD-015" else 0.0), 2)
                shipping_subsidy = round(max(0.0, actual_ship_cost - freight_charged), 2)
                fulfillment_fee = round(1.85 + 0.45 * qty, 2)
                allocated_overhead = round(gross_line * 0.05, 2)

                opex_rows.append(
                    {
                        "order_id": oid,
                        "product_id": pid,
                        "expense_date": order_ts.isoformat(),
                        "platform_fee": platform_fee,
                        "payment_processing_fee": gateway_fee,
                        "ad_spend": ad_spend,
                        "fulfillment_fee": fulfillment_fee,
                        "shipping_subsidy": shipping_subsidy,
                        "allocated_overhead": allocated_overhead,
                    }
                )

                # Return event (higher probability if late or high-risk product)
                effective_ret_prob = ret_prob + (0.09 if is_late else 0.0)
                if rng.random() < effective_ret_prob:
                    reason = (
                        "size_or_fit_issue"
                        if cat == "Fashion"
                        else ("late_delivery" if is_late and rng.random() < 0.45 else str(rng.choice(["defective_item", "not_as_described", "changed_mind"])))
                    )
                    resellable = reason not in ("defective_item",)
                    return_rows.append(
                        {
                            "return_id": f"RET-{return_counter:05d}",
                            "order_id": oid,
                            "product_id": pid,
                            "return_date": (delivered_at + timedelta(days=int(rng.integers(2, 14)))).isoformat(),
                            "quantity_returned": qty,
                            "return_reason": reason,
                            "refund_amount": round(gross_line, 2),
                            "restocking_cost": round(3.50 + (0.0 if resellable else catalog_lookup[pid][6] * 0.5), 2),
                            "is_resellable": resellable,
                            "return_status": "completed",
                        }
                    )
                    return_counter += 1

    datasets = {
        "products": pd.DataFrame(product_rows),
        "customers": pd.DataFrame(customer_rows),
        "orders": pd.DataFrame(order_rows),
        "order_items": pd.DataFrame(item_rows),
        "payments": pd.DataFrame(payment_rows),
        "deliveries": pd.DataFrame(delivery_rows),
        "product_costs": pd.DataFrame(cost_rows),
        "operating_expenses": pd.DataFrame(opex_rows),
        "returns": pd.DataFrame(return_rows),
        "inventory": pd.DataFrame(inventory_rows),
    }

    written: dict[str, Path] = {}
    for name, df in datasets.items():
        path = target_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        written[name] = path

    return written
