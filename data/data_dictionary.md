# E-Commerce Orders Data Dictionary

**File:** `data/ecommerce_orders.csv`  
**Rows:** 2,400  
**Columns:** 17  
**Granularity:** One unique order per unique customer (strictly independent cross-sectional sample)  
**Date Range:** 2025-07-01 to 2026-06-30  
**Origin:** Synthetic dataset generated reproducibly via `src/data_generator.py` (`seed=42`)

| Column | Type | Unit / Values | Description |
| :--- | :--- | :--- | :--- |
| `order_id` | string | `ORD-100001`..`ORD-102400` | Unique order identifier |
| `customer_id` | string | `CUST-######` | Unique customer identifier (1 sampled order per customer) |
| `order_date` | date | `YYYY-MM-DD` | Order placement date (FY 2025-07-01 to 2026-06-30) |
| `region` | categorical | North, South, East, West | Shipping region (true-null factor for order value) |
| `category` | categorical | Electronics, Home & Kitchen, Apparel, Books & Media | Primary merchandise category (600 orders each) |
| `membership_tier` | categorical | Prime, Standard | Customer membership status at purchase (1,200 orders each) |
| `device_type` | categorical | Mobile, Desktop, Tablet | Checkout device |
| `acquisition_channel` | categorical | Organic, Email, Paid Search, Social | Session attribution channel |
| `payment_method` | categorical | Credit Card, Debit Card, Digital Wallet, BNPL | Tender type used at checkout |
| `units_purchased` | integer | >= 1 | Item quantity in order |
| `discount_pct` | integer | 0, 5, 10, 15, 20, 25 (%) | Promotional discount percentage applied |
| `shipping_cost` | float | USD | Shipping fee charged (`$0` Prime standard; free Standard >= `$75`) |
| `order_value` | float | USD (`>= $5.00`) | Gross order merchandise value (log-normal right-skewed) |
| `delivery_days` | float | days | Elapsed order-to-doorstep fulfillment time (right-skewed) |
| `gross_margin_usd` | float | USD | Estimated gross margin after discount adjustments |
| `customer_satisfaction` | float | 1.0 to 5.0 | Post-delivery CSAT score (bounded, ceiling-skewed) |
| `is_returned` | integer | 0 or 1 | Return indicator (`1` = returned) |

## Design Note on Observational Limits

This dataset simulates an **observational cross-section** of orders. Because `membership_tier` is self-selected rather than randomly assigned in real marketplaces, statistical differences between Prime and Standard quantify **associations**, not causal treatment effects.
