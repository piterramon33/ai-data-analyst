"""The evaluation questions and the SQL that defines each right answer.

Expected values are never typed in. Each case carries a reference query that is
run against data/sample when the evaluation starts, so the answers always match
the data on disk.

Each question spells out its definitions (which orders count, what revenue
means). Without that, a case would measure which reading of an ambiguous
question the model picked instead of whether its analysis was right.

Two kinds of case:
- "number": the reference query returns one value. `exact` marks counts.
- "rank": the reference query returns names ordered best first. The first row
  is the right answer and all rows are the candidates.
"""

from __future__ import annotations

from dataclasses import dataclass

# Revenue of an order line, used by most questions.
LINE = "oi.quantity * oi.unit_price * (1 - oi.discount)"
REVENUE_DEF = (
    "Revenue means quantity x unit_price x (1 - discount), summed over the order lines of "
    "completed orders, including lines that were later returned."
)
COMPLETED_LINES = "order_items oi JOIN orders o USING (order_id) WHERE o.status = 'completed'"
ORDER_VALUES = f"SELECT o.order_id, SUM({LINE}) AS value FROM {COMPLETED_LINES} GROUP BY o.order_id"


@dataclass(frozen=True)
class Case:
    id: str
    kind: str  # "number" or "rank"
    question: str
    sql: str
    exact: bool = False


CASES: list[Case] = [
    # -- counts ---------------------------------------------------------------
    Case(
        "completed_orders",
        "number",
        "How many orders have the status 'completed'?",
        "SELECT COUNT(*) FROM orders WHERE status = 'completed'",
        exact=True,
    ),
    Case(
        "signups_2024",
        "number",
        "How many customers have a signup date in calendar year 2024?",
        "SELECT COUNT(*) FROM customers WHERE year(signup_date) = 2024",
        exact=True,
    ),
    Case(
        "books_units",
        "number",
        "How many units of Books products were sold in completed orders? Add up the quantity "
        "of every order line, including lines that were later returned.",
        "SELECT SUM(oi.quantity) FROM order_items oi JOIN orders o USING (order_id) "
        "JOIN products p USING (product_id) WHERE o.status = 'completed' AND p.category = 'Books'",
        exact=True,
    ),
    Case(
        "frequent_customers",
        "number",
        "How many customers have placed more than 10 orders? Count orders of any status.",
        "SELECT COUNT(*) FROM (SELECT customer_id FROM orders GROUP BY customer_id HAVING COUNT(*) > 10)",
        exact=True,
    ),
    # -- money ----------------------------------------------------------------
    Case(
        "total_revenue",
        "number",
        f"What is the total revenue? {REVENUE_DEF}",
        f"SELECT SUM({LINE}) FROM {COMPLETED_LINES}",
    ),
    Case(
        "revenue_2025",
        "number",
        f"What was the revenue from orders placed in calendar year 2025? {REVENUE_DEF}",
        f"SELECT SUM({LINE}) FROM {COMPLETED_LINES} AND year(o.order_date) = 2025",
    ),
    Case(
        "revenue_dec_2025",
        "number",
        f"What was the revenue from orders placed in December 2025? {REVENUE_DEF}",
        f"SELECT SUM({LINE}) FROM {COMPLETED_LINES} AND o.order_date BETWEEN DATE '2025-12-01' AND DATE '2025-12-31'",
    ),
    Case(
        "average_order_value",
        "number",
        f"What is the average order value of completed orders, meaning revenue per completed order? {REVENUE_DEF}",
        f"SELECT AVG(value) FROM ({ORDER_VALUES})",
    ),
    Case(
        "median_order_value",
        "number",
        f"What is the median order value of completed orders, where an order's value is its revenue? {REVENUE_DEF}",
        f"SELECT MEDIAN(value) FROM ({ORDER_VALUES})",
    ),
    Case(
        "gold_order_value",
        "number",
        "What is the average order value of completed orders placed by Gold tier customers, "
        f"meaning revenue per completed order? {REVENUE_DEF}",
        f"SELECT AVG(value) FROM (SELECT o.order_id, SUM({LINE}) AS value FROM order_items oi "
        "JOIN orders o USING (order_id) JOIN customers c USING (customer_id) "
        "WHERE o.status = 'completed' AND c.loyalty_tier = 'Gold' GROUP BY o.order_id)",
    ),
    # -- percentages ----------------------------------------------------------
    Case(
        "cancelled_share",
        "number",
        "What percentage of all orders have the status 'cancelled'? Answer as a percentage.",
        "SELECT 100.0 * AVG(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) FROM orders",
    ),
    Case(
        "apparel_return_rate",
        "number",
        "Among the order lines of completed orders for Apparel products, what percentage were "
        "returned? Count order lines, not units, and answer as a percentage.",
        "SELECT 100.0 * AVG(oi.returned) FROM order_items oi JOIN orders o USING (order_id) "
        "JOIN products p USING (product_id) WHERE o.status = 'completed' AND p.category = 'Apparel'",
    ),
    Case(
        "gross_margin",
        "number",
        "What is the gross margin percentage on completed orders? Use (revenue - cost) / revenue, "
        f"where cost is quantity x the product's unit_cost. {REVENUE_DEF} Answer as a percentage.",
        f"SELECT 100.0 * (SUM({LINE}) - SUM(oi.quantity * p.unit_cost)) / SUM({LINE}) FROM order_items oi "
        "JOIN orders o USING (order_id) JOIN products p USING (product_id) WHERE o.status = 'completed'",
    ),
    Case(
        "revenue_growth",
        "number",
        "By what percentage did revenue grow from calendar year 2024 to calendar year 2025, "
        f"by order date? {REVENUE_DEF} Answer as a percentage.",
        f"SELECT 100.0 * (SUM(CASE WHEN year(o.order_date) = 2025 THEN {LINE} END) "
        f"/ SUM(CASE WHEN year(o.order_date) = 2024 THEN {LINE} END) - 1) FROM {COMPLETED_LINES}",
    ),
    Case(
        "social_share_2025",
        "number",
        "What percentage of the orders placed in calendar year 2025 came through the Social "
        "channel? Count orders of any status and answer as a percentage.",
        "SELECT 100.0 * AVG(CASE WHEN channel = 'Social' THEN 1 ELSE 0 END) FROM orders WHERE year(order_date) = 2025",
    ),
    Case(
        "weekend_revenue_share",
        "number",
        "What percentage of revenue came from orders placed on a Saturday or Sunday? "
        f"{REVENUE_DEF} Answer as a percentage.",
        f"SELECT 100.0 * SUM(CASE WHEN isodow(o.order_date) IN (6, 7) THEN {LINE} ELSE 0 END) / SUM({LINE}) "
        f"FROM {COMPLETED_LINES}",
    ),
    Case(
        "discounted_lines_share",
        "number",
        "What percentage of all order lines, across orders of any status, have a discount "
        "greater than zero? Answer as a percentage.",
        "SELECT 100.0 * AVG(CASE WHEN discount > 0 THEN 1 ELSE 0 END) FROM order_items",
    ),
    # -- rankings -------------------------------------------------------------
    Case(
        "top_category_by_revenue",
        "rank",
        f"Which product category generated the most revenue? {REVENUE_DEF}",
        f"SELECT p.category FROM order_items oi JOIN orders o USING (order_id) JOIN products p USING (product_id) "
        f"WHERE o.status = 'completed' GROUP BY 1 ORDER BY SUM({LINE}) DESC",
    ),
    Case(
        "lowest_category_by_revenue",
        "rank",
        f"Which product category generated the least revenue? {REVENUE_DEF}",
        f"SELECT p.category FROM order_items oi JOIN orders o USING (order_id) JOIN products p USING (product_id) "
        f"WHERE o.status = 'completed' GROUP BY 1 ORDER BY SUM({LINE})",
    ),
    Case(
        "highest_return_category",
        "rank",
        "Which product category has the highest return rate? Use the share of order lines "
        "that were returned, among the order lines of completed orders.",
        "SELECT p.category FROM order_items oi JOIN orders o USING (order_id) JOIN products p USING (product_id) "
        "WHERE o.status = 'completed' GROUP BY 1 ORDER BY AVG(oi.returned) DESC",
    ),
    Case(
        "top_region_by_revenue",
        "rank",
        f"Customers in which region generated the most revenue? {REVENUE_DEF}",
        f"SELECT c.region FROM order_items oi JOIN orders o USING (order_id) JOIN customers c USING (customer_id) "
        f"WHERE o.status = 'completed' GROUP BY 1 ORDER BY SUM({LINE}) DESC",
    ),
    Case(
        "top_channel_2025",
        "rank",
        "Through which order channel were the most orders placed in calendar year 2025? Count orders of any status.",
        "SELECT channel FROM orders WHERE year(order_date) = 2025 GROUP BY 1 ORDER BY COUNT(*) DESC",
    ),
    Case(
        "fastest_growing_channel",
        "rank",
        "Which order channel gained the most orders from calendar year 2024 to calendar year 2025, "
        "in absolute number of orders? Count orders of any status.",
        "SELECT channel FROM orders GROUP BY 1 ORDER BY "
        "SUM(CASE WHEN year(order_date) = 2025 THEN 1 ELSE 0 END) "
        "- SUM(CASE WHEN year(order_date) = 2024 THEN 1 ELSE 0 END) DESC",
    ),
    Case(
        "largest_loyalty_tier",
        "rank",
        "Which loyalty tier has the most customers?",
        "SELECT loyalty_tier FROM customers GROUP BY 1 ORDER BY COUNT(*) DESC",
    ),
    Case(
        "top_product_by_revenue",
        "rank",
        f"Which product, by product name, generated the most revenue? {REVENUE_DEF}",
        f"SELECT p.product_name FROM order_items oi JOIN orders o USING (order_id) JOIN products p USING (product_id) "
        f"WHERE o.status = 'completed' GROUP BY 1 ORDER BY SUM({LINE}) DESC",
    ),
]
