"""Generate the synthetic e-commerce dataset in data/sample/.

Everything here is invented. The data has a few patterns built in so the agent
has something to find: a seasonal peak, a growing channel, a category with a
high return rate, and a loyalty tier that spends more.

    uv run python scripts/make_sample_data.py
"""

import csv
import random
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "sample"
START, END = date(2024, 1, 1), date(2025, 12, 31)
random.seed(42)

REGIONS = ["North", "South", "East", "West", "Central"]
CHANNELS = ["Organic", "Paid Search", "Social", "Email", "Referral"]
TIERS = [("Bronze", 0.60, 1.0), ("Silver", 0.28, 1.4), ("Gold", 0.12, 2.1)]
CATEGORIES = {  # name: (price range, return rate)
    "Electronics": ((40, 900), 0.06),
    "Home & Kitchen": ((12, 240), 0.04),
    "Apparel": ((15, 160), 0.19),
    "Sports": ((10, 320), 0.05),
    "Beauty": ((6, 90), 0.03),
    "Books": ((5, 45), 0.01),
}
ADJECTIVES = ["Classic", "Pro", "Eco", "Compact", "Premium", "Essential", "Smart", "Ultra"]
NOUNS = {
    "Electronics": ["Headphones", "Speaker", "Monitor", "Keyboard", "Webcam", "Charger", "Tablet"],
    "Home & Kitchen": ["Blender", "Kettle", "Cookware Set", "Lamp", "Storage Box", "Toaster"],
    "Apparel": ["Jacket", "Sneakers", "T-Shirt", "Jeans", "Hoodie", "Backpack"],
    "Sports": ["Yoga Mat", "Dumbbells", "Tent", "Water Bottle", "Bike Helmet", "Running Belt"],
    "Beauty": ["Moisturizer", "Shampoo", "Sunscreen", "Lip Balm", "Face Wash"],
    "Books": ["Cookbook", "Novel", "Travel Guide", "Biography", "Notebook"],
}


def write(name: str, header: list[str], rows: list[list]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"{name}: {len(rows):,} rows")


def weighted(options: list[tuple]) -> tuple:
    return random.choices(options, weights=[o[1] for o in options])[0]


def main() -> None:
    days = (END - START).days

    # customers
    customers = []
    for cid in range(1, 801):
        tier = weighted(TIERS)
        signup = START - timedelta(days=random.randint(0, 400)) + timedelta(days=random.randint(0, days))
        customers.append([cid, min(signup, END), random.choice(REGIONS), random.choice(CHANNELS), tier[0]])
    write("customers.csv", ["customer_id", "signup_date", "region", "acquisition_channel", "loyalty_tier"], customers)
    tier_boost = {t[0]: t[2] for t in TIERS}

    # products
    products, pid = [], 1
    for category, ((low, high), _) in CATEGORIES.items():
        for noun in NOUNS[category]:
            price = round(random.uniform(low, high), 2)
            cost = round(price * random.uniform(0.45, 0.75), 2)
            products.append([pid, f"{random.choice(ADJECTIVES)} {noun}", category, price, cost])
            pid += 1
    write("products.csv", ["product_id", "product_name", "category", "unit_price", "unit_cost"], products)

    # orders + order items
    orders, items, oid, iid = [], [], 1, 1
    for offset in range(days + 1):
        day = START + timedelta(days=offset)
        volume = 9 * (1 + 0.35 * offset / days)  # steady growth
        if day.month in (11, 12):
            volume *= 1.7  # holiday peak
        if day.weekday() >= 5:
            volume *= 1.15
        for _ in range(max(0, int(random.gauss(volume, 2.5)))):
            customer = random.choice(customers)
            if customer[1] > day:
                continue
            # Social grows as a share of orders over time.
            channel = "Social" if random.random() < 0.08 + 0.18 * offset / days else random.choice(CHANNELS)
            status = random.choices(["completed", "cancelled", "pending"], weights=[92, 6, 2])[0]
            orders.append([oid, customer[0], day, channel, status])
            n_lines = 1 + int(random.expovariate(1.1) * tier_boost[customer[4]] * 0.8)
            for product in random.sample(products, min(n_lines, 6)):
                qty = random.choices([1, 2, 3, 4], weights=[62, 24, 9, 5])[0]
                discount = random.choices([0, 0.05, 0.10, 0.20], weights=[60, 18, 15, 7])[0]
                returned = int(status == "completed" and random.random() < CATEGORIES[product[2]][1])
                items.append([iid, oid, product[0], qty, product[3], discount, returned])
                iid += 1
            oid += 1
    write("orders.csv", ["order_id", "customer_id", "order_date", "channel", "status"], orders)
    write(
        "order_items.csv",
        ["order_item_id", "order_id", "product_id", "quantity", "unit_price", "discount", "returned"],
        items,
    )


if __name__ == "__main__":
    main()
