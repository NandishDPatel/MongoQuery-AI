"""Import the Olist Brazilian E-Commerce dataset into MongoDB as document-shaped collections.

The CSVs are in data/olist/raw/ (from https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce,
CC BY-NC-SA 4.0). Run:

    python scripts/import_olist.py              # into the "Olist" database
    python scripts/import_olist.py --db Shop    # another database name
    python scripts/import_olist.py --dry-run    # build and report, don't write

The 9 relational CSVs become 7 collections. Each order embeds its items, payments
and review; summary fields (totals, delivery days, average scores) are precomputed
so questions can be answered with a simple find(). Existing collections with the
same names in the target database are replaced.
"""

import argparse
import csv
import time
from collections import defaultdict
from datetime import datetime
from statistics import mean

from mongoquery.config import DATA_DIR, get_settings
from mongoquery.db import create_client

RAW_DIR = DATA_DIR / "olist" / "raw"
BATCH = 5000


# ---------- reading helpers ----------

def read_csv(name: str):
    with open(RAW_DIR / name, newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def to_date(value: str):
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S") if value else None


def to_float(value: str):
    return float(value) if value not in ("", None) else None


def to_int(value: str):
    return int(float(value)) if value not in ("", None) else None


def text(value: str):
    value = (value or "").strip()
    return value or None


def location(zip_prefix: str, city: str, state: str):
    return {"zip_code_prefix": zip_prefix, "city": city, "state": state}


def avg(values, digits=2):
    values = [v for v in values if v is not None]
    return round(mean(values), digits) if values else None


# ---------- build collections ----------

def build():
    categories_en = {r["product_category_name"]: r["product_category_name_english"]
                     for r in read_csv("product_category_name_translation.csv")}
    # Two categories used by products are missing from Olist's translation file.
    categories_en.setdefault("pc_gamer", "pc_gamer")
    categories_en.setdefault("portateis_cozinha_e_preparadores_de_alimentos", "kitchen_portables_and_food_preparers")

    def english(category_pt):
        if not category_pt:
            return None
        return categories_en.get(category_pt, category_pt)

    customers_raw = {r["customer_id"]: r for r in read_csv("olist_customers_dataset.csv")}
    sellers_raw = {r["seller_id"]: r for r in read_csv("olist_sellers_dataset.csv")}
    products_raw = {r["product_id"]: r for r in read_csv("olist_products_dataset.csv")}

    items_by_order = defaultdict(list)
    for r in read_csv("olist_order_items_dataset.csv"):
        product = products_raw.get(r["product_id"], {})
        seller = sellers_raw.get(r["seller_id"], {})
        items_by_order[r["order_id"]].append({
            "item_number": int(r["order_item_id"]),
            "product_id": r["product_id"],
            "category": english(product.get("product_category_name")),
            "seller_id": r["seller_id"],
            "seller_city": seller.get("seller_city"),
            "seller_state": seller.get("seller_state"),
            "shipping_limit_date": to_date(r["shipping_limit_date"]),
            "price": to_float(r["price"]),
            "freight_value": to_float(r["freight_value"]),
        })

    payments_by_order = defaultdict(list)
    for r in read_csv("olist_order_payments_dataset.csv"):
        payments_by_order[r["order_id"]].append({
            "sequence": int(r["payment_sequential"]),
            "type": r["payment_type"],
            "installments": int(r["payment_installments"]),
            "value": to_float(r["payment_value"]),
        })

    # A few orders have more than one review: keep the most recent one.
    review_by_order = {}
    for r in read_csv("olist_order_reviews_dataset.csv"):
        review = {
            "review_id": r["review_id"],
            "score": int(r["review_score"]),
            "title": text(r["review_comment_title"]),
            "comment": text(r["review_comment_message"]),
            "created_at": to_date(r["review_creation_date"]),
            "answered_at": to_date(r["review_answer_timestamp"]),
        }
        current = review_by_order.get(r["order_id"])
        if current is None or review["created_at"] > current["created_at"]:
            review_by_order[r["order_id"]] = review

    # ----- orders -----
    orders = []
    for r in read_csv("olist_orders_dataset.csv"):
        oid = r["order_id"]
        customer = customers_raw[r["customer_id"]]
        items = sorted(items_by_order.get(oid, []), key=lambda i: i["item_number"])
        payments = sorted(payments_by_order.get(oid, []), key=lambda p: p["sequence"])
        purchased = to_date(r["order_purchase_timestamp"])
        delivered = to_date(r["order_delivered_customer_date"])
        estimated = to_date(r["order_estimated_delivery_date"])
        orders.append({
            "order_id": oid,
            "customer_id": r["customer_id"],
            "customer_unique_id": customer["customer_unique_id"],
            "customer": location(customer["customer_zip_code_prefix"], customer["customer_city"],
                                 customer["customer_state"]),
            "status": r["order_status"],
            "purchased_at": purchased,
            "approved_at": to_date(r["order_approved_at"]),
            "delivered_to_carrier_at": to_date(r["order_delivered_carrier_date"]),
            "delivered_at": delivered,
            "estimated_delivery_at": estimated,
            "delivery_days": round((delivered - purchased).total_seconds() / 86400, 1) if delivered else None,
            "is_late": (delivered.date() > estimated.date()) if delivered and estimated else None,
            "item_count": len(items),
            "categories": sorted({i["category"] for i in items if i["category"]}),
            "items_total": round(sum(i["price"] for i in items), 2),
            "freight_total": round(sum(i["freight_value"] for i in items), 2),
            "payment_total": round(sum(p["value"] for p in payments), 2),
            "payment_types": sorted({p["type"] for p in payments}),
            "items": items,
            "payments": payments,
            "review": review_by_order.get(oid),
        })
    order_by_id = {o["order_id"]: o for o in orders}

    # ----- reviews (one per order, with order context for review-centric questions) -----
    reviews = []
    for oid, review in review_by_order.items():
        order = order_by_id.get(oid)
        if order is None:
            continue
        reviews.append({
            **review,
            "order_id": oid,
            "order_status": order["status"],
            "customer_state": order["customer"]["state"],
            "categories": order["categories"],
            "seller_ids": sorted({i["seller_id"] for i in order["items"]}),
            "is_late": order["is_late"],
        })

    # ----- customers (one per real person: customer_unique_id) -----
    orders_by_person = defaultdict(list)
    for o in orders:
        orders_by_person[o["customer_unique_id"]].append(o)
    customers = []
    for person, person_orders in orders_by_person.items():
        person_orders.sort(key=lambda o: o["purchased_at"])
        latest = person_orders[-1]
        customers.append({
            "customer_unique_id": person,
            "location": latest["customer"],
            "order_count": len(person_orders),
            "total_spent": round(sum(o["payment_total"] for o in person_orders), 2),
            "first_order_at": person_orders[0]["purchased_at"],
            "last_order_at": latest["purchased_at"],
            "average_review_score": avg(o["review"]["score"] for o in person_orders if o["review"]),
        })

    # ----- products and sellers: per-item stats -----
    product_prices, product_scores = defaultdict(list), defaultdict(list)
    seller_items, seller_revenue, seller_scores = defaultdict(int), defaultdict(float), defaultdict(list)
    seller_products, seller_orders = defaultdict(set), defaultdict(set)
    for o in orders:
        score = o["review"]["score"] if o["review"] else None
        for i in o["items"]:
            product_prices[i["product_id"]].append(i["price"])
            product_scores[i["product_id"]].append(score)
            seller_items[i["seller_id"]] += 1
            seller_revenue[i["seller_id"]] += i["price"]
            seller_products[i["seller_id"]].add(i["product_id"])
            if o["order_id"] not in seller_orders[i["seller_id"]]:
                seller_orders[i["seller_id"]].add(o["order_id"])
                seller_scores[i["seller_id"]].append(score)

    products = []
    for pid, r in products_raw.items():
        products.append({
            "product_id": pid,
            "category": english(r["product_category_name"]),
            "category_pt": text(r["product_category_name"]),
            "name_length": to_int(r["product_name_lenght"]),
            "description_length": to_int(r["product_description_lenght"]),
            "photos_count": to_int(r["product_photos_qty"]),
            "weight_g": to_int(r["product_weight_g"]),
            "dimensions_cm": {
                "length": to_int(r["product_length_cm"]),
                "height": to_int(r["product_height_cm"]),
                "width": to_int(r["product_width_cm"]),
            },
            "times_sold": len(product_prices[pid]),
            "average_price": avg(product_prices[pid]),
            "average_review_score": avg(product_scores[pid]),
        })

    sellers = []
    for sid, r in sellers_raw.items():
        sellers.append({
            "seller_id": sid,
            "location": location(r["seller_zip_code_prefix"], r["seller_city"], r["seller_state"]),
            "items_sold": seller_items[sid],
            "orders_count": len(seller_orders[sid]),
            "products_count": len(seller_products[sid]),
            "revenue": round(seller_revenue[sid], 2),
            "average_review_score": avg(seller_scores[sid]),
        })

    # ----- categories -----
    products_per_category = defaultdict(int)
    for p in products:
        products_per_category[p["category_pt"]] += 1
    categories = [
        {"name": en, "name_pt": pt, "product_count": products_per_category[pt]}
        for pt, en in sorted(categories_en.items(), key=lambda kv: kv[1])
    ]

    # ----- geolocation: ~1M rows (many per postcode) -> one averaged point per postcode -----
    points = defaultdict(list)
    for r in read_csv("olist_geolocation_dataset.csv"):
        points[r["geolocation_zip_code_prefix"]].append(r)
    geolocation = []
    for zip_prefix, rows in points.items():
        lat = mean(float(r["geolocation_lat"]) for r in rows)
        lng = mean(float(r["geolocation_lng"]) for r in rows)
        geolocation.append({
            "zip_code_prefix": zip_prefix,
            "city": rows[0]["geolocation_city"],
            "state": rows[0]["geolocation_state"],
            "location": {"type": "Point", "coordinates": [round(lng, 6), round(lat, 6)]},
        })

    return {
        "orders": (orders, ["order_id", "customer_unique_id", "purchased_at", "status"]),
        "customers": (customers, ["customer_unique_id"]),
        "products": (products, ["product_id", "category"]),
        "sellers": (sellers, ["seller_id"]),
        "reviews": (reviews, ["review_id", "order_id", "score"]),
        "categories": (categories, ["name"]),
        "geolocation": (geolocation, ["zip_code_prefix"]),
    }


# ---------- write ----------

UNIQUE_KEYS = {"order_id", "customer_unique_id", "product_id", "seller_id", "name", "zip_code_prefix"}


def write(db, collections):
    for name, (docs, index_fields) in collections.items():
        started = time.perf_counter()
        db.drop_collection(name)
        for start in range(0, len(docs), BATCH):
            db[name].insert_many(docs[start:start + BATCH], ordered=False)
        for i, field in enumerate(index_fields):
            # The first field is the collection's own ID: unique. Others are lookup indexes.
            db[name].create_index(field, unique=(i == 0 and field in UNIQUE_KEYS))
        if name == "geolocation":
            db[name].create_index([("location", "2dsphere")])
        print(f"  {name:12} {len(docs):>7,} docs  ({time.perf_counter() - started:.1f}s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", default="Olist", help="target database (default: Olist)")
    parser.add_argument("--dry-run", action="store_true", help="build documents but don't write")
    args = parser.parse_args()

    missing = [f for f in ("olist_orders_dataset.csv", "product_category_name_translation.csv")
               if not (RAW_DIR / f).exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)} in {RAW_DIR}. Download them from the link in the docstring.")

    started = time.perf_counter()
    print(f"Reading CSVs from {RAW_DIR} ...")
    collections = build()
    print(f"Built {len(collections)} collections in {time.perf_counter() - started:.1f}s")

    if args.dry_run:
        for name, (docs, _) in collections.items():
            print(f"  {name:12} {len(docs):>7,} docs")
        return

    db = create_client(get_settings().mongo_uri)[args.db]
    print(f"Writing to database '{args.db}' ...")
    write(db, collections)
    stats = db.command("dbStats")
    print(f"Done. Data size {stats['dataSize'] / 1e6:.0f} MB, storage {stats['storageSize'] / 1e6:.0f} MB.")


if __name__ == "__main__":
    main()
