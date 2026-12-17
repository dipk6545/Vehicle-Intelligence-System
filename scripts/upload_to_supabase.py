import os
import re
import urllib.parse
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

CSV_PATH = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data/MASTER_VEHICLES.csv"

# Encode password with special characters safely
password_encoded = urllib.parse.quote_plus("Deep#8800@subh!")
SUPABASE_URL = f"postgresql://postgres:{password_encoded}@db.fhmpjckvyweyyutkxozf.supabase.co:5432/postgres"

CREATE_TABLE_SQL = """
DROP TABLE IF EXISTS vehicles CASCADE;

CREATE TABLE vehicles (
    id SERIAL PRIMARY KEY,
    vehicle_category VARCHAR(100) NOT NULL,
    brand VARCHAR(100) NOT NULL,
    model VARCHAR(150) NOT NULL,
    variant VARCHAR(150),
    fuel_type VARCHAR(50),
    transmission VARCHAR(100),
    engine_cc NUMERIC(8,2),
    power_bhp NUMERIC(8,2),
    torque_nm NUMERIC(8,2),
    fuel_capacity_litres NUMERIC(8,2),
    kerb_weight_kg NUMERIC(8,2),
    wheelbase_mm NUMERIC(8,2),
    ground_clearance_mm NUMERIC(8,2),
    seat_height_mm NUMERIC(8,2),
    brakes TEXT,
    braking_system VARCHAR(100),
    tyre_pressure_front_psi VARCHAR(50),
    tyre_pressure_rear_psi VARCHAR(50),
    price_inr NUMERIC(14,2),
    mileage_kmpl NUMERIC(8,2),
    source VARCHAR(255),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- Essential indexes for high-speed Text-to-SQL lookups
CREATE INDEX idx_vehicles_brand ON vehicles(brand);
CREATE INDEX idx_vehicles_model ON vehicles(model);
CREATE INDEX idx_vehicles_category ON vehicles(vehicle_category);
CREATE INDEX idx_vehicles_price ON vehicles(price_inr);
CREATE INDEX idx_vehicles_engine_cc ON vehicles(engine_cc);
CREATE INDEX idx_vehicles_fuel_type ON vehicles(fuel_type);
"""

def clean_val(v):
    if pd.isna(v) or v is None:
        return None
    return v

def upload_master_to_supabase():
    print(f"Reading master CSV from {CSV_PATH} ...")
    df = pd.read_csv(CSV_PATH)
    print(f"Total rows to upload: {len(df):,}")

    print("Connecting to Supabase PostgreSQL...")
    conn = psycopg2.connect(SUPABASE_URL)
    cur = conn.cursor()

    print("Creating 'vehicles' table and optimized query indexes...")
    cur.execute(CREATE_TABLE_SQL)
    conn.commit()

    cols = [
        "vehicle_category", "brand", "model", "variant", "fuel_type", "transmission",
        "engine_cc", "power_bhp", "torque_nm", "fuel_capacity_litres", "kerb_weight_kg",
        "wheelbase_mm", "ground_clearance_mm", "seat_height_mm", "brakes", "braking_system",
        "tyre_pressure_front_psi", "tyre_pressure_rear_psi", "price_inr", "mileage_kmpl", "source"
    ]

    records = []
    for _, row in df.iterrows():
        rec = tuple(clean_val(row.get(c)) for c in cols)
        records.append(rec)

    insert_sql = f"""
    INSERT INTO vehicles ({','.join(cols)})
    VALUES %s
    """

    print(f"Uploading {len(records)} vehicle records in batches...")
    batch_size = 1000
    for i in range(0, len(records), batch_size):
        chunk = records[i:i+batch_size]
        execute_values(cur, insert_sql, chunk)
        conn.commit()
        print(f"   Uploaded batch {i // batch_size + 1} ({min(i + batch_size, len(records))}/{len(records)} rows)")

    # Verify count
    cur.execute("SELECT count(*) FROM vehicles;")
    total_count = cur.fetchone()[0]
    print(f"\n[SUCCESS] Verification complete! Total rows in Supabase 'vehicles' table: {total_count:,}")

    # Display brand distribution from Supabase
    cur.execute("""
        SELECT brand, count(*) as count 
        FROM vehicles 
        GROUP BY brand 
        ORDER BY count DESC 
        LIMIT 10;
    """)
    print("\nTop 10 Brands in Supabase:")
    for b, c in cur.fetchall():
        print(f"   {b}: {c}")

    cur.close()
    conn.close()

if __name__ == "__main__":
    upload_master_to_supabase()
