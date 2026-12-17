import os
import sqlite3
import pandas as pd

BASE_DIR = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System"
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(BASE_DIR, "db/vehicle_intelligence.db")
PG_SCRIPT_PATH = os.path.join(BASE_DIR, "db/india_cars_and_sales_postgres.sql")

def ingest_india_car_sales():
    csv_path = os.path.join(DATA_DIR, "car_dataset_india.csv")
    print(f"Reading {csv_path} ...")
    df = pd.read_csv(csv_path)
    
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    
    # 1. Create table car_sales_and_services
    cur.execute("DROP TABLE IF EXISTS car_sales_records")
    create_table_sql = """
    CREATE TABLE car_sales_records (
        car_id INTEGER PRIMARY KEY,
        brand VARCHAR(50) NOT NULL,
        model VARCHAR(100) NOT NULL,
        year INTEGER NOT NULL,
        fuel_type VARCHAR(30) NOT NULL,
        transmission VARCHAR(30) NOT NULL,
        price_inr REAL NOT NULL,
        mileage_kmpl REAL,
        engine_cc INTEGER,
        seating_capacity INTEGER,
        service_cost_inr REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    cur.execute(create_table_sql)
    
    cols = [
        "car_id", "brand", "model", "year", "fuel_type", "transmission",
        "price_inr", "mileage_kmpl", "engine_cc", "seating_capacity", "service_cost_inr"
    ]
    
    # Rename df columns to match
    df_clean = df.rename(columns={
        "Car_ID": "car_id",
        "Brand": "brand",
        "Model": "model",
        "Year": "year",
        "Fuel_Type": "fuel_type",
        "Transmission": "transmission",
        "Price": "price_inr",
        "Mileage": "mileage_kmpl",
        "Engine_CC": "engine_cc",
        "Seating_Capacity": "seating_capacity",
        "Service_Cost": "service_cost_inr"
    })
    
    placeholders = ",".join(["?"] * len(cols))
    insert_sql = f"INSERT INTO car_sales_records ({','.join(cols)}) VALUES ({placeholders})"
    
    data_to_insert = [tuple(row[c] for c in cols) for _, row in df_clean.iterrows()]
    cur.executemany(insert_sql, data_to_insert)
    conn.commit()
    
    count = cur.execute("SELECT count(*) FROM car_sales_records").fetchone()[0]
    print(f"[DONE] Successfully inserted {count} rows into car_sales_records table in SQLite DB!")
    
    # 2. Add cars into master_vehicles catalog as well
    # Extract unique car models and specs
    unique_cars = df_clean.groupby(["brand", "model", "fuel_type", "transmission", "seating_capacity"]).agg({
        "engine_cc": "mean",
        "price_inr": "median",
        "mileage_kmpl": "mean",
        "service_cost_inr": "mean"
    }).reset_index()
    
    print(f"Adding {len(unique_cars)} aggregated Indian car model variants into master_vehicles...")
    
    master_cols = [
        "vehicle_type", "brand", "model", "variant", "fuel_type", "engine_type",
        "displacement_cc", "max_power_bhp", "max_torque_nm", "transmission",
        "fuel_capacity_litres", "kerb_weight_kg", "wheelbase_mm", "ground_clearance_mm",
        "seat_height_mm", "front_brake", "rear_brake", "braking_system",
        "front_tyre", "rear_tyre", "front_tyre_pressure_psi", "rear_tyre_pressure_psi",
        "price_inr", "source"
    ]
    
    master_insert_sql = f"INSERT INTO master_vehicles ({','.join(master_cols)}) VALUES ({','.join(['?']*len(master_cols))})"
    
    for _, r in unique_cars.iterrows():
        brand = r['brand']
        model = r['model']
        fuel = r['fuel_type']
        trans = r['transmission']
        seats = int(r['seating_capacity'])
        cc = float(r['engine_cc'])
        price = float(r['price_inr'])
        
        vals = [
            f"Four-Wheeler / Car ({seats} Seater)",
            brand,
            model,
            f"{seats} Seater {trans}",
            fuel,
            f"{fuel} Engine ({int(cc)} cc)",
            cc,
            None, # power
            None, # torque
            trans,
            45.0, # avg fuel capacity
            1200.0, # avg kerb weight
            2500.0, # wheelbase
            175.0,  # ground clearance
            None,
            "Ventilated Disc",
            "Drum / Disc",
            "ABS with EBD",
            "185/65 R15",
            "185/65 R15",
            "32 psi",
            "32 psi",
            price,
            "Car Sales India Dataset (10k records)"
        ]
        cur.execute(master_insert_sql, vals)
        
    conn.commit()
    total_master = cur.execute("SELECT count(*) FROM master_vehicles").fetchone()[0]
    print(f"[DONE] master_vehicles catalog now contains {total_master} total vehicles (Bikes + Cars)!")
    conn.close()

    # 3. Export PostgreSQL Dump script
    print(f"Writing PostgreSQL script to {PG_SCRIPT_PATH} ...")
    with open(PG_SCRIPT_PATH, "w") as f:
        f.write("""-- PostgreSQL Script: car_sales_records (10,000 Records)
DROP TABLE IF EXISTS car_sales_records;
CREATE TABLE car_sales_records (
    car_id SERIAL PRIMARY KEY,
    brand VARCHAR(50) NOT NULL,
    model VARCHAR(100) NOT NULL,
    year INTEGER NOT NULL,
    fuel_type VARCHAR(30) NOT NULL,
    transmission VARCHAR(30) NOT NULL,
    price_inr NUMERIC(12,2) NOT NULL,
    mileage_kmpl NUMERIC(6,2),
    engine_cc INTEGER,
    seating_capacity INTEGER,
    service_cost_inr NUMERIC(10,2),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_car_sales_brand_model ON car_sales_records(brand, model);
CREATE INDEX idx_car_sales_year_price ON car_sales_records(year, price_inr);
CREATE INDEX idx_car_sales_fuel ON car_sales_records(fuel_type);

""")
        # Write batch inserts
        batch_size = 500
        for i in range(0, len(df_clean), batch_size):
            chunk = df_clean.iloc[i:i+batch_size]
            rows_str = []
            for _, r in chunk.iterrows():
                b = str(r['brand']).replace("'", "''")
                m = str(r['model']).replace("'", "''")
                f_type = str(r['fuel_type']).replace("'", "''")
                trans = str(r['transmission']).replace("'", "''")
                rows_str.append(f"({r['car_id']}, '{b}', '{m}', {r['year']}, '{f_type}', '{trans}', {r['price_inr']}, {r['mileage_kmpl']}, {r['engine_cc']}, {r['seating_capacity']}, {r['service_cost_inr']})")
            f.write(f"INSERT INTO car_sales_records ({','.join(cols)}) VALUES\n" + ",\n".join(rows_str) + ";\n")

    print(f"[DONE] PostgreSQL script successfully generated: {PG_SCRIPT_PATH}")

if __name__ == "__main__":
    ingest_india_car_sales()
