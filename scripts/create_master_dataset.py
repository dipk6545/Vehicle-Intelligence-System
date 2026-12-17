import os
import re
import json
import sqlite3
import pandas as pd
import numpy as np

BASE_DIR = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System"
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(BASE_DIR, "db/vehicle_intelligence.db")
MASTER_CSV_PATH = os.path.join(DATA_DIR, "master_vehicles_dataset.csv")
PG_SCRIPT_PATH = os.path.join(BASE_DIR, "db/postgres_schema_and_data.sql")

def clean_str(val):
    if pd.isna(val) or val is None:
        return None
    s = str(val).strip()
    return None if s.lower() in ['nan', 'none', 'null', '', 'loading...'] else s

def clean_float(val):
    if pd.isna(val) or val is None:
        return None
    try:
        m = re.search(r"[-+]?\d*\.\d+|\d+", str(val))
        return float(m.group(0)) if m else None
    except:
        return None

def normalize_key(brand, model):
    b = str(brand or "").lower().strip()
    m = str(model or "").lower().strip()
    # Remove redundant brand name from model string
    if m.startswith(b):
        m = m[len(b):].strip()
    # Normalize alphanumeric
    cleaned = re.sub(r'[^a-z0-9]', '', f"{b}_{m}")
    return cleaned

def build_master_dataset():
    records = {}  # key -> dict

    # 1. High-fidelity extracted Royal Enfield specs from Official PDFs
    re_json_path = os.path.join(DATA_DIR, "royal_enfield_specs.json")
    if os.path.exists(re_json_path):
        print("Ingesting Royal Enfield PDF specs...")
        with open(re_json_path) as f:
            re_data = json.load(f)
            for item in re_data:
                brand = "Royal Enfield"
                model = item.get("model")
                key = normalize_key(brand, model)
                records[key] = {
                    "vehicle_type": "Two-Wheeler / Motorcycle",
                    "brand": brand,
                    "model": model,
                    "variant": item.get("variant") or "Standard",
                    "fuel_type": item.get("fuel_type") or "Petrol",
                    "engine_type": item.get("engine_type"),
                    "displacement_cc": clean_float(item.get("engine_capacity_cc")),
                    "max_power_bhp": clean_float(item.get("max_power_bhp")),
                    "max_torque_nm": clean_float(item.get("max_torque_nm")),
                    "transmission": item.get("gearbox") or "5 Speed Constant Mesh",
                    "fuel_capacity_litres": clean_float(item.get("fuel_capacity_litres")),
                    "kerb_weight_kg": clean_float(item.get("kerb_weight_kg")),
                    "wheelbase_mm": clean_float(item.get("wheelbase_mm")),
                    "ground_clearance_mm": clean_float(item.get("ground_clearance_mm")),
                    "seat_height_mm": clean_float(item.get("seat_height_mm")),
                    "front_brake": item.get("front_brake"),
                    "rear_brake": item.get("rear_brake"),
                    "braking_system": item.get("abs_system"),
                    "front_tyre": item.get("front_tyre"),
                    "rear_tyre": item.get("rear_tyre"),
                    "front_tyre_pressure_psi": item.get("front_tyre_pressure_psi"),
                    "rear_tyre_pressure_psi": item.get("rear_tyre_pressure_psi"),
                    "price_inr": None,
                    "source": f"Official Manual ({item.get('source_manual')})"
                }

    # 2. Ingest bikes_ind.csv (All major Indian two-wheelers)
    bikes_csv_path = os.path.join(DATA_DIR, "bikes_ind.csv")
    if os.path.exists(bikes_csv_path):
        print("Ingesting bikes_ind.csv (Indian market bikes & scooters)...")
        df_bikes = pd.read_csv(bikes_csv_path)
        for _, row in df_bikes.iterrows():
            brand = clean_str(row.get("brand"))
            model = clean_str(row.get("name"))
            if not brand or not model:
                continue
            
            # Clean model name if it starts with brand
            if model.lower().startswith(brand.lower()):
                model = model[len(brand):].strip()
                
            key = normalize_key(brand, model)
            price = clean_float(row.get("price"))
            disp = clean_float(row.get("displacement"))
            power = clean_float(row.get("max power"))
            torque = clean_float(row.get("max torque"))
            kerb = clean_float(row.get("kerb weight"))
            fuel = clean_float(row.get("fuel tank capacity"))
            
            front_psi = clean_str(row.get("front tyre pressure (rider)"))
            rear_psi = clean_str(row.get("rear tyre pressure (rider)"))
            if front_psi: front_psi = f"{front_psi} psi"
            if rear_psi: rear_psi = f"{rear_psi} psi"

            entry = {
                "vehicle_type": "Two-Wheeler / Motorcycle",
                "brand": brand,
                "model": model,
                "variant": "Standard",
                "fuel_type": "Petrol",
                "engine_type": clean_str(row.get("cooling system")),
                "displacement_cc": disp,
                "max_power_bhp": power,
                "max_torque_nm": torque,
                "transmission": clean_str(row.get("transmission")),
                "fuel_capacity_litres": fuel,
                "kerb_weight_kg": kerb,
                "wheelbase_mm": clean_float(row.get("wheelbase")),
                "ground_clearance_mm": clean_float(row.get("ground_clearance")),
                "seat_height_mm": clean_float(row.get("seat_height")),
                "front_brake": f"{clean_str(row.get('front brake type')) or ''} {clean_str(row.get('front brake size')) or ''}mm".strip() or None,
                "rear_brake": f"{clean_str(row.get('rear brake type')) or ''} {clean_str(row.get('rear brake size')) or ''}mm".strip() or None,
                "braking_system": clean_str(row.get("braking system")),
                "front_tyre": clean_str(row.get("front tyre size")),
                "rear_tyre": clean_str(row.get("rear tyre size")),
                "front_tyre_pressure_psi": front_psi,
                "rear_tyre_pressure_psi": rear_psi,
                "price_inr": price,
                "source": "Dataset (bikes_ind.csv)"
            }

            if key not in records:
                records[key] = entry
            else:
                # Merge: enrich missing fields (e.g. price)
                curr = records[key]
                if curr.get("price_inr") is None and price is not None:
                    curr["price_inr"] = price
                for k, v in entry.items():
                    if curr.get(k) is None and v is not None:
                        curr[k] = v

    # 3. Ingest CarPrice.csv (Four-wheelers / Cars)
    cars_csv_path = os.path.join(DATA_DIR, "car_price_dataset.csv")
    if os.path.exists(cars_csv_path):
        print("Ingesting car_price_dataset.csv (Cars / Four-wheelers)...")
        df_cars = pd.read_csv(cars_csv_path)
        for _, row in df_cars.iterrows():
            car_name = clean_str(row.get("CarName"))
            if not car_name:
                continue
            
            parts = car_name.split(" ", 1)
            brand = parts[0].capitalize()
            model = parts[1].title() if len(parts) > 1 else "Standard"
            
            key = normalize_key(brand, model)
            fuel = "Diesel" if clean_str(row.get("fueltype")) == "diesel" else "Petrol"
            body = clean_str(row.get("carbody"))
            wheelbase_inches = clean_float(row.get("wheelbase"))
            wheelbase_mm = round(wheelbase_inches * 25.4, 1) if wheelbase_inches else None
            curb_lbs = clean_float(row.get("curbweight"))
            curb_kg = round(curb_lbs * 0.453592, 1) if curb_lbs else None
            
            # Displacement: enginesize in cu inches -> convert to cc (1 cu in = 16.387 cc)
            eng_cu_in = clean_float(row.get("enginesize"))
            disp_cc = round(eng_cu_in * 16.387, 1) if eng_cu_in else None
            
            hp = clean_float(row.get("horsepower"))
            usd_price = clean_float(row.get("price"))
            # Estimated approx price in INR (e.g. 1 USD ~ 83 INR)
            price_inr = round(usd_price * 83) if usd_price else None

            entry = {
                "vehicle_type": f"Four-Wheeler / Car ({body.title() if body else 'Sedan'})",
                "brand": brand,
                "model": model,
                "variant": body.title() if body else "Standard",
                "fuel_type": fuel,
                "engine_type": clean_str(row.get("enginetype")),
                "displacement_cc": disp_cc,
                "max_power_bhp": hp,
                "max_torque_nm": None,
                "transmission": clean_str(row.get("drivewheel")),
                "fuel_capacity_litres": None,
                "kerb_weight_kg": curb_kg,
                "wheelbase_mm": wheelbase_mm,
                "ground_clearance_mm": None,
                "seat_height_mm": None,
                "front_brake": "Ventilated Disc",
                "rear_brake": "Disc / Drum",
                "braking_system": "ABS with EBD",
                "front_tyre": None,
                "rear_tyre": None,
                "front_tyre_pressure_psi": "32 psi",
                "rear_tyre_pressure_psi": "32 psi",
                "price_inr": price_inr,
                "source": "Dataset (CarPrice.csv)"
            }

            if key not in records:
                records[key] = entry
            else:
                curr = records[key]
                for k, v in entry.items():
                    if curr.get(k) is None and v is not None:
                        curr[k] = v

    master_df = pd.DataFrame(list(records.values()))
    
    # Sort for neatness
    master_df = master_df.sort_values(by=["vehicle_type", "brand", "model"]).reset_index(drop=True)
    
    # Save Master CSV
    master_df.to_csv(MASTER_CSV_PATH, index=False)
    print(f"\n[DONE] Saved Master CSV to: {MASTER_CSV_PATH}")
    print(f"Total Unique Vehicles: {len(master_df)}")
    print(f"Vehicle Types: {master_df['vehicle_type'].value_counts().to_dict()}")
    print(f"Unique Brands: {master_df['brand'].nunique()} brands")

    # Update SQLite database with unified table
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS master_vehicles")
    
    # Build typed create table statement
    create_sql = """
    CREATE TABLE master_vehicles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        vehicle_type VARCHAR(100),
        brand VARCHAR(50) NOT NULL,
        model VARCHAR(100) NOT NULL,
        variant VARCHAR(100),
        fuel_type VARCHAR(50),
        engine_type TEXT,
        displacement_cc REAL,
        max_power_bhp REAL,
        max_torque_nm REAL,
        transmission VARCHAR(100),
        fuel_capacity_litres REAL,
        kerb_weight_kg REAL,
        wheelbase_mm REAL,
        ground_clearance_mm REAL,
        seat_height_mm REAL,
        front_brake TEXT,
        rear_brake TEXT,
        braking_system VARCHAR(100),
        front_tyre VARCHAR(100),
        rear_tyre VARCHAR(100),
        front_tyre_pressure_psi VARCHAR(50),
        rear_tyre_pressure_psi VARCHAR(50),
        price_inr REAL,
        source VARCHAR(255),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    cur.execute(create_sql)
    
    cols = [
        "vehicle_type", "brand", "model", "variant", "fuel_type", "engine_type",
        "displacement_cc", "max_power_bhp", "max_torque_nm", "transmission",
        "fuel_capacity_litres", "kerb_weight_kg", "wheelbase_mm", "ground_clearance_mm",
        "seat_height_mm", "front_brake", "rear_brake", "braking_system",
        "front_tyre", "rear_tyre", "front_tyre_pressure_psi", "rear_tyre_pressure_psi",
        "price_inr", "source"
    ]
    
    placeholders = ",".join(["?"] * len(cols))
    insert_sql = f"INSERT INTO master_vehicles ({','.join(cols)}) VALUES ({placeholders})"
    
    for _, row in master_df.iterrows():
        vals = [row.get(c) for c in cols]
        cur.execute(insert_sql, vals)
        
    conn.commit()
    count = cur.execute("SELECT count(*) FROM master_vehicles").fetchone()[0]
    conn.close()
    print(f"[DONE] Populated 'master_vehicles' table in SQLite DB ({count} rows).")

    # Generate PostgreSQL dump
    pg_master_sql_path = os.path.join(BASE_DIR, "db/master_vehicles_postgres.sql")
    with open(pg_master_sql_path, "w") as f:
        f.write("""-- Master Vehicles Catalog (Bikes & Cars) for PostgreSQL
DROP TABLE IF EXISTS master_vehicles;
CREATE TABLE master_vehicles (
    id SERIAL PRIMARY KEY,
    vehicle_type VARCHAR(100),
    brand VARCHAR(50) NOT NULL,
    model VARCHAR(100) NOT NULL,
    variant VARCHAR(100),
    fuel_type VARCHAR(50),
    engine_type TEXT,
    displacement_cc NUMERIC(8,2),
    max_power_bhp NUMERIC(6,2),
    max_torque_nm NUMERIC(6,2),
    transmission VARCHAR(100),
    fuel_capacity_litres NUMERIC(6,2),
    kerb_weight_kg NUMERIC(6,2),
    wheelbase_mm NUMERIC(8,2),
    ground_clearance_mm NUMERIC(8,2),
    seat_height_mm NUMERIC(8,2),
    front_brake TEXT,
    rear_brake TEXT,
    braking_system VARCHAR(100),
    front_tyre VARCHAR(100),
    rear_tyre VARCHAR(100),
    front_tyre_pressure_psi VARCHAR(50),
    rear_tyre_pressure_psi VARCHAR(50),
    price_inr NUMERIC(12,2),
    source VARCHAR(255),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);\n\n""")
        for _, row in master_df.iterrows():
            formatted = []
            for c in cols:
                v = row.get(c)
                if pd.isna(v) or v is None:
                    formatted.append("NULL")
                elif isinstance(v, (int, float)):
                    formatted.append(str(v))
                else:
                    escaped = str(v).replace("'", "''")
                    formatted.append(f"'{escaped}'")
            f.write(f"INSERT INTO master_vehicles ({','.join(cols)}) VALUES ({','.join(formatted)});\n")

    print(f"[DONE] Generated PostgreSQL master script: {pg_master_sql_path}")

if __name__ == "__main__":
    build_master_dataset()
