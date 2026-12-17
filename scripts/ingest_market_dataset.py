import os
import re
import sqlite3
import pandas as pd
import numpy as np

DB_PATH = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/db/vehicle_intelligence.db"
PG_DUMP_PATH = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/db/postgres_schema_and_data.sql"
GIST_CSV = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data/bikes_ind.csv"

def clean_val(v):
    if pd.isna(v) or v is None:
        return None
    s = str(v).strip()
    if s.lower() in ['nan', 'none', 'null', '']:
        return None
    return s

def clean_float(v):
    if pd.isna(v) or v is None:
        return None
    try:
        # Extract first numeric float sequence
        m = re.search(r"[-+]?\d*\.\d+|\d+", str(v))
        return float(m.group(0)) if m else None
    except:
        return None

def clean_int(v):
    f = clean_float(v)
    return int(f) if f is not None else None

def main():
    print(f"Reading dataset: {GIST_CSV} ...")
    df = pd.read_csv(GIST_CSV)
    print(f"Total rows to ingest: {len(df)}")

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Read existing Royal Enfield models so we don't duplicate
    existing_re = cur.execute("SELECT model FROM vehicle_specifications WHERE make = 'Royal Enfield'").fetchall()
    existing_models = set(m[0].lower().strip() for m in existing_re)
    print(f"Existing models in DB: {len(existing_models)}")

    inserted_count = 0
    records_for_pg = []

    for _, row in df.iterrows():
        make = clean_val(row.get('brand'))
        name = clean_val(row.get('name'))
        if not name:
            continue
            
        # Standardize model name
        model_name = name
        if make and model_name.lower().startswith(make.lower()):
            model_name = model_name[len(make):].strip()
        
        # If Royal Enfield, check if already extracted with full manual details
        if make and 'royal enfield' in make.lower():
            if any(m in model_name.lower() for m in ['hunter', 'meteor', 'bullet', 'continental', 'classic', 'himalayan']):
                # We already have high-res official manual data for these, skip or update
                continue

        # Extract specifications
        engine_type = clean_val(row.get('cooling system'))
        displacement = clean_float(row.get('displacement'))
        bore = clean_float(row.get('bore'))
        stroke = clean_float(row.get('stroke'))
        power_bhp = clean_float(row.get('max power'))
        power_kw = round(power_bhp * 0.7457, 2) if power_bhp else None
        torque_nm = clean_float(row.get('max torque'))
        clutch = clean_val(row.get('clutch'))
        gearbox = clean_val(row.get('transmission'))
        fuel_tank = clean_float(row.get('fuel tank capacity'))
        
        front_tyre = clean_val(row.get('front tyre size'))
        rear_tyre = clean_val(row.get('rear tyre size'))
        front_psi = clean_val(row.get('front tyre pressure (rider)'))
        rear_psi = clean_val(row.get('rear tyre pressure (rider)'))
        if front_psi:
            front_psi = f"{front_psi} psi"
        if rear_psi:
            rear_psi = f"{rear_psi} psi"

        front_brake = f"{clean_val(row.get('front brake type')) or 'Disc'} {clean_val(row.get('front brake size')) or ''}mm".strip()
        rear_brake = f"{clean_val(row.get('rear brake type')) or 'Disc'} {clean_val(row.get('rear brake size')) or ''}mm".strip()
        abs_system = clean_val(row.get('braking system'))
        
        length_mm = clean_float(row.get('overall length'))
        width_mm = clean_float(row.get('overall width'))
        height_mm = clean_float(row.get('overall height'))
        wheelbase_mm = clean_float(row.get('wheelbase'))
        ground_clearance = clean_float(row.get('ground clearance'))
        seat_height = clean_float(row.get('seat height'))
        kerb_weight = clean_float(row.get('kerb weight'))

        cols = [
            "make", "model", "variant", "emission_standard", "source_manual", "engine_type",
            "engine_capacity_cc", "bore_mm", "stroke_mm", "compression_ratio",
            "max_power_kw", "max_power_bhp", "max_power_rpm", "max_torque_nm", "max_torque_rpm",
            "idle_rpm", "clutch", "gearbox", "fuel_type", "fuel_capacity_litres", "low_fuel_warning_litres",
            "front_tyre", "rear_tyre", "front_tyre_pressure_psi", "rear_tyre_pressure_psi",
            "front_brake", "rear_brake", "abs_system", "length_mm", "width_mm", "height_mm",
            "wheelbase_mm", "ground_clearance_mm", "seat_height_mm", "kerb_weight_kg",
            "gross_vehicle_weight_kg", "battery_rating"
        ]

        vals = [
            make or "Motorcycle", model_name, "Standard", "BS6", "Dataset (bikes_ind.csv)", engine_type,
            displacement, bore, stroke, None,
            power_kw, power_bhp, None, torque_nm, None,
            None, clutch, gearbox, "Petrol", fuel_tank, None,
            front_tyre, rear_tyre, front_psi, rear_psi,
            front_brake, rear_brake, abs_system, length_mm, width_mm, height_mm,
            wheelbase_mm, ground_clearance, seat_height, kerb_weight,
            None, None
        ]

        placeholders = ",".join(["?"] * len(cols))
        insert_sql = f"INSERT INTO vehicle_specifications ({','.join(cols)}) VALUES ({placeholders})"
        cur.execute(insert_sql, vals)
        inserted_count += 1
        records_for_pg.append((cols, vals))

    conn.commit()
    total_count = cur.execute("SELECT count(*) FROM vehicle_specifications").fetchone()[0]
    conn.close()

    print(f"Successfully inserted {inserted_count} new motorcycles into SQLite database.")
    print(f"Total vehicles now in DB: {total_count}")

    # Append to postgres_schema_and_data.sql
    with open(PG_DUMP_PATH, "a") as f:
        f.write("\n-- Additional Market Motorcycle Specifications\n")
        for cols, vals in records_for_pg:
            formatted_vals = []
            for v in vals:
                if v is None:
                    formatted_vals.append("NULL")
                elif isinstance(v, (int, float)):
                    formatted_vals.append(str(v))
                else:
                    escaped = str(v).replace("'", "''")
                    formatted_vals.append(f"'{escaped}'")
            f.write(f"INSERT INTO vehicle_specifications ({','.join(cols)}) VALUES ({','.join(formatted_vals)});\n")

    print(f"Updated PostgreSQL script: {PG_DUMP_PATH}")

if __name__ == "__main__":
    main()
