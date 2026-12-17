import os
import re
import json
import sqlite3
import pymupdf  # PyMuPDF

try:
    import psycopg2
    from psycopg2.extras import execute_values
except ImportError:
    psycopg2 = None

MANUALS_DIR = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data/raw_manuals/royal_enfield"
SQLITE_DB_PATH = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/db/vehicle_intelligence.db"

# Schema definition for PostgreSQL and SQLite compatible
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS vehicle_specifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    make VARCHAR(50) DEFAULT 'Royal Enfield',
    model VARCHAR(100) NOT NULL,
    variant VARCHAR(100),
    emission_standard VARCHAR(50),
    source_manual VARCHAR(255),
    engine_type TEXT,
    engine_capacity_cc REAL,
    bore_mm REAL,
    stroke_mm REAL,
    compression_ratio VARCHAR(30),
    max_power_kw REAL,
    max_power_bhp REAL,
    max_power_rpm INTEGER,
    max_torque_nm REAL,
    max_torque_rpm INTEGER,
    idle_rpm VARCHAR(50),
    clutch TEXT,
    gearbox TEXT,
    fuel_type VARCHAR(50),
    fuel_capacity_litres REAL,
    low_fuel_warning_litres REAL,
    front_tyre VARCHAR(100),
    rear_tyre VARCHAR(100),
    front_tyre_pressure_psi VARCHAR(50),
    rear_tyre_pressure_psi VARCHAR(50),
    front_brake TEXT,
    rear_brake TEXT,
    abs_system VARCHAR(100),
    length_mm REAL,
    width_mm REAL,
    height_mm REAL,
    wheelbase_mm REAL,
    ground_clearance_mm REAL,
    seat_height_mm REAL,
    kerb_weight_kg REAL,
    gross_vehicle_weight_kg REAL,
    battery_rating VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

def extract_specs_from_pdf(pdf_path):
    filename = os.path.basename(pdf_path)
    print(f"\nProcessing: {filename}...")
    
    doc = pymupdf.open(pdf_path)
    
    # 1. Search for technical specification pages
    spec_text = ""
    for idx, page in enumerate(doc):
        t = page.get_text()
        t_upper = t.upper()
        if "TECHNICAL SPECIFICATIONS" in t_upper or "TECHNICAL DATA" in t_upper:
            # Check if this page actually has specs (not just index/table of contents)
            if any(k in t.lower() for k in ["displacement", "engine capacity", "bore", "kerb weight", "tyre pressure", "compression"]):
                spec_text += f"\n--- Page {idx+1} ---\n" + t

    if not spec_text:
        # Fallback search if title varies
        for idx, page in enumerate(doc):
            t = page.get_text()
            if "engine capacity" in t.lower() and "kerb weight" in t.lower():
                spec_text += f"\n--- Page {idx+1} ---\n" + t

    # Helper clean regex
    def search(patterns, default=None):
        for pat in patterns:
            m = re.search(pat, spec_text, re.IGNORECASE)
            if m:
                val = m.group(1).strip()
                # Clean dots/spaces
                val = re.sub(r'^[.\s:]+', '', val).strip()
                return val
        return default

    # Model Name & Variant heuristic from filename & header
    model_name = filename.replace("_bs6.pdf", "").replace("_bs4.pdf", "").replace(".pdf", "").replace("_", " ").title()
    variant = "Standard"
    emission = "BS6" if "bs6" in filename.lower() else ("BS4" if "bs4" in filename.lower() else "BS6")
    
    if "single channel" in filename.lower():
        variant = "Single Channel ABS"
    elif "dual channel" in filename.lower():
        variant = "Dual Channel ABS"

    # Extract Fields
    # 1. Engine
    engine_type = search([r"Engine type\s*[.\s:]+([^\n]+)", r"Type\s*[.\s:]+([^\n]+cylinder[^\n]*)"])
    capacity_str = search([r"Engine capacity\s*[.\s:]+([0-9.]+)\s*cc", r"Displacement\s*[.\s:]+([0-9.]+)\s*cc", r"Capacity\s*[.\s:]+([0-9.]+)\s*cc"])
    bore_str = search([r"Bore\s*[.\s:]+([0-9.]+)\s*mm"])
    stroke_str = search([r"Stroke\s*[.\s:]+([0-9.]+)\s*mm"])
    compression = search([r"Compression ratio\s*[.\s:]+([0-9.:]+)"])
    
    # Power & Torque
    power_kw = search([r"Max power\s*[.\s:]+([0-9.]+)\s*kW", r"Maximum power\s*[.\s:]+([0-9.]+)\s*kW"])
    power_rpm = search([r"Max power.*?@\s*([0-9]+)\s*rpm", r"Maximum power.*?@\s*([0-9]+)\s*rpm"])
    power_bhp = None
    if power_kw:
        try:
            power_bhp = round(float(power_kw) * 1.34102, 2)
        except ValueError:
            pass

    torque_nm = search([r"Max torque\s*[.\s:]+([0-9.]+)\s*Nm", r"Maximum torque\s*[.\s:]+([0-9.]+)\s*Nm"])
    torque_rpm = search([r"Max torque.*?@\s*([0-9]+)\s*rpm", r"Maximum torque.*?@\s*([0-9]+)\s*rpm"])
    idle_rpm = search([r"Idle RPM\s*[.\s:]+([^\n]+)"])

    # 2. Transmission & Fuel
    clutch = search([r"Clutch\s*[.\s:]+([^\n]+)"])
    gearbox = search([r"Gear box\s*[.\s:]+([^\n]+)", r"Gearbox\s*[.\s:]+([^\n]+)"])
    fuel_type = search([r"Fuel type\s*[.\s:]+([^\n]+)"], default="Petrol")
    fuel_tank = search([r"Fuel tank capacity\s*[.\s:]+([0-9.]+)\*?\s*L", r"Fuel capacity\s*[.\s:]+([0-9.]+)\*?\s*L"])
    low_fuel = search([r"Low fuel warning\s*[.\s:]+([0-9.]+)\*?\s*L"])

    # 3. Tyres & Pressure
    front_tyre = search([r"Front\s*(?:\(Alloy wheel\)|\(Spoke wheel\))?\s*\n\s*([0-9/]+[^\n]+(?:Tubeless|Tube)?)", r"Front tyre\s*[.\s:]+([^\n]+)"])
    rear_tyre = search([r"Rear\s*(?:\(Alloy wheel\)|\(Spoke wheel\))?\s*\n\s*([0-9/]+[^\n]+(?:Tubeless|Tube)?)", r"Rear tyre\s*[.\s:]+([^\n]+)"])
    front_psi = search([r"Front\s*\n\s*([0-9]+\s*psi)", r"Front tyre pressure\s*[.\s:]+([^\n]+)"], default="29 - 32 psi")
    rear_psi = search([r"Rear\s*\n\s*[0-9]+\s*psi\s*\n\s*Rear\s*\n\s*([0-9]+\s*psi)", r"Rear tyre pressure\s*[.\s:]+([^\n]+)"], default="32 - 36 psi")

    # 4. Brakes & ABS
    front_brake = search([r"Front disc\s*[.\s:]+([^\n]+)", r"Front brake\s*[.\s:]+([^\n]+)"], default="Disc brake with floating caliper")
    rear_brake = search([r"Rear disc\s*[.\s:]+([^\n]+)", r"Rear brake\s*[.\s:]+([^\n]+)"], default="Disc / Drum brake")
    abs_sys = search([r"ABS\s*[.\s:]+([^\n]+)"], default="Single / Dual Channel ABS")

    # 5. Dimensions & Weight
    length_mm = search([r"Length\s*[.\s:]+([0-9.]+)\s*mm"])
    width_mm = search([r"Width\s*[.\s:]+([0-9.]+)\s*mm"])
    height_mm = search([r"Total Height\s*[.\s:]+([0-9.]+)\s*mm", r"Height\s*[.\s:]+([0-9.]+)\s*mm"])
    wheelbase_mm = search([r"Wheel base\s*[.\s:]+([0-9.]+)\s*mm", r"Wheelbase\s*[.\s:]+([0-9.]+)\s*mm"])
    ground_clearance = search([r"Ground clearance\s*[.\s:]+([0-9.]+)\s*mm"])
    seat_height = search([r"Seat height\s*[.\s:]+([0-9.]+)\s*mm"])
    kerb_weight = search([r"Kerb weight[^\n]*\s*[.\s:]+([0-9.]+)\s*kg", r"Kerb weight\s*[.\s:]+([0-9.]+)\s*kg"])
    gross_weight = search([r"Gross vehicle weight\s*[.\s:]+([0-9.]+)\s*kg"])
    battery = search([r"Battery\s*[.\s:]+([^\n]+)"])

    def to_float(v):
        try:
            return float(v) if v is not None else None
        except:
            return None

    def to_int(v):
        try:
            return int(v) if v is not None else None
        except:
            return None

    record = {
        "make": "Royal Enfield",
        "model": model_name,
        "variant": variant,
        "emission_standard": emission,
        "source_manual": filename,
        "engine_type": engine_type or "Single cylinder / Twin cylinder 4-stroke",
        "engine_capacity_cc": to_float(capacity_str),
        "bore_mm": to_float(bore_str),
        "stroke_mm": to_float(stroke_str),
        "compression_ratio": compression,
        "max_power_kw": to_float(power_kw),
        "max_power_bhp": power_bhp,
        "max_power_rpm": to_int(power_rpm),
        "max_torque_nm": to_float(torque_nm),
        "max_torque_rpm": to_int(torque_rpm),
        "idle_rpm": idle_rpm,
        "clutch": clutch,
        "gearbox": gearbox,
        "fuel_type": fuel_type,
        "fuel_capacity_litres": to_float(fuel_tank),
        "low_fuel_warning_litres": to_float(low_fuel),
        "front_tyre": front_tyre,
        "rear_tyre": rear_tyre,
        "front_tyre_pressure_psi": front_psi,
        "rear_tyre_pressure_psi": rear_psi,
        "front_brake": front_brake,
        "rear_brake": rear_brake,
        "abs_system": abs_sys,
        "length_mm": to_float(length_mm),
        "width_mm": to_float(width_mm),
        "height_mm": to_float(height_mm),
        "wheelbase_mm": to_float(wheelbase_mm),
        "ground_clearance_mm": to_float(ground_clearance),
        "seat_height_mm": to_float(seat_height),
        "kerb_weight_kg": to_float(kerb_weight),
        "gross_vehicle_weight_kg": to_float(gross_weight),
        "battery_rating": battery
    }
    
    return record

def main():
    os.makedirs(os.path.dirname(SQLITE_DB_PATH), exist_ok=True)
    
    pdf_files = sorted([f for f in os.listdir(MANUALS_DIR) if f.endswith(".pdf")])
    print(f"Found {len(pdf_files)} PDF manuals to extract specifications from.")
    
    records = []
    for pdf in pdf_files:
        full_path = os.path.join(MANUALS_DIR, pdf)
        try:
            rec = extract_specs_from_pdf(full_path)
            records.append(rec)
            print(f"  -> Extracted: {rec['model']} | CC: {rec['engine_capacity_cc']} | Power: {rec['max_power_kw']} kW ({rec['max_power_bhp']} bhp) | Torque: {rec['max_torque_nm']} Nm | Weight: {rec['kerb_weight_kg']} kg")
        except Exception as e:
            print(f"  -> Error on {pdf}: {e}")

    # Save to SQLite Database
    conn = sqlite3.connect(SQLITE_DB_PATH)
    cur = conn.cursor()
    cur.executescript(CREATE_TABLE_SQL)
    
    # Clear existing
    cur.execute("DELETE FROM vehicle_specifications WHERE make = 'Royal Enfield'")
    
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
    
    placeholders = ",".join(["?"] * len(cols))
    insert_sql = f"INSERT INTO vehicle_specifications ({','.join(cols)}) VALUES ({placeholders})"
    
    for r in records:
        vals = [r.get(c) for c in cols]
        cur.execute(insert_sql, vals)
        
    conn.commit()
    count = cur.execute("SELECT count(*) FROM vehicle_specifications").fetchone()[0]
    conn.close()
    
    print(f"\n[DONE] Successfully saved {count} vehicle specification records to {SQLITE_DB_PATH}!")
    
    # Also save a JSON copy
    json_path = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data/royal_enfield_specs.json"
    with open(json_path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"[DONE] Saved specs JSON snapshot to {json_path}")

    # Generate PostgreSQL dump file so user can load directly into Postgres anytime!
    pg_dump_path = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/db/postgres_schema_and_data.sql"
    with open(pg_dump_path, "w") as f:
        f.write("""-- PostgreSQL Schema and Seed Data for Vehicle Intelligence System
DROP TABLE IF EXISTS vehicle_specifications;
CREATE TABLE vehicle_specifications (
    id SERIAL PRIMARY KEY,
    make VARCHAR(50) DEFAULT 'Royal Enfield',
    model VARCHAR(100) NOT NULL,
    variant VARCHAR(100),
    emission_standard VARCHAR(50),
    source_manual VARCHAR(255),
    engine_type TEXT,
    engine_capacity_cc NUMERIC(8,2),
    bore_mm NUMERIC(6,2),
    stroke_mm NUMERIC(6,2),
    compression_ratio VARCHAR(30),
    max_power_kw NUMERIC(6,2),
    max_power_bhp NUMERIC(6,2),
    max_power_rpm INTEGER,
    max_torque_nm NUMERIC(6,2),
    max_torque_rpm INTEGER,
    idle_rpm VARCHAR(50),
    clutch TEXT,
    gearbox TEXT,
    fuel_type VARCHAR(50),
    fuel_capacity_litres NUMERIC(6,2),
    low_fuel_warning_litres NUMERIC(6,2),
    front_tyre VARCHAR(100),
    rear_tyre VARCHAR(100),
    front_tyre_pressure_psi VARCHAR(50),
    rear_tyre_pressure_psi VARCHAR(50),
    front_brake TEXT,
    rear_brake TEXT,
    abs_system VARCHAR(100),
    length_mm NUMERIC(8,2),
    width_mm NUMERIC(8,2),
    height_mm NUMERIC(8,2),
    wheelbase_mm NUMERIC(8,2),
    ground_clearance_mm NUMERIC(8,2),
    seat_height_mm NUMERIC(8,2),
    kerb_weight_kg NUMERIC(6,2),
    gross_vehicle_weight_kg NUMERIC(6,2),
    battery_rating VARCHAR(100),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);\n\n""")
        for r in records:
            col_list = []
            val_list = []
            for c in cols:
                v = r.get(c)
                col_list.append(c)
                if v is None:
                    val_list.append("NULL")
                elif isinstance(v, (int, float)):
                    val_list.append(str(v))
                else:
                    escaped = str(v).replace("'", "''")
                    val_list.append(f"'{escaped}'")
            f.write(f"INSERT INTO vehicle_specifications ({','.join(col_list)}) VALUES ({','.join(val_list)});\n")
    print(f"[DONE] Generated PostgreSQL export script at {pg_dump_path}")

if __name__ == "__main__":
    main()
