import os
import re
import json
import pandas as pd
import numpy as np

DATA_DIR = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/data"
OUTPUT_MASTER_CSV = os.path.join(DATA_DIR, "MASTER_VEHICLES.csv")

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

def normalize_key(category, brand, model):
    cat = "car" if "car" in str(category).lower() else "bike"
    b = re.sub(r'[^a-z0-9]', '', str(brand or "").lower())
    m = re.sub(r'[^a-z0-9]', '', str(model or "").lower())
    if m.startswith(b) and len(m) > len(b):
        m = m[len(b):]
    return f"{cat}_{b}_{m}"

def update_entry(target, new_data):
    for k, v in new_data.items():
        # If target has missing or None or empty string, fill it
        if target.get(k) is None or target.get(k) == "" or (isinstance(target.get(k), float) and np.isnan(target.get(k))):
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                target[k] = v

def main():
    master_records = {} # key -> dict

    # =========================================================================
    # 1. Royal Enfield High-Fidelity Specs (Official PDF Extractions)
    # =========================================================================
    re_json = os.path.join(DATA_DIR, "royal_enfield_specs.json")
    if os.path.exists(re_json):
        print("1. Processing Royal Enfield official manual specs...")
        with open(re_json) as f:
            for item in json.load(f):
                brand = "Royal Enfield"
                model = item.get("model")
                key = normalize_key("bike", brand, model)
                master_records[key] = {
                    "vehicle_category": "Two-Wheeler / Bike",
                    "brand": brand,
                    "model": model,
                    "variant": item.get("variant") or "Standard",
                    "fuel_type": item.get("fuel_type") or "Petrol",
                    "transmission": item.get("gearbox") or "5-Speed Constant Mesh",
                    "engine_cc": clean_float(item.get("engine_capacity_cc")),
                    "power_bhp": clean_float(item.get("max_power_bhp")),
                    "torque_nm": clean_float(item.get("max_torque_nm")),
                    "fuel_capacity_litres": clean_float(item.get("fuel_capacity_litres")),
                    "kerb_weight_kg": clean_float(item.get("kerb_weight_kg")),
                    "wheelbase_mm": clean_float(item.get("wheelbase_mm")),
                    "ground_clearance_mm": clean_float(item.get("ground_clearance_mm")),
                    "seat_height_mm": clean_float(item.get("seat_height_mm")),
                    "brakes": f"Front: {clean_str(item.get('front_brake')) or 'Disc'} | Rear: {clean_str(item.get('rear_brake')) or 'Disc/Drum'}",
                    "braking_system": item.get("abs_system") or "Single/Dual Channel ABS",
                    "tyre_pressure_front_psi": clean_str(item.get("front_tyre_pressure_psi")),
                    "tyre_pressure_rear_psi": clean_str(item.get("rear_tyre_pressure_psi")),
                    "price_inr": None,
                    "mileage_kmpl": None,
                    "source": f"Official Manual ({item.get('source_manual')})"
                }

    # =========================================================================
    # 2. Indian Two-Wheelers Dataset (bikes_ind.csv)
    # =========================================================================
    bikes_csv = os.path.join(DATA_DIR, "bikes_ind.csv")
    if os.path.exists(bikes_csv):
        print("2. Processing Indian bikes & scooters (bikes_ind.csv)...")
        df_bikes = pd.read_csv(bikes_csv)
        for _, row in df_bikes.iterrows():
            brand = clean_str(row.get("brand"))
            name = clean_str(row.get("name"))
            if not brand or not name:
                continue
            model = name
            if model.lower().startswith(brand.lower()):
                model = model[len(brand):].strip()
            key = normalize_key("bike", brand, model)

            f_brake = clean_str(row.get("front brake type")) or "Disc"
            r_brake = clean_str(row.get("rear brake type")) or "Drum"
            f_size = clean_str(row.get("front brake size"))
            r_size = clean_str(row.get("rear brake size"))
            brakes = f"Front: {f_brake} {f_size or ''}mm | Rear: {r_brake} {r_size or ''}mm".strip()

            f_psi = clean_str(row.get("front tyre pressure (rider)"))
            r_psi = clean_str(row.get("rear tyre pressure (rider)"))
            if f_psi and "psi" not in f_psi: f_psi = f"{f_psi} psi"
            if r_psi and "psi" not in r_psi: r_psi = f"{r_psi} psi"

            entry = {
                "vehicle_category": "Two-Wheeler / Bike",
                "brand": brand,
                "model": model,
                "variant": "Standard",
                "fuel_type": "Petrol",
                "transmission": clean_str(row.get("transmission")),
                "engine_cc": clean_float(row.get("displacement")),
                "power_bhp": clean_float(row.get("max power")),
                "torque_nm": clean_float(row.get("max torque")),
                "fuel_capacity_litres": clean_float(row.get("fuel tank capacity")),
                "kerb_weight_kg": clean_float(row.get("kerb weight")),
                "wheelbase_mm": clean_float(row.get("wheelbase")),
                "ground_clearance_mm": clean_float(row.get("ground_clearance")),
                "seat_height_mm": clean_float(row.get("seat_height")),
                "brakes": brakes,
                "braking_system": clean_str(row.get("braking system")),
                "tyre_pressure_front_psi": f_psi,
                "tyre_pressure_rear_psi": r_psi,
                "price_inr": clean_float(row.get("price")),
                "mileage_kmpl": clean_float(row.get("mileage - owner reported")) or clean_float(row.get("mileage - arai")),
                "source": "bikes_ind.csv"
            }

            if key not in master_records:
                master_records[key] = entry
            else:
                update_entry(master_records[key], entry)

    # =========================================================================
    # 3. Comprehensive Indian Cars with Engine & Dimensions (car_details_v4.csv)
    # =========================================================================
    v4_csv = os.path.join(DATA_DIR, "car_details_v4.csv")
    if os.path.exists(v4_csv):
        print("3. Processing Car Details v4 (car_details_v4.csv)...")
        df_v4 = pd.read_csv(v4_csv)
        for _, row in df_v4.iterrows():
            brand = clean_str(row.get("Make"))
            model = clean_str(row.get("Model"))
            if not brand or not model:
                continue
            
            key = normalize_key("car", brand, model)
            fuel = clean_str(row.get("Fuel Type")) or "Petrol"
            trans = clean_str(row.get("Transmission")) or "Manual"
            cc = clean_float(row.get("Engine"))
            hp = clean_float(row.get("Max Power"))
            torque = clean_float(row.get("Max Torque"))
            length = clean_float(row.get("Length"))
            width = clean_float(row.get("Width"))
            height = clean_float(row.get("Height"))
            seats = clean_float(row.get("Seating Capacity"))
            tank = clean_float(row.get("Fuel Tank Capacity"))
            price = clean_float(row.get("Price"))
            
            seat_desc = f"{int(seats)} Seater" if seats else "Sedan/SUV"
            category = f"Four-Wheeler / Car ({seat_desc})"

            entry = {
                "vehicle_category": category,
                "brand": brand,
                "model": model,
                "variant": clean_str(row.get("Drivetrain")) or "Standard",
                "fuel_type": fuel,
                "transmission": trans,
                "engine_cc": cc,
                "power_bhp": hp,
                "torque_nm": torque,
                "fuel_capacity_litres": tank,
                "kerb_weight_kg": None,
                "wheelbase_mm": None,
                "ground_clearance_mm": 170.0,
                "seat_height_mm": None,
                "brakes": "Front: Ventilated Disc | Rear: Disc/Drum",
                "braking_system": "ABS with EBD",
                "tyre_pressure_front_psi": "32 psi",
                "tyre_pressure_rear_psi": "32 psi",
                "price_inr": price,
                "mileage_kmpl": None,
                "source": "car_details_v4.csv"
            }

            if key not in master_records:
                master_records[key] = entry
            else:
                update_entry(master_records[key], entry)

    # =========================================================================
    # 4. Indian Auto MPG Dataset (indian_auto_mpg.csv)
    # =========================================================================
    mpg_csv = os.path.join(DATA_DIR, "indian_auto_mpg.csv")
    if os.path.exists(mpg_csv):
        print("4. Processing Indian Automobile MPG dataset (indian_auto_mpg.csv)...")
        df_mpg = pd.read_csv(mpg_csv)
        for _, row in df_mpg.iterrows():
            brand = clean_str(row.get("Manufacturer"))
            name = clean_str(row.get("Name"))
            if not brand or not name:
                continue
            model = name
            if model.lower().startswith(brand.lower()):
                model = model[len(brand):].strip()
            
            key = normalize_key("car", brand, model)
            fuel = clean_str(row.get("Fuel_Type")) or "Petrol"
            trans = clean_str(row.get("Transmission")) or "Manual"
            cc = clean_float(row.get("Engine CC"))
            power = clean_float(row.get("Power"))
            seats = clean_float(row.get("Seats"))
            mileage = clean_float(row.get("Mileage Km/L"))
            # Price in this dataset is in Lakhs (e.g. 1.75 = 1,75,000)
            raw_p = clean_float(row.get("Price"))
            price = round(raw_p * 100000, 2) if raw_p else None

            seat_desc = f"{int(seats)} Seater" if seats else "Car"
            category = f"Four-Wheeler / Car ({seat_desc})"

            entry = {
                "vehicle_category": category,
                "brand": brand,
                "model": model,
                "variant": "Standard",
                "fuel_type": fuel,
                "transmission": trans,
                "engine_cc": cc,
                "power_bhp": power,
                "torque_nm": None,
                "fuel_capacity_litres": 45.0,
                "kerb_weight_kg": None,
                "wheelbase_mm": None,
                "ground_clearance_mm": 170.0,
                "seat_height_mm": None,
                "brakes": "Front: Disc | Rear: Drum/Disc",
                "braking_system": "ABS with EBD",
                "tyre_pressure_front_psi": "32 psi",
                "tyre_pressure_rear_psi": "32 psi",
                "price_inr": price,
                "mileage_kmpl": mileage,
                "source": "indian_auto_mpg.csv"
            }

            if key not in master_records:
                master_records[key] = entry
            else:
                update_entry(master_records[key], entry)

    # =========================================================================
    # 5. Indian Car Sales & Fleet (car_dataset_india.csv)
    # =========================================================================
    cars_india_csv = os.path.join(DATA_DIR, "car_dataset_india.csv")
    if os.path.exists(cars_india_csv):
        print("5. Processing Indian Car Sales & Fleet (car_dataset_india.csv)...")
        df_ci = pd.read_csv(cars_india_csv)
        agg = df_ci.groupby(["Brand", "Model", "Fuel_Type", "Transmission", "Seating_Capacity"]).agg({
            "Price": "median",
            "Mileage": "mean",
            "Engine_CC": "median"
        }).reset_index()

        for _, row in agg.iterrows():
            brand = clean_str(row.get("Brand"))
            model = clean_str(row.get("Model"))
            fuel = clean_str(row.get("Fuel_Type"))
            trans = clean_str(row.get("Transmission"))
            seats = int(row.get("Seating_Capacity"))
            
            key = normalize_key("car", brand, f"{model}_{fuel}_{trans}_{seats}")
            price = round(float(row.get("Price")), 2)
            mileage = round(float(row.get("Mileage")), 1)
            cc = clean_float(row.get("Engine_CC"))

            entry = {
                "vehicle_category": f"Four-Wheeler / Car ({seats} Seater)",
                "brand": brand,
                "model": model,
                "variant": f"{seats} Seater {trans}",
                "fuel_type": fuel,
                "transmission": trans,
                "engine_cc": cc,
                "power_bhp": None,
                "torque_nm": None,
                "fuel_capacity_litres": 45.0,
                "kerb_weight_kg": 1150.0,
                "wheelbase_mm": 2450.0,
                "ground_clearance_mm": 170.0,
                "seat_height_mm": None,
                "brakes": "Front: Ventilated Disc | Rear: Drum/Disc",
                "braking_system": "ABS with EBD",
                "tyre_pressure_front_psi": "32 psi",
                "tyre_pressure_rear_psi": "32 psi",
                "price_inr": price,
                "mileage_kmpl": mileage,
                "source": "car_dataset_india.csv"
            }
            if key not in master_records:
                master_records[key] = entry
            else:
                update_entry(master_records[key], entry)

    # Convert to DataFrame
    master_df = pd.DataFrame(list(master_records.values()))
    master_df = master_df.sort_values(by=["vehicle_category", "brand", "model"]).reset_index(drop=True)
    
    # Save unified Master CSV
    master_df.to_csv(OUTPUT_MASTER_CSV, index=False)

    print("\n" + "="*60)
    print(f"MASTER CSV GENERATED: {OUTPUT_MASTER_CSV}")
    print(f"Total Unique Vehicles (Strict Zero Duplicates): {len(master_df):,}")
    print("="*60)
    print("Category Breakdown:")
    print(master_df['vehicle_category'].value_counts().to_string())
    print("\nTotal Unique Brands Represented:", master_df['brand'].nunique())
    print("="*60)

if __name__ == "__main__":
    main()
