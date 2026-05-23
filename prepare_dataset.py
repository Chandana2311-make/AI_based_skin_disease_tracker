import pandas as pd
import os
import shutil

# ---------- SETTINGS ----------
LIMIT_PER_CLASS = 100   # You can change to 50 if needed

# ---------- LOAD CSV ----------
df = pd.read_csv("HAM10000_metadata.csv")

# ---------- CLASS MAPPING ----------
mapping = {
    "mel": "melanoma",
    "nv": "nevus",
    "bkl": "benign"
}

# ---------- CREATE FOLDERS ----------
for folder in mapping.values():
    os.makedirs(f"dataset/{folder}", exist_ok=True)

# ---------- FILTER REQUIRED CLASSES ----------
df = df[df['dx'].isin(mapping.keys())]

# ---------- PROCESS EACH CLASS ----------
for dx_code, folder_name in mapping.items():

    subset = df[df['dx'] == dx_code].head(LIMIT_PER_CLASS)

    print(f"\nProcessing {folder_name}...")

    for _, row in subset.iterrows():
        image_name = row['image_id'] + ".jpg"

        # Search image in both folders
        found = False

        for folder in ["HAM10000_images_part_1", "HAM10000_images_part_2"]:
            source_path = os.path.join(folder, image_name)

            if os.path.exists(source_path):
                destination_path = os.path.join("dataset", folder_name, image_name)
                shutil.copy(source_path, destination_path)
                found = True
                break

        if not found:
            print(f"Image not found: {image_name}")

print("\n✅ Dataset prepared successfully!")