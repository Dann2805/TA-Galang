import os
import random
import shutil
import pandas as pd

BASE_HAR_DIR = r"C:\Users\Galang\Downloads\archive (2)\Human Action Recognition"
TRAIN_CSV = os.path.join(BASE_HAR_DIR, "Training_set.csv")
TRAIN_IMG_DIR = os.path.join(BASE_HAR_DIR, "train")
OUTPUT_DIR = "dataset_kafe_cls"

# Sesuaikan dengan nama kolom hasil print dari cekdataset.py
COL_FILENAME = "filename"
COL_LABEL = "label"

# Sesuaikan key (kiri) dengan label asli di CSV, dan value (kanan) dengan nama kelas aktivitas kafe
MAPPING_KELAS = {
    "eating": "makan",
    "drinking": "minum",
    "calling": "telepon",
    "using_laptop": "menulis_laptop",
    "sitting": "diam",
}

VAL_RATIO = 0.2
SEED = 42
random.seed(SEED)

def main():
    df = pd.read_csv(TRAIN_CSV)

    for src_label, dst_class in MAPPING_KELAS.items():
        subset = df[df[COL_LABEL].astype(str).str.strip().str.lower() == src_label.lower()]
        filenames = subset[COL_FILENAME].astype(str).tolist()

        valid_files = []
        for fname in filenames:
            src_file = os.path.join(TRAIN_IMG_DIR, fname)
            if os.path.isfile(src_file):
                valid_files.append(src_file)

        if not valid_files:
            print(f"[INFO] Tidak ada file cocok untuk label '{src_label}'.")
            continue

        random.shuffle(valid_files)
        val_n = max(1, int(len(valid_files) * VAL_RATIO)) if len(valid_files) > 1 else 0
        val_files = valid_files[:val_n]
        train_files = valid_files[val_n:]

        for split_name, file_list in [("train", train_files), ("val", val_files)]:
            target_folder = os.path.join(OUTPUT_DIR, split_name, dst_class)
            os.makedirs(target_folder, exist_ok=True)
            for fpath in file_list:
                shutil.copy2(fpath, os.path.join(target_folder, os.path.basename(fpath)))

        print(f"[OK] {src_label} -> {dst_class} | train: {len(train_files)}, val: {len(val_files)}")

if __name__ == "__main__":
    main()