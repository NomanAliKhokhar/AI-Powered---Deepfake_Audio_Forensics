import os
import random
import shutil

# === CONFIG ===
BASE_DIR = r"D:\Study\Research\Datasets\ASVspoof2019_LA"
FLAC_FOLDERS = {
    "train": "ASVspoof2019_LA_train\\flac",
    "dev": "ASVspoof2019_LA_dev\\flac",
    "eval": "ASVspoof2019_LA_eval\\flac"
}
PROTOCOLS = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt"
}
MAX_FILES = 100


# === SCRIPT ===
def make_subset(split):
    src_dir = os.path.join(BASE_DIR, FLAC_FOLDERS[split])
    subset_dir = src_dir.replace(split, f"{split}_subset")

    os.makedirs(subset_dir, exist_ok=True)

    proto_src = os.path.join(BASE_DIR, "ASVspoof2019_LA_cm_protocols", PROTOCOLS[split])
    proto_subset_dir = os.path.join(BASE_DIR, "ASVspoof2019_LA_cm_protocols_subset")
    os.makedirs(proto_subset_dir, exist_ok=True)
    proto_out = os.path.join(proto_subset_dir, PROTOCOLS[split])

    # Read all valid protocol entries
    with open(proto_src, "r", encoding="utf-8") as f:
        lines = f.readlines()

    protocol_entries = []
    audio_files_from_proto = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) > 1:
            audio_id = parts[1] + ".flac"
            full_path = os.path.join(src_dir, audio_id)
            if os.path.isfile(full_path):
                protocol_entries.append(line)
                audio_files_from_proto.append(audio_id)

    # Randomly pick up to MAX_FILES from valid protocol entries
    subset = random.sample(audio_files_from_proto, min(MAX_FILES, len(audio_files_from_proto)))

    print(f"\n📁 Creating subset for {split}: {len(subset)} valid files")

    # Copy only matching files to subset folder
    for f_name in subset:
        src = os.path.join(src_dir, f_name)
        dst = os.path.join(subset_dir, f_name)
        shutil.copy2(src, dst)

    # Filter protocol lines to include only subset files
    subset_set = set(subset)
    filtered_lines = [line for line in protocol_entries if (line.strip().split()[1] + ".flac") in subset_set]

    # Save filtered protocol (overwrite if exists)
    with open(proto_out, "w", encoding="utf-8") as f:
        f.writelines(filtered_lines)

    print(f"✅ Subset protocol written: {proto_out}")
    print(f"✅ Copied {len(subset)} audio files → {subset_dir}")


# === MAIN ===
if __name__ == "__main__":
    for split in ["train", "dev", "eval"]:
        make_subset(split)

    print("\n🎉 Subset generation complete!")
    print("New folders created:")
    print(" - ASVspoof2019_LA_train_subset")
    print(" - ASVspoof2019_LA_dev_subset")
    print(" - ASVspoof2019_LA_eval_subset")
    print(" - ASVspoof2019_LA_cm_protocols_subset")
