import os

def clean_protocol(protocol_path, audio_dir, key_col=1, delimiter=" "):
    """
    Cleans a protocol file so it only contains entries for which a corresponding .flac file exists.
    Overwrites the original file (no new file is created).
    """
    print(f"\n🧩 Cleaning protocol: {protocol_path}")
    print(f"🎧 Checking audio folder: {audio_dir}")

    # collect all audio IDs (without .flac extension)
    audio_ids = {os.path.splitext(f)[0] for f in os.listdir(audio_dir) if f.endswith(".flac")}

    valid_lines = []
    total_lines = 0
    kept = 0
    missing = 0

    # read and validate the protocol
    with open(protocol_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(delimiter)
            if len(parts) > key_col:
                total_lines += 1
                utt_id = parts[key_col]
                if utt_id in audio_ids:
                    valid_lines.append(line)
                    kept += 1
                else:
                    missing += 1

    # overwrite the same file
    with open(protocol_path, "w", encoding="utf-8") as f:
        f.writelines(valid_lines)

    print(f"✅ Cleaned in-place: {kept}/{total_lines} valid entries kept, {missing} removed")
    if missing > 0:
        print("⚠️ Removed missing entries to ensure consistency.")


if __name__ == "__main__":
    # base folder
    base = r"D:\Study\Research\Datasets\ASVspoof2019_LA"

    # protocol paths
    protocols = {
        "train": os.path.join(base, "ASVspoof2019_LA_cm_protocols_subset", "ASVspoof2019.LA.cm.train.trn.txt"),
        "dev": os.path.join(base, "ASVspoof2019_LA_cm_protocols_subset", "ASVspoof2019.LA.cm.dev.trl.txt"),
        "eval": os.path.join(base, "ASVspoof2019_LA_cm_protocols_subset", "ASVspoof2019.LA.cm.eval.trl.txt"),
    }

    # matching audio folders
    subsets = {
        "train": os.path.join(base, "ASVspoof2019_LA_train_subset", "flac"),
        "dev": os.path.join(base, "ASVspoof2019_LA_dev_subset", "flac"),
        "eval": os.path.join(base, "ASVspoof2019_LA_eval_subset", "flac"),
    }

    # run cleanup
    for split in ["train", "dev", "eval"]:
        if os.path.exists(protocols[split]) and os.path.exists(subsets[split]):
            clean_protocol(protocols[split], subsets[split], key_col=1, delimiter=" ")
        else:
            print(f"⚠️ Skipping {split}: missing folder or protocol file")
