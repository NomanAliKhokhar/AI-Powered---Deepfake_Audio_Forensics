import os
base = r"D:\Study\Research\Datasets\ASVspoof2019_LA\ASVspoof2019_LA_train_subset\flac"
missing = []
for f in ["LA_D_8473267.flac", "LA_D_2991667.flac", "LA_D_7252855.flac"]:
    if not os.path.isfile(os.path.join(base, f)):
        missing.append(f)
print("Missing files:", missing)
