#!/bin/bash

# ============================================================
#   Dataset Setup Script
#   Handles Spawrious and DogsVsWolves datasets automatically
# ============================================================

DATASET_PATH="$1"    # e.g. <your-path>/datasets/
DATASET_NAME="$2"    # e.g. Spawrious or DogsVsWolves

if [[ -z "$DATASET_PATH" || -z "$DATASET_NAME" ]]; then
    echo "Usage: $0 <dataset_path> <dataset_name>"
    exit 1
fi

# ---- Ensure gdown is available ----
if ! command -v gdown &> /dev/null; then
    echo "gdown not found. Installing..."
    pip install gdown --quiet
fi

# ---- Function to check Spawrious structure ----
check_spawrious() {
    local sp_path="$DATASET_PATH/spawrious/full/spawrious224"
    if [[ -d "$sp_path/0" && -d "$sp_path/1" ]]; then
        echo "Spawrious dataset already exists at: $sp_path"
        return 0
    else
        return 1
    fi
}

# ---- Function to check DogsVsWolves structure ----
check_dvw() {
    local dvw_path="$DATASET_PATH/Dogs_vs_Wolves"
    local img_path="$DATASET_PATH/Imagenet_subsets"
    if [[ -d "$dvw_path/Filtered" && -d "$dvw_path/Images" && -d "$dvw_path/Metadata" && -d "$img_path/train" ]]; then
        echo "DogsVsWolves dataset structure is correct."
        return 0
    else
        return 1
    fi
}

# ---- Function to download and set up Spawrious ----
download_spawrious() {
    local url="https://www.dropbox.com/s/e40j553480h3f3s/spawrious224.tar.gz?dl=1"
    local tarfile="spawrious224.tar.gz"
    local dest="$DATASET_PATH/spawrious/full"

    mkdir -p "$dest"
    cd "$dest" || exit 1

    echo "Downloading Spawrious dataset..."
    wget -O "$tarfile" "$url"

    echo "Extracting..."
    tar -xzf "$tarfile"

    echo "Extraction complete: $dest/spawrious224"
    read -p "Delete the tar file ($tarfile)? (y/n): " del
    if [[ $del == [Yy]* ]]; then
        rm -f "$tarfile"
        echo "Deleted $tarfile"
    fi
}

# ---- Function to download and set up DogsVsWolves ----
download_dvw() {
    local dvw_file_id="17Kj8n0PgpzOiFzx_yYcQ-e5e35noUegV"
    local imagenet_file_id="18z5lThXRBJroiIVwwcCu-rHSP4jkxVmt"
    local dvw_tar="Dogs_vs_Wolves.tar.gz"
    local img_tar="Imagenet_subsets.tar.gz"

    cd "$DATASET_PATH" || exit 1
    mkdir -p "$DATASET_PATH"

    echo "Downloading DogsVsWolves dataset..."
    gdown "https://drive.google.com/uc?id=${dvw_file_id}" -O "$dvw_tar"

    echo "Downloading Imagenet_subsets..."
    gdown "https://drive.google.com/uc?id=${imagenet_file_id}" -O "$img_tar"

    echo "Extracting DogsVsWolves..."
    tar -xzf "$dvw_tar"

    echo "Extracting Imagenet_subsets..."
    tar -xzf "$img_tar"

    echo "Extraction complete."
    read -p "Delete the tar files? (y/n): " del
    if [[ $del == [Yy]* ]]; then
        rm -f "$dvw_tar" "$img_tar"
        echo "Deleted archive files."
    fi
}

# ---- Main logic ----
case "$DATASET_NAME" in
    [Ss]pawrious)
        if ! check_spawrious; then
            read -p "Spawrious dataset not found. Download now? (y/n): " yn
            if [[ $yn == [Yy]* ]]; then
                download_spawrious
            else
                echo "Skipping download."
            fi
        fi
        ;;
    [Dd]ogs[Vv]s[Ww]olves)
        if ! check_dvw; then
            read -p "DogsVsWolves dataset not found. Download now? (y/n): " yn
            if [[ $yn == [Yy]* ]]; then
                download_dvw
            else
                echo "Skipping download."
            fi
        fi
        ;;
    *)
        echo "Unknown dataset: $DATASET_NAME"
        exit 1
        ;;
esac
