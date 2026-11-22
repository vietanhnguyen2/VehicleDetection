#!/usr/bin/env bash
# Download and extract UA-DETRAC (official Google Drive release).
# Source: https://sites.google.com/view/daweidu/projects/ua-detrac
# Usage: bash scripts/download_ua_detrac.sh   (run from repo root)
set -euo pipefail

RAW_DIR="data/raw/UA-DETRAC"
mkdir -p "$RAW_DIR"
cd "$RAW_DIR"

# file_id  filename
FILES=(
  "1f22g3puG164gemY_njcPG8beuCcuMjqb DETRAC-Train-Annotations-XML.zip"
  "1zc8KZWUa3Cw0DbcFqTCMBmUZzbfuhGKr DETRAC-Test-Annotations-XML.zip"
  "1fQC6CEWOeL9pnJ4ZdD7U2gromcnWDRgm DETRAC-Images.zip"
)

for entry in "${FILES[@]}"; do
  read -r fid name <<< "$entry"
  if [[ -f "$name" ]]; then
    echo "[skip] $name already exists"
  else
    echo "[download] $name"
    uvx gdown "$fid" -O "$name"
  fi
done

echo "[verify] zip integrity"
for entry in "${FILES[@]}"; do
  read -r _ name <<< "$entry"
  unzip -tq "$name"
done

echo "[extract]"
for entry in "${FILES[@]}"; do
  read -r _ name <<< "$entry"
  unzip -nq "$name"
done

echo "[done] contents:"
ls -la
du -sh .
