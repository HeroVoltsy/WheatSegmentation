
#!/usr/bin/env bash
set -Eeuo pipefail

# ============================================================
# BIOHACKATHON DATA ACQUISITION
# No Global Wheat API key required.
#
# Project 1: Wheat detection + semantic segmentation
# Project 3: AOP-Wiki knowledge graph
#
# Target combined size: approximately 30-40 MB
# ============================================================

ROOT="biohackathon_data"

P1="$ROOT/project_1_wheat"
P3="$ROOT/project_3_aop"

GWHD_DIR="$P1/gwhd_detection"
GWFSS_DIR="$P1/gwfss_segmentation"
AOP_DIR="$P3/rdf"

N_SAMPLES=10
MAX_MB=40

GWHD_DATASET="GlobalWheat/GWHD_2021"
GWFSS_DATASET="GlobalWheat/GWFSS_v1.0"

HF_ROWS_API="https://datasets-server.huggingface.co/rows"
AOP_BASE="https://zenodo-rdm.web.cern.ch/records/24734610/files"

# ------------------------------------------------------------
# Dependencies
# ------------------------------------------------------------

for cmd in curl jq convert sha256sum du awk; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "Missing dependency: $cmd"
        echo "Install with:"
        echo "sudo apt update && sudo apt install -y curl jq imagemagick"
        exit 1
    fi
done

mkdir -p \
    "$GWHD_DIR/images" \
    "$GWHD_DIR/annotations" \
    "$GWFSS_DIR/images" \
    "$GWFSS_DIR/masks" \
    "$GWFSS_DIR/annotations" \
    "$AOP_DIR"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# ------------------------------------------------------------
# Download an image asset from URL or data URI
# ------------------------------------------------------------

fetch_asset() {
    local src="$1"
    local output="$2"

    if [[ "$src" == data:* ]]; then
        printf '%s' "${src#*,}" | base64 -d > "$output"
    else
        curl -fLsS --retry 3 --retry-delay 2 \
            "$src" -o "$output"
    fi

    if [[ ! -s "$output" ]]; then
        echo "ERROR: Empty asset: $output"
        return 1
    fi
}

# ------------------------------------------------------------
# Fetch one row from the public Hugging Face Dataset Viewer
# ------------------------------------------------------------

fetch_row() {
    local dataset="$1"
    local split="$2"
    local offset="$3"
    local output="$4"

    curl -fLsSG --retry 3 \
        "$HF_ROWS_API" \
        --data-urlencode "dataset=$dataset" \
        --data-urlencode "config=default" \
        --data-urlencode "split=$split" \
        --data-urlencode "offset=$offset" \
        --data-urlencode "length=1" \
        -o "$output"

    jq -e '.rows[0].row' "$output" >/dev/null || {
        echo "ERROR: No dataset row returned."
        cat "$output"
        return 1
    }
}

# ------------------------------------------------------------
# Resolve image URL from a Hugging Face image field
# ------------------------------------------------------------

get_image_src() {
    jq -r '
        .image.src //
        .image.url //
        empty
    '
}

get_mask_src() {
    jq -r '
        .mask.src //
        .mask.url //
        empty
    '
}

# ============================================================
# PROJECT 1A: GWHD HEAD DETECTION
# ============================================================

echo
echo "================================================"
echo "PROJECT 1: GWHD DETECTION"
echo "================================================"

# GWHD train split contains approximately 3,660 rows.
# Spread samples across the split.

GWHD_ROWS=3655

for ((i=0; i<N_SAMPLES; i++)); do

    offset=$(( i * (GWHD_ROWS - 1) / (N_SAMPLES - 1) ))

    printf "\nGWHD sample %02d/%02d (row %d)\n" \
        "$((i+1))" "$N_SAMPLES" "$offset"

    RESPONSE="$TMP/gwhd_${i}.json"

    fetch_row \
        "$GWHD_DATASET" \
        "train" \
        "$offset" \
        "$RESPONSE"

    ROW=$(jq -c '.rows[0].row' "$RESPONSE")

    IMAGE_SRC=$(echo "$ROW" | get_image_src)

    if [[ -z "$IMAGE_SRC" || "$IMAGE_SRC" == "null" ]]; then
        echo "ERROR: Missing GWHD image URL at row $offset"
        exit 1
    fi

    NAME=$(printf "gwhd_%03d" "$i")

    fetch_asset \
        "$IMAGE_SRC" \
        "$TMP/${NAME}.original"

    # Preserve original 1024x1024 resolution.
    # JPEG compression reduces storage without changing coordinates.

    convert "$TMP/${NAME}.original" \
        -strip \
        -quality 78 \
        "$GWHD_DIR/images/${NAME}.jpg"

    # Preserve original boxes and metadata.
    echo "$ROW" | jq \
        --arg index "$offset" \
        '. + {_source_row: ($index | tonumber)} | del(.image)' \
        > "$GWHD_DIR/annotations/${NAME}.json"

done

# ============================================================
# PROJECT 1B: GWFSS SEMANTIC SEGMENTATION
# ============================================================

echo
echo "================================================"
echo "PROJECT 1: GWFSS SEGMENTATION"
echo "================================================"

GWFSS_ROWS=1096

for ((i=0; i<N_SAMPLES; i++)); do

    offset=$(( i * (GWFSS_ROWS - 1) / (N_SAMPLES - 1) ))

    printf "\nGWFSS sample %02d/%02d (row %d)\n" \
        "$((i+1))" "$N_SAMPLES" "$offset"

    RESPONSE="$TMP/gwfss_${i}.json"

    fetch_row \
        "$GWFSS_DATASET" \
        "labelled" \
        "$offset" \
        "$RESPONSE"

    ROW=$(jq -c '.rows[0].row' "$RESPONSE")

    IMAGE_SRC=$(echo "$ROW" | get_image_src)
    MASK_SRC=$(echo "$ROW" | get_mask_src)

    if [[ -z "$IMAGE_SRC" || -z "$MASK_SRC" ||
          "$IMAGE_SRC" == "null" || "$MASK_SRC" == "null" ]]; then
        echo "ERROR: Missing GWFSS image or mask at row $offset"
        exit 1
    fi

    NAME=$(printf "gwfss_%03d" "$i")

    fetch_asset "$IMAGE_SRC" "$TMP/${NAME}_image.original"
    fetch_asset "$MASK_SRC" "$TMP/${NAME}_mask.original"

    # Resize photographs to at most 512x512.
    convert "$TMP/${NAME}_image.original" \
        -resize '512x512>' \
        -strip \
        -quality 82 \
        "$GWFSS_DIR/images/${NAME}.jpg"

    # Resize masks using nearest-neighbor interpolation.
    # This preserves the original class colors.
    convert "$TMP/${NAME}_mask.original" \
        -filter point \
        -resize '512x512>' \
        -strip \
        "$GWFSS_DIR/masks/${NAME}.png"

    # Save source row and metadata.
    echo "$ROW" | jq \
        --arg index "$offset" \
        '. + {_source_row: ($index | tonumber)} |
         del(.image, .mask)' \
        > "$GWFSS_DIR/annotations/${NAME}.json"

done

# ============================================================
# PROJECT 3: AOP-WIKI RDF
# ============================================================

echo
echo "================================================"
echo "PROJECT 3: AOP-WIKI RDF"
echo "================================================"

AOP_FILES=(
    "AOPWikiRDF.ttl"
    "AOPWikiRDF-Genes.ttl"
    "AOPWikiRDF-Enriched.ttl"
    "AOPWikiRDF-Void.ttl"
    "ServiceDescription.ttl"
)

for file in "${AOP_FILES[@]}"; do

    echo "Downloading $file"

    curl -fLsS --retry 3 \
        "$AOP_BASE/$file?download=1" \
        -o "$AOP_DIR/$file"

    if [[ ! -s "$AOP_DIR/$file" ]]; then
        echo "ERROR: Failed to download $file"
        exit 1
    fi

done

# ============================================================
# METADATA AND MANIFEST
# ============================================================

echo
echo "================================================"
echo "GENERATING MANIFEST"
echo "================================================"

cat > "$ROOT/README.md" <<'EOF'
# BioHackathon Compact Research Dataset

## Project 1: Wheat Computer Vision

### GWHD
Global Wheat Head Detection 2021.
Task: object detection and wheat head counting.
Annotations: bounding boxes.

Source:
https://huggingface.co/datasets/GlobalWheat/GWHD_2021

### GWFSS
Global Wheat Full Semantic Segmentation.
Task: semantic segmentation of wheat organs.
Annotations: palette masks.

Source:
https://huggingface.co/datasets/GlobalWheat/GWFSS_v1.0

## Project 3: AOP Ontology

AOP-Wiki RDF release, December 2026.

Source:
https://zenodo-rdm.web.cern.ch/records/24734610

## Sampling

Ten rows sampled at evenly spaced offsets from each selected split.
Images are compressed for compact local development.

The original dataset annotations and identifiers are retained.
This is a development subset, not a replacement for the complete
benchmark datasets.

## Licenses

GWHD: CC BY 4.0
GWFSS: CC BY 4.0
AOP-Wiki RDF: CC BY 4.0

Retain attribution to the original dataset authors when redistributing.
EOF

find "$ROOT" -type f \
    ! -name "manifest.sha256" \
    -print0 |
    sort -z |
    xargs -0 sha256sum > "$ROOT/manifest.sha256"

TOTAL_BYTES=$(du -sb "$ROOT" | awk '{print $1}')
TOTAL_MB=$(awk "BEGIN {printf \"%.2f\", $TOTAL_BYTES / 1000000}")

echo
echo "================================================"
echo "ACQUISITION COMPLETE"
echo "================================================"

echo "Project 1: $P1"
echo "Project 3: $P3"
echo "Total size: ${TOTAL_MB} MB"
echo

du -h -d 3 "$ROOT"

echo
echo "SHA256 manifest: $ROOT/manifest.sha256"

if (( TOTAL_BYTES > MAX_MB * 1000000 )); then
    echo
    echo "WARNING: Dataset exceeds ${MAX_MB} MB."
    echo "Reduce N_SAMPLES and rerun."
else
    echo "Dataset is within the ${MAX_MB} MB storage limit."
fi
