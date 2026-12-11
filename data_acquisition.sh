
#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# BIOHACKATHON - COMPACT DATASET DOWNLOAD
# Target: approximately 30-40 MB
# Projects:
#   1. Global Wheat Head / Organ Segmentation
#   3. AOP Ontology / FAIR Integration
# ============================================================

ROOT="biohackathon_data"
WHEAT="$ROOT/wheat"
AOP="$ROOT/aop"
MAX_BYTES=$((40 * 1024 * 1024))

API="https://api.global-wheat.com"
AOP_RECORD="https://zenodo-rdm.web.cern.ch/api/records/24734610"

# Set your API key before running:
# export GLOBAL_WHEAT_API_KEY="YOUR_TEAM_KEY"

if [[ -z "${GLOBAL_WHEAT_API_KEY:-}" ]]; then
    echo "ERROR: GLOBAL_WHEAT_API_KEY is not set."
    echo 'Run: export GLOBAL_WHEAT_API_KEY="YOUR_TEAM_KEY"'
    exit 1
fi

for cmd in curl jq magick; do
    command -v "$cmd" >/dev/null || {
        echo "Missing dependency: $cmd"
        exit 1
    }
done

mkdir -p "$WHEAT/detection/images" \
         "$WHEAT/detection/annotations" \
         "$WHEAT/segmentation/images" \
         "$WHEAT/segmentation/masks" \
         "$AOP"

echo "================================================"
echo "Downloading compact BioHackathon datasets"
echo "================================================"

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

download_json() {
    curl -fsSL \
        -H "X-API-Key: $GLOBAL_WHEAT_API_KEY" \
        "$1"
}

download_image() {
    local url="$1"
    local output="$2"
    local max_side="${3:-512}"
    local quality="${4:-82}"

    local tmp="${output}.original"

    curl -fsSL "$url" -o "$tmp"

    # Resize photographs; preserve masks with nearest-neighbor.
    magick "$tmp" \
        -resize "${max_side}x${max_side}>" \
        -strip \
        -quality "$quality" \
        "$output"

    rm -f "$tmp"
}

# ------------------------------------------------------------
# PROJECT 1A: WHEAT HEAD DETECTION
# ------------------------------------------------------------

echo
echo "[1/3] Wheat head detection"

for row in 0 1 2 3; do
    echo "  Downloading GWHD row $row"

    META=$(download_json "$API/datasets/gwhd/images/$row")

    IMAGE_URL=$(echo "$META" | jq -r '.image_url')
    [[ "$IMAGE_URL" != "null" ]] || continue

    download_image \
        "$IMAGE_URL" \
        "$WHEAT/detection/images/${row}.jpg" \
        512 82

    echo "$META" | jq '.' \
        > "$WHEAT/detection/annotations/${row}.json"
done

# ------------------------------------------------------------
# PROJECT 1B: WHEAT ORGAN SEGMENTATION
# ------------------------------------------------------------

echo
echo "[2/3] Wheat organ segmentation"

for row in 0 1 2 3; do
    echo "  Downloading GWFSS row $row"

    META=$(download_json "$API/datasets/gwfss/images/$row")

    IMAGE_URL=$(echo "$META" | jq -r '.image_url')
    MASK_URL=$(echo "$META" | jq -r '.mask_url')

    [[ "$IMAGE_URL" != "null" ]] || continue
    [[ "$MASK_URL" != "null" ]] || continue

    download_image \
        "$IMAGE_URL" \
        "$WHEAT/segmentation/images/${row}.jpg" \
        512 82

    # Keep mask class colors intact.
    MASK_TMP="$WHEAT/segmentation/masks/${row}.original"

    curl -fsSL "$MASK_URL" -o "$MASK_TMP"

    magick "$MASK_TMP" \
        -filter point \
        -resize 512x512 \
        -strip \
        "$WHEAT/segmentation/masks/${row}.png"

    rm -f "$MASK_TMP"

    echo "$META" | jq '.' \
        > "$WHEAT/segmentation/annotations/${row}.json"
done

# ------------------------------------------------------------
# PROJECT 3: AOP-WIKI RDF
# ------------------------------------------------------------

echo
echo "[3/3] AOP-Wiki RDF"

curl -fsSL "$AOP_RECORD" -o "$AOP/record.json"

RDF_URL=$(jq -r '
    .files[]
    | select(.key == "AOPWikiRDF.ttl")
    | .links.self
' "$AOP/record.json")

if [[ -z "$RDF_URL" || "$RDF_URL" == "null" ]]; then
    echo "ERROR: Could not locate AOPWikiRDF.ttl in the record."
    exit 1
fi

curl -fL "$RDF_URL" -o "$AOP/AOPWikiRDF.ttl"

rm -f "$AOP/record.json"

# ------------------------------------------------------------
# MANIFEST AND SIZE CHECK
# ------------------------------------------------------------

echo
echo "Generating manifest..."

find "$ROOT" -type f ! -name "manifest.sha256" \
    -print0 | sort -z | xargs -0 sha256sum \
    > "$ROOT/manifest.sha256"

TOTAL_BYTES=$(du -sb "$ROOT" | awk '{print $1}')
TOTAL_MB=$(awk "BEGIN {printf \"%.2f\", $TOTAL_BYTES / 1048576}")

echo
echo "================================================"
echo "DOWNLOAD COMPLETE"
echo "================================================"
echo "Dataset directory: $ROOT"
echo "Total size:        ${TOTAL_MB} MB"
echo "Maximum target:    40 MB"
echo

du -h -d 3 "$ROOT"

if (( TOTAL_BYTES > MAX_BYTES )); then
    echo
    echo "WARNING: Dataset exceeds 40 MB."
    echo "Reduce the sample count or image resolution."
    exit 2
fi

echo
echo "SHA256 manifest: $ROOT/manifest.sha256"
echo "All files downloaded within the size limit."
