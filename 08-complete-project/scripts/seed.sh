#!/usr/bin/env bash
# Uploads every Markdown file in sample-data/ to the running API.
# Usage: ./scripts/seed.sh [api-base-url]
set -euo pipefail

API="${1:-http://localhost:5080}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$SCRIPT_DIR/../../sample-data"

for file in "$DATA_DIR"/*.md; do
  name="$(basename "$file")"
  title="$(head -n 1 "$file" | sed 's/^# //')"
  echo "Uploading $name ..."
  curl -s -X POST "$API/api/documents" \
       -F "file=@$file" \
       -F "title=$title"
  echo
done

echo
echo "Ingestion runs in the background. Check progress with:"
echo "  curl -s $API/api/documents"
echo "or open $API/hangfire"
