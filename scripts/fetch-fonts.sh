#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FONTS_DIR="${ROOT_DIR}/fonts"
mkdir -p "${FONTS_DIR}"

fetch_if_missing() {
  local dest="$1"
  local url="$2"
  if [[ -s "${dest}" ]]; then
    echo "ok (cached): ${dest}"
    return
  fi
  echo "fetching: ${dest}"
  curl -fsSL -o "${dest}" "${url}"
}

fetch_if_missing \
  "${FONTS_DIR}/NotoSerifCJKsc-Regular.otf" \
  "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Serif/OTF/SimplifiedChinese/NotoSerifCJKsc-Regular.otf"

fetch_if_missing \
  "${FONTS_DIR}/NotoSerif-Regular.ttf" \
  "https://raw.githubusercontent.com/google/fonts/main/ofl/notoserif/NotoSerif%5Bwdth%2Cwght%5D.ttf"

fetch_if_missing \
  "${FONTS_DIR}/NotoSansMath-Regular.ttf" \
  "https://raw.githubusercontent.com/google/fonts/main/ofl/notosansmath/NotoSansMath-Regular.ttf"

# Optional CFF OpenType MATH font (STIX Two Math) for CFF cubic math coverage
if [[ ! -s "${FONTS_DIR}/STIXTwoMath-Regular.otf" ]]; then
  echo "fetching (optional): ${FONTS_DIR}/STIXTwoMath-Regular.otf"
  curl -fsSL -o "${FONTS_DIR}/STIXTwoMath-Regular.otf" \
    "https://mirrors.ctan.org/fonts/stix2-otf/STIXTwoMath-Regular.otf" || rm -f "${FONTS_DIR}/STIXTwoMath-Regular.otf"
fi

ls -lh "${FONTS_DIR}"
