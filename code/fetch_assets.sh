#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
tag=assets-v1
parts="$root/.cache/$tag"
mkdir -p "$parts" "$root/.tmp"

gh release download "$tag" --repo Rooselyn/shixi --pattern 'shixi-*.tar.zst.part-*' \
    --dir "$parts" --skip-existing
(cd "$parts" && sha256sum --check "$root/assets/release-sha256.txt")

stage=$(mktemp -d "$root/.tmp/assets.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
for directory in models data; do
    if [[ -e "$root/$directory" ]]; then
        echo "$directory/ already exists"
        continue
    fi
    cat "$parts/shixi-$directory.tar.zst.part-"* | zstd -q -d -c | tar -xf - -C "$stage"
    mv -T -- "$stage/$directory" "$root/$directory"
done
echo "Assets available in $root/models and $root/data"
