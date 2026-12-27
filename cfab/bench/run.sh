#!/bin/sh
set -eu
cd "$(dirname "$0")"
cf=${CFABRIC:-../../../cfabric/cfabric}
dir=$(mktemp -d)
trap 'rm -f "$dir/linear.o" "$dir/direct.o" "$dir/compare"; rmdir "$dir"' EXIT
"$cf" -c -o "$dir/linear.o" linear.fab
"$cf" -c -o "$dir/direct.o" direct.c
"$cf" --link -o "$dir/compare" compare.c "$dir/linear.o" "$dir/direct.o"
"$dir/compare"
