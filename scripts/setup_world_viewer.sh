#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
target=.cache/world-web
npm install --prefix "$target" --no-save --package-lock=false three@0.181.2 esbuild@0.27.2
NODE_PATH="$PWD/$target/node_modules" "$target/node_modules/.bin/esbuild" frontend/world.js \
  --bundle --minify --format=iife --global-name=VisualDemoWorld --outfile="$target/viewer.js"
