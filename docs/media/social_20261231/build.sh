#!/usr/bin/env bash
# Requires pdflatex and pdftoppm on PATH.
set -euo pipefail
cd "$(dirname "$0")"
for f in arquitectura entrenamiento; do
  pdflatex -interaction=nonstopmode -halt-on-error "$f.tex" > /dev/null
  pdftoppm -png -r 254 -singlefile "$f.pdf" "$f"
  rm -f "$f.aux" "$f.log"
done
