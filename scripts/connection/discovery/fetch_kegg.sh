#!/usr/bin/env bash
# EXTERNAL ANNOTATION for Build D, downloaded once and then used offline.
#
# Everything the metabolite set is built from comes from these files, so the mapping can be audited
# without a network round trip and without any chance of a later download silently changing it.
#
#   <map>.txt      full KEGG record, carrying that map's GENE and COMPOUND blocks
#   hsa_genes.txt  human gene list, for symbol -> KEGG gene id
#   gene2path.txt  human gene -> pathway membership, the whole table
#   pathnames.txt  pathway id -> human-readable name
#   path2cpd.txt   pathway -> compound membership, at map level
#
# Run from anywhere; the destination is fixed to the build's results directory.
set -euo pipefail
DEST=/host/milan/tank/Joon/proj_ml_snrna/.scratchpad/connection/discovery/kegg
mkdir -p "$DEST"

for p in hsa04721 hsa04080 hsa04724 hsa04727 hsa04725 hsa04726 hsa04728 hsa04130; do
  curl -sS --max-time 120 "https://rest.kegg.jp/get/$p" -o "$DEST/$p.txt"
  echo "$p $(stat -c%s "$DEST/$p.txt") bytes"
done

curl -sS --max-time 180 "https://rest.kegg.jp/list/hsa"            -o "$DEST/hsa_genes.txt"
curl -sS --max-time 180 "https://rest.kegg.jp/link/pathway/hsa"    -o "$DEST/gene2path.txt"
curl -sS --max-time 180 "https://rest.kegg.jp/list/pathway/hsa"    -o "$DEST/pathnames.txt"
curl -sS --max-time 180 "https://rest.kegg.jp/link/compound/pathway" -o "$DEST/path2cpd.txt"
wc -l "$DEST"/hsa_genes.txt "$DEST"/gene2path.txt "$DEST"/pathnames.txt "$DEST"/path2cpd.txt
