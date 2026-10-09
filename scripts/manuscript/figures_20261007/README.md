# Manuscript figures

The default figure pipeline renders the approved six main and six supplementary figures from stored results. Empirical plates use Matplotlib and the shared `style.py`; Figure 1 uses HTML/CSS and inline SVG. The latter is rendered and inspected by native Chrome through the Node/CDP exporter, then exported to SVG and 600-dpi PNG. The pipeline does not fit models or generate permutations. `--biological-story` remains a compatibility alias for the default portfolio.

Run from the repository root:

```bash
/home/bic/joonh/.local/bin/uv run --no-sync --quiet .venv/bin/python scripts/manuscript/figures/build_portfolio.py
```

Render selected plates using their current displayed figure numbers:

```bash
/home/bic/joonh/.local/bin/uv run --no-sync --quiet .venv/bin/python scripts/manuscript/figures/build_portfolio.py --main 2 6 --supplementary 4 6
```

Refresh captions, sources and the cumulative hash catalogue without rendering:

```bash
/home/bic/joonh/.local/bin/uv run --no-sync --quiet .venv/bin/python scripts/manuscript/figures/build_portfolio.py --map-only
```

Supplementary families keep stable internal identities in `portfolio_numbering.py`; display numbers follow the manuscript's first mentions. The `--supplementary` option selects the current displayed number. Captions, file stems, panel sources and old-panel destinations use that same mapping. Read-time provenance remains attached to its scientific family when files are renumbered.

The `fig1.py` through `fig6.py` entrypoints delegate to this pipeline for their current main plate. The exact previous plot sources are retained in `legacy_20261003/`; current renderers reuse their data joins and uncertainty constructions where indicated. Prior deliverable assets are in `outputs/canonical/manuscript_figures/archive_20261003/`, with a separate frozen baseline and hash manifest in `.scratchpad/editorial_revision_20261003/baseline/figures/`.

Outputs are 600-dpi PNG and SVG in `outputs/canonical/manuscript_figures/`, with supplementary `figure_S1` through `figure_S6` assets under `supplementary/`. `publication_contract.json` owns the reviewed captions, panel jobs, scientific families, current display numbers and source/estimand descriptions. `panel_caption_source_map.json` is the manuscript-builder interface: paths, captions, panel letters, source contracts, palette, output hashes and read-time render provenance. Partial/map-only calls retain per-render read-time records and refresh current aggregate hashes for cumulative known input paths. Its catalogue covers registered display inputs. Historical layouts and numbering are preserved in the dated archives and plans.

`framework_portfolio.py` dispatches the current plates under `publication_contract.json` and the strict versioned `reader_revision_selection_20261007.json`. Figure2 uses `gene_interval_view_20261007.py` for all21 saved focal gene/population coefficients and intervals, alongside the unchanged donor/conditional-curve evidence. Figure3 uses `clinical_anatomical_views_20261007.py` for both complete PsychAD clinical target routes, all50 SEA-AD regional readings, zero-inclusive source sampling and joint marker profiles. Figure5 uses the preserved reader module with all31 population rows by136 donor columns, two adjacent mean columns, all67 proteins and measured VGF. The portable original and revised display bundles are separately hash-bound; all scientific values and old render records are preserved. `reader_supplement_20261007.py` supplies S2's native composition, unpooled gene estimates and regional markers.

`framework_blood_bridge_time_20261006.py` retains Figures4 and6: five-assay overlap and neural/standalone applications, historical-rate predictions and separate level/history/draw-time/post-draw protocols. `six_figure_support_20261006.py` supplies S1's distinct missing-q marks and S4 input controls; `biological_story_views.py` supplies S3. `temporal_blood_support_20261007.py` replaces S6A's diagnosis display with the verified existing blood-score/historical-decline correspondence, preserving B/C's clinical references. All ordinary paths read saved evidence without scientific fitting.

Ordinary RNA rendering reads the verified observed-array cache under `outputs/canonical/manuscript_figures/six_figure_display/rna_timing/`. Reconstruction is a separate explicit command using the original adjustment and correlation functions. Cache absence refuses plotting rather than launching reconstruction. The transcript panel decomposes the original Pearson gap algebraically and supplies no new gene-wise test.

Supplementary Figure 3C's regional matrix uses `fig4_alt_c.matrix()`: the existing producer's exact leave-one-cell-type contrast of observed-minus-saved-shuffled attribution rank agreement. It reads saved attribution traces and asserts the regional means against their stored summary. Recorded source files retain the complete 31-population, two-operation, four-run attention summaries. The saved data contain separate query and platform marginals; no joint cell-type-by-platform tensor is manufactured.

`empirical_views.py` supplies source-bound display helpers, including native annotation mixtures in ternary coordinates and stored gene-method evidence. The gene panel displays a declared selection; the complete 148,335-pair evidence is retained in supplementary Table S3 and its full-precision CSV. Selected and omitted analysis families are recorded in `docs/manuscript/findings_selection.json`. Raw foundation-versus-full-model comparison panels are excluded from the current portfolio.

Figure 1 uses the authoritative `figure1_geometry.json` through `figure1_design.py`, the HTML wrapper `figure1_framework.html`, and `figure1_html.py`. Three panels show A) Inputs, combining cohort anatomy, existing provider UMAPs and actual brain/blood matrices in a compact 2×2 arrangement; B) Model; and C) schematic readouts without study estimates. Brain matrices use the full nonwhite `lajolla_r` scale with qualitative Low/High labels. Blood features retain the centred PuOr display; lipids, oxylipins and metabolites appear as three offset sheets. Vertical Populations/Nuclei labels identify the matrix axes. All fifteen picture assets and their coordinate/matrix sources are byte-bound in `framework_display/figure1_assets_distinct_entorhinal_20261007/`. Medial cutaways show one right hemisphere with coloured sampled-region proxies, seventeen short region labels and leaders, and a strong outer outline. Region labels and boundaries preserve identity in grayscale and colour-vision-deficiency proofs. Whole proxy meshes remain projected in the cutaway so lateral cortical coverage is visible. ROSMAP combines original DLPFC and the 111-donor multiregion resource across six broad brain regions; original BA9 and BA10 source samples share the prefrontal group and remain distinguished in Methods. Provider UMAPs are reused without fitting or alignment; the ROSMAP UMAP covers the multiregion source. One local arrow connects the model output. The explicit anatomy-label producer is `scripts/audit/build_figure1_region_labels_20261007.py`; earlier one-time neutral anatomy builders document the preceding display.

Render Figure 1 and inspect the Word-width proof:

```bash
/home/bic/joonh/.local/bin/uv run --no-sync --quiet .venv/bin/python scripts/manuscript/figures/build_portfolio.py --main 1
```

Export a new editable PowerPoint explicitly:

```bash
/home/bic/joonh/.local/bin/uv run --no-sync --quiet .venv/bin/python scripts/manuscript/figures/export_figure1_pptx.py --out docs/manuscript/figure1_editable_copy.pptx
```

The exporter preserves text, shapes and arrows as native objects and embeds the fifteen source PNG assets. It refuses an existing destination unless `--overwrite` is supplied. Ordinary `--main 1` rendering never writes a PowerPoint, preserving subsequent author edits. The original `docs/manuscript/figure1_editable.pptx` is protected. The current design is delivered separately as `figure1_revised_20261007.pptx`; preceding revisions are preserved. Reproducible source changes belong in `figure1_geometry.json` and its validated asset bundle. The required Node path and Chrome executable are recorded in `figure1_html.py`. The browser exporter records genuine600-DPI PNG pHYs metadata with the pixel-preserving `png_resolution.mjs`; the helper is pinned in pre/post-capture provenance. Inspection HTML, Word-width PNG, geometry, DOM report and source bindings are retained beside the PNG/SVG. Failed browser layout checks leave prior figure outputs intact. Native PowerPoint open/render fidelity is checked separately.

`style.py` enforces the 7.25 by 9 inch plate ceiling, provides shared palettes and typography, checks out-of-frame objects and reports text overlaps. Current empirical panels omit redundant titles under the author's latest preference. Every plate requires visual review at its actual manuscript embedding size. Each figure decodes its local marks, colours, interval scopes and units; figure captions are at most 260 words under the author's explicit preference. Native Word pagination is assessed separately after embedding.

The master supplementary workbook contains Tables S1–S9 in first-mention order. S1 includes cohort demographics, input/scoring scopes and missingness; S3 holds complete gene evidence. S4 adds fifty regional model readings, source census/sampling, one hundred focal regional marker records, ten separately denominated Microglia controls, assignment-confidence summaries, and twenty PsychAD fold readings/four ensembles. The reporting builder retains the reviewed extensions on regeneration. The current publication flag requires the six-block extension from the SHA-bound `docs/manuscript/reader_refinement_table_blocks_20261007.json` bundle and accepts only its exact family-specific title. Ordinary bundle rendering opens no scientific model inputs and calculates no scores. The subsequent bound `reader_clinical_table_blocks_20261007.json` extension retains the qualified S2 note and source-specific protein/historical blood records in S5/S6, with both workbook stage hashes checked. A third reviewed stage, `enrich_reader_relabel_tables_20261008.py`, applies the SHA-bound `docs/manuscript/reader_relabel_table_edits_20261008.json` reader labels, four-decimal S7 values with the nested ResDec-MHE rows and the S8 column retirement after the clinical stage; it runs only when `publication_contract.json` sets `reader_relabel_20261008`, keeps S3 byte-exact and binds its input to the clinical candidate hash. Current display CSVs use the same map, while immutable named source-family CSVs preserve historical render input identities. Caption editorial overrides bind exact source and published text; a changed source caption refuses copying until reviewed.
