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

`biological_story_views.py` builds the empirical portfolio. Main Figure 2 aligns five-run expression-dependence costs, gene-consensus counts and donor-reassignment control status across the same populations. Figure 3 shows molecular identity and separate independent tissue comparisons. Figure 4 compares the full 31-population blood–brain RNA correspondence profiles with all 67 serum-to-brain-protein predictions. Figure 5 shows blood-input models and the recorded population/platform attention marginals. Figure 6 connects held-out cognitive level to timing, matched historical comparisons and the separately defined post-draw analyses.

Supplementary Figure 3C's regional matrix uses `fig4_alt_c.matrix()`: the existing producer's exact leave-one-cell-type contrast of observed-minus-saved-shuffled attribution rank agreement. It reads saved attribution traces and asserts the regional means against their stored summary. Recorded source files retain the complete 31-population, two-operation, four-run attention summaries. The saved data contain separate query and platform marginals; no joint cell-type-by-platform tensor is manufactured.

`empirical_views.py` supplies source-bound display helpers, including native annotation mixtures in ternary coordinates and stored gene-method evidence. The gene panel displays a declared selection; the complete 148,335-pair evidence is retained in supplementary Table S2 and its full-precision CSV. Selected and omitted analysis families are recorded in `docs/manuscript/findings_selection.json`. Raw foundation-versus-full-model comparison panels are excluded from the current portfolio.

Figure 1 uses one native geometry in `figure1_design.py`, the HTML wrapper `figure1_framework.html`, and `figure1_html.py`. Its four panels show molecular inputs, the integrated foundation/neural architecture, biological questions and independent cohorts. The alternative blood encoder and combined-input routes follow their separately trained implementations. Four named BioRender slots identify brain, blood tube, donor/context and cell artwork Joon will supply. Official SEA-AD/PsychAD marks, cropped measured expression inputs and real provider-stored atlas layouts are source-bound in `outputs/canonical/manuscript_figures/figure1_assets/asset_sources.json`. Atlas illustrations reuse coordinates and retain separate cohort layouts; routine rendering uses the validated compact assets.

Render Figure 1 and inspect the Word-width proof:

```bash
/home/bic/joonh/.local/bin/uv run --no-sync --quiet .venv/bin/python scripts/manuscript/figures/build_portfolio.py --main 1
```

Export a new editable PowerPoint explicitly:

```bash
/home/bic/joonh/.local/bin/uv run --no-sync --quiet .venv/bin/python scripts/manuscript/figures/export_figure1_pptx.py --out docs/manuscript/figure1_editable_copy.pptx
```

The exporter preserves text, shapes and arrows as native objects and embeds the seven source PNG assets. It refuses an existing destination unless `--overwrite` is supplied. Ordinary `--main 1` rendering never writes a PowerPoint, preserving subsequent author edits. For author customization, edit `docs/manuscript/figure1_editable.pptx`; reproducible source changes belong in `figure1_design.py` and its validated asset bundle. The required Node path and Chrome executable are recorded in `figure1_html.py`. Inspection HTML, Word-width PNG, geometry, DOM report and source bindings are retained beside the PNG/SVG. Failed browser layout checks leave prior figure outputs intact. Native PowerPoint open/render fidelity is checked separately.

`style.py` enforces the 7.25 by 9 inch plate ceiling, forbids panel titles, checks out-of-frame objects and reports text overlaps. Every plate requires visual review at its actual manuscript embedding size. Each figure decodes its local marks, colours, interval scopes and units; figure captions are at most 260 words under the author's explicit preference. Native Word pagination is assessed separately after embedding.
