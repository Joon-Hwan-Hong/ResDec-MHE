"""Visualization and plotting modules.

DELIBERATELY EMPTY OF IMPORTS. This package used to eagerly re-export its submodules' public
names, which meant that importing ANYTHING under ``src.visualization`` first imported every
plotting module and its closure, matplotlib and seaborn included. 92 modules in this repo import
something under ``src.visualization.*``, and a submodule import executes this file, so all of them
paid for the whole package to reach one function.

Import from the owning submodule instead::

    from src.visualization.config import save_figure, setup_seaborn_style
    from src.visualization.attention_plots import plot_gene_gate_heatmap

The same rule now holds for ``src.data``, ``src.models``, ``src.utils`` and ``src.analysis``: a
package does not re-export its submodules. One rule across all five, guarded by
``tests/unit/ops/test_data_package_stays_import_light.py``.

CONVENTION FOR THE PLOTTING API, which the re-exports used to carry implicitly: all ``plot_*``
functions return matplotlib ``Figure`` objects, and the caller is responsible for ``plt.close(fig)``
after saving or displaying, to avoid leaking figures in batch contexts.
"""
