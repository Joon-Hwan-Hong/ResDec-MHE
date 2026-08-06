"""Post-hoc analysis and interpretability modules.

DELIBERATELY EMPTY OF IMPORTS. This package used to eagerly re-export 34 names from 11 submodules,
so importing ANYTHING under ``src.analysis`` first imported all of them and their closure. 243
modules in this repo import something under ``src.analysis.*``, and a submodule import executes this
file, so every one of them paid for the whole package to reach a single analyzer.

Import from the owning submodule instead::

    from src.analysis.cell_type_importance import CellTypeImportanceAnalyzer
    from src.analysis.uncertainty_analysis import compute_ece_regression

One name was never this package's to export: ``CALIBRATION_LEVELS`` lives in
``src.utils.statistics``, and the old re-export made ``src.analysis`` look like its home.

The same rule now holds for ``src.data``, ``src.models``, ``src.utils`` and ``src.visualization``: a
package does not re-export its submodules. One rule across all five, guarded by
``tests/unit/ops/test_data_package_stays_import_light.py``.
"""
