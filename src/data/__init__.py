"""Data processing modules for cognitive resilience model.

DELIBERATELY EMPTY OF IMPORTS. This package used to re-export
``CognitiveResilienceDataModule`` eagerly, which meant that importing ANYTHING under
``src.data`` first imported the Lightning datamodule and its whole dependency closure.

Measured 2026-08-06: ``import src`` pulls 1 module, ``import src.data`` pulled **6020**,
including torch, pandas, scipy, sklearn, matplotlib and PIL. A feature loader has no need
of a plotting stack, and 204 modules in this repo import something from ``src.data.*`` and
were paying that cost at process start. It also put a subprocess ``--help`` smoke test
over its 60 s budget on a contended NFS mount.

The re-export had **zero** consumers: all fifteen real users already write
``from src.data.datamodule import CognitiveResilienceDataModule``, and nothing accessed it
as a package attribute. So this is a removal, not a lazy shim. A ``__getattr__`` here would
preserve an API that nobody uses, which is debt rather than compatibility.

Import submodules directly.
"""
