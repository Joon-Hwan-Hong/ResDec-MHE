"""Model components for the cognitive resilience architecture.

DELIBERATELY EMPTY OF IMPORTS. This package used to eagerly re-export its submodules'
names, so importing ANYTHING under ``src.models`` first imported all of them and their
closure. Measured 2026-08-06: ``import src.models`` pulled 1257 modules (torch), against
1 for ``import src``.

The re-exports had **zero** consumers. An AST scan over src/, scripts/ and tests/ found
no module importing a re-exported NAME from this package. The only
``from src.models import X`` lines name SUBMODULES, which Python resolves without any
help from here.
So this is a removal, not a lazy shim: a ``__getattr__`` would preserve an API nobody
uses, which is debt wearing the costume of compatibility.

Import submodules directly.
"""
