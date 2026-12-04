"""Built-in audit checks. Importing this package registers them in `ml.audit.registry.REGISTRY`."""

from ml.audit.checks import leakage

__all__ = ["leakage"]
