"""onnxruntime without telemetry.

onnxruntime 1.32 sends telemetry by default (upstream docs/Privacy.md: a DNS lookup and an HTTPS
connection, and a persistent device id). The analysis runs offline, but development machines and
the AWS instances are online, so every import of onnxruntime in this repository goes through
``load()``, which calls ``onnxruntime.disable_telemetry_events()`` before the first session
is created.
"""

from __future__ import annotations


def load():
    """Import onnxruntime with its telemetry switched off; returns the module."""
    import onnxruntime as ort

    off = getattr(ort, "disable_telemetry_events", None)
    if off is not None:
        off()
    return ort
