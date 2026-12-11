"""Deterministic drawing-QA generator (draft demo).

One semantic building model (``Plan``) -> (1) a rendered drawing sheet with
controllable scale / text size / density, (2) a semantic SVG ground truth for
the render reward, and (3) templated questions whose answers are computed by
rules from the model (never read back from the image).

Sources: ``synth_plan`` (procedural office floor, any size/density) and
``ifc_plan`` (public IFC models via ifcopenshell, e.g. the buildingSMART
Duplex). See docs/qagen_sources.md.
"""
from .model import Plan, Room, Door, Window, Symbol  # noqa: F401
