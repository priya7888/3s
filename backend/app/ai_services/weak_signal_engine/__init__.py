"""
Modular AI/ML-Based Weak Signal Correlation Engine.

Architecture:
  A. entity_extractor      - NLP & structured entity extraction per observation
  B. candidate_retriever   - SentenceTransformer (all-MiniLM-L6-v2) + blocking candidate retrieval
  C. relation_classifier   - Pairwise safety relationship classifier (with hard-negative awareness)
  D. graph_correlator      - NetworkX dynamic graph & community-validated grouping (no size cap)
  E. group_hazard_inferrer - Multi-label group-level emerging hazard inference
  F. engine                - End-to-end orchestrator returning 13-field Weak Signal Reports
"""

from .engine import WeakSignalCorrelationEngine, correlate_safety_records

__all__ = ["WeakSignalCorrelationEngine", "correlate_safety_records"]
