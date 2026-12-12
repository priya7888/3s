"""
Step F: Weak Signal Correlation Engine Orchestrator.
Ties together:
  A. Entity Extraction
  B. Semantic Candidate Retrieval (all-MiniLM-L6-v2 + blocking)
  C. Pairwise Relationship Classification (non-cosine ML + structural guards)
  D. Dynamic NetworkX Graph & Bridge-Safe Community Discovery (arbitrary group size)
  E. Multi-Record Group-Level Hazard Inference (multi-label + rules)
  F. Structured 13-Field Weak Signal Reports across High / Medium / Low confidence
"""

from typing import Any, Dict, List

from .entity_extractor import extract_batch_entities
from .candidate_retriever import retrieve_candidate_pairs
from .relation_classifier import classify_pair_relationship, get_distilbert_status
from .graph_correlator import build_correlation_graph, discover_dynamic_groups
from .group_hazard_inferrer import infer_group_hazards


def _classify_confidence_tier(avg_edge_conf: float, n_records: int, has_sufficient_evidence: bool) -> str:
    if not has_sufficient_evidence:
        return "Low confidence"
    if avg_edge_conf >= 0.72 and n_records >= 3:
        return "High confidence"
    if avg_edge_conf >= 0.55:
        return "Medium confidence"
    return "Low confidence"


class WeakSignalCorrelationEngine:
    """Modular hybrid ML-based Weak Signal Correlation Engine."""

    def correlate(
        self,
        records: List[Dict[str, Any]],
        top_k: int = 12,
        use_embeddings: bool = True,
    ) -> Dict[str, Any]:
        if not records or len(records) < 2:
            return {
                "total_records_analyzed": len(records or []),
                "weak_signals_detected": 0,
                "weak_signals": [],
                "pipeline_metadata": {
                    "retrieval_backend": "none",
                    "distilbert_status": get_distilbert_status(),
                    "candidate_pairs_evaluated": 0,
                },
            }

        # Step A: NLP & Entity Extraction
        entities = extract_batch_entities(records)

        # Step B: Candidate Retrieval (embeddings + blocking)
        candidate_pairs, retrieval_backend = retrieve_candidate_pairs(
            entities, top_k=top_k, use_embeddings=use_embeddings
        )

        # Step C: Pairwise Relationship Classification
        validated_edges: List[Dict[str, Any]] = []
        rel_model_status = "untrained_fallback"
        for idx_a, idx_b, ret_sim in candidate_pairs:
            rel = classify_pair_relationship(entities[idx_a], entities[idx_b])
            rel_model_status = rel.get("model_status", rel_model_status)
            validated_edges.append({
                "idx_a": idx_a,
                "idx_b": idx_b,
                "retrieval_similarity": round(ret_sim, 4),
                **rel,
            })

        # Step D: Dynamic NetworkX Graph & Arbitrary-Size Group Discovery
        graph = build_correlation_graph(entities, validated_edges)
        raw_groups = discover_dynamic_groups(graph, min_group_size=2)

        # Step E & F: Multi-Record Hazard Inference & 13-Field Output
        weak_signals: List[Dict[str, Any]] = []
        confidence_counts = {"High confidence": 0, "Medium confidence": 0, "Low confidence": 0}

        for ws_idx, grp in enumerate(raw_groups, start=1):
            node_indices = grp["node_indices"]
            grp_entities = [entities[i] for i in node_indices]
            grp_edges = grp["edges"]

            hazard_info = infer_group_hazards(grp_entities, grp_edges)
            has_ev = hazard_info["has_sufficient_evidence"]
            conf_tier = _classify_confidence_tier(
                grp["avg_edge_confidence"], len(grp_entities), has_ev
            )
            confidence_counts[conf_tier] += 1

            hazards_list = hazard_info["hazards"]
            primary_hazard = hazards_list[0]
            locations = sorted({e["location"] for e in grp_entities if e.get("location")})
            loc_suffix = f" ({', '.join(locations[:2])})" if locations else ""
            title = (
                f"Potential {primary_hazard}{loc_suffix}"
                if has_ev
                else f"Low-Evidence Observation Cluster{loc_suffix}"
            )

            # Build readable explanation of how records are connected
            rel_summary_parts = []
            for e in grp_edges[:6]:
                rel_summary_parts.append(
                    f"{e['source_id']} ↔ {e['target_id']} [{e['relation_type']} ({e['confidence']:.0%}): {e['supporting_evidence']}]"
                )
            explanation = (
                f"Discovered {len(grp_entities)} connected safety records forming a dynamic graph cluster "
                f"(avg relationship confidence {grp['avg_edge_confidence']:.0%}). "
                f"Key links: {'; '.join(rel_summary_parts)}."
            )

            all_evidence = list(dict.fromkeys(
                hazard_info["supporting_evidence"]
                + [e["supporting_evidence"] for e in grp_edges if e.get("supporting_evidence")]
            ))

            weak_signals.append({
                "weak_signal_id": f"WS-ML-{ws_idx:03d}",
                "potential_hazard_title": title,
                "potential_severity": hazard_info["severity"],
                "confidence_level": conf_tier,
                "confidence_score": grp["avg_edge_confidence"],
                "connected_record_count": len(grp_entities),
                "original_record_ids": [e["record_id"] for e in grp_entities],
                "original_sentences": [
                    {"record_id": e["record_id"], "sentence": e["sentence"]}
                    for e in grp_entities
                ],
                "identified_relationships": grp_edges,
                "connection_explanation": explanation,
                "combined_potential_hazard": hazards_list,
                "supporting_evidence": all_evidence,
                "recommended_preventive_actions": hazard_info["preventive_actions"],
                "human_validation_status": "Pending Human Validation",
                "extracted_entities": grp_entities,
                "ml_hazard_probabilities": hazard_info["ml_probabilities"],
            })

        return {
            "total_records_analyzed": len(records),
            "weak_signals_detected": len(weak_signals),
            "confidence_breakdown": confidence_counts,
            "weak_signals": weak_signals,
            "pipeline_metadata": {
                "retrieval_backend": retrieval_backend,
                "relation_model_status": rel_model_status,
                "distilbert_status": get_distilbert_status(),
                "candidate_pairs_evaluated": len(candidate_pairs),
                "validated_graph_edges": graph.number_of_edges(),
            },
        }


def correlate_safety_records(
    records: List[Dict[str, Any]],
    top_k: int = 12,
    use_embeddings: bool = True,
) -> Dict[str, Any]:
    """Convenience functional wrapper around WeakSignalCorrelationEngine."""
    return WeakSignalCorrelationEngine().correlate(
        records=records, top_k=top_k, use_embeddings=use_embeddings
    )
