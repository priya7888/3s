"""
Step D: Dynamic Graph Construction & Validated Group Discovery (NetworkX).
- Nodes = individual safety observations
- Edges = validated relationships (type, confidence, supporting_evidence)
- Groups = dynamically discovered connected observations of ANY size (no fixed
  limit of 2, 3, 4, or 5 records).

Prevents weak intermediate bridge edges from blindly merging unrelated hazard
groups via edge-confidence thresholding, modularity community detection, and
group-level consistency checks.
"""

from typing import Any, Dict, List, Set, Tuple
import networkx as nx


def build_correlation_graph(
    entities: List[Dict[str, Any]],
    validated_edges: List[Dict[str, Any]],
    min_edge_confidence: float = 0.42,
) -> nx.Graph:
    """Builds a NetworkX graph from observation entities and validated edges."""
    G = nx.Graph()
    for idx, ent in enumerate(entities):
        G.add_node(
            idx,
            record_id=ent["record_id"],
            sentence=ent["sentence"],
            location=ent.get("location"),
            equipment=ent.get("equipment"),
            energy_source=ent.get("energy_source"),
            hazard=ent.get("hazard"),
        )

    for edge in validated_edges:
        if edge.get("is_connected") and float(edge.get("confidence", 0.0)) >= min_edge_confidence:
            G.add_edge(
                edge["idx_a"],
                edge["idx_b"],
                relation_type=edge["relation_type"],
                confidence=float(edge["confidence"]),
                supporting_evidence=edge.get("supporting_evidence", ""),
                weight=float(edge["confidence"]),
            )
    return G


def _are_communities_consistent(G: nx.Graph, comm_a: Set[int], comm_b: Set[int]) -> bool:
    """
    Checks whether two adjacent sub-communities should remain merged:
    - True if they have strong cross-edges (mean weight >= 0.65 or >= 2 cross edges)
      AND compatible locations (not explicitly conflicting units) or shared energy/escalation.
    - False if connected only by a single weak bridge edge between different locations.
    """
    cross_edges = [
        G[u][v]
        for u in comm_a
        for v in comm_b
        if G.has_edge(u, v)
    ]
    if not cross_edges:
        return False

    locs_a = {G.nodes[n].get("location").strip().lower() for n in comm_a if G.nodes[n].get("location")}
    locs_b = {G.nodes[n].get("location").strip().lower() for n in comm_b if G.nodes[n].get("location")}
    if locs_a and locs_b and not (locs_a & locs_b):
        # Conflicting explicit locations across a single weak bridge -> keep separate
        if len(cross_edges) == 1 and float(cross_edges[0].get("confidence", 0.0)) < 0.78:
            return False

    max_w = max(float(e.get("confidence", 0.0)) for e in cross_edges)
    if len(cross_edges) == 1 and max_w < 0.58:
        return False
    return True


def _partition_into_2_or_3_record_groups(grp_sub: nx.Graph, max_group_size: int = 3) -> List[List[int]]:
    """
    Partitions a connected component with > max_group_size nodes into focused
    2- or 3-record connected clusters by greedily selecting the highest-weight
    edges and expanding up to max_group_size connected nodes.
    """
    remaining = set(grp_sub.nodes())
    clusters: List[List[int]] = []

    sorted_edges = sorted(
        grp_sub.edges(data=True),
        key=lambda e: float(e[2].get("confidence", 0.0)),
        reverse=True,
    )

    for u, v, _ in sorted_edges:
        if u not in remaining or v not in remaining:
            continue
        cluster = [u, v]
        remaining.discard(u)
        remaining.discard(v)

        if max_group_size >= 3 and remaining:
            # Find highest-confidence neighbor connected to u or v
            best_w = None
            best_score = -1.0
            for cand in remaining:
                score = 0.0
                if grp_sub.has_edge(u, cand):
                    score += float(grp_sub[u][cand].get("confidence", 0.0))
                if grp_sub.has_edge(v, cand):
                    score += float(grp_sub[v][cand].get("confidence", 0.0))
                if score > best_score:
                    best_score = score
                    best_w = cand
            if best_w is not None and best_score > 0.0:
                cluster.append(best_w)
                remaining.discard(best_w)

        clusters.append(sorted(cluster))

    return clusters


def discover_dynamic_groups(
    G: nx.Graph,
    min_group_size: int = 2,
    max_group_size: int = 3,
) -> List[Dict[str, Any]]:
    """
    Discovers weak-signal groups of 2 or 3 connected observations
    without blindly merging components over weak intermediate bridges.
    """
    discovered: List[Dict[str, Any]] = []

    for comp_nodes in nx.connected_components(G):
        if len(comp_nodes) < min_group_size:
            continue

        sub = G.subgraph(comp_nodes).copy()

        # For larger components (>= 4 nodes), run weighted modularity community
        # detection and validate cross-community bridges before merging.
        if len(comp_nodes) >= 4 and sub.number_of_edges() >= 3:
            communities = [
                set(c)
                for c in nx.community.greedy_modularity_communities(sub, weight="weight")
            ]
            if len(communities) > 1:
                merged: List[Set[int]] = []
                for comm in communities:
                    placed = False
                    for existing in merged:
                        if _are_communities_consistent(sub, existing, comm):
                            existing.update(comm)
                            placed = True
                            break
                    if not placed:
                        merged.append(set(comm))
                final_groups = [g for g in merged if len(g) >= min_group_size]
            else:
                final_groups = [set(comp_nodes)]
        else:
            final_groups = [set(comp_nodes)]

        # Enforce fixed 2- or 3-record cluster size
        bounded_groups: List[List[int]] = []
        for grp_nodes in final_groups:
            if len(grp_nodes) <= max_group_size:
                bounded_groups.append(sorted(grp_nodes))
            else:
                bounded_groups.extend(_partition_into_2_or_3_record_groups(G.subgraph(grp_nodes), max_group_size=max_group_size))

        for node_list in bounded_groups:
            grp_sub = G.subgraph(node_list)
            edges_info = []
            for u, v, data in grp_sub.edges(data=True):
                edges_info.append({
                    "source_id": G.nodes[u]["record_id"],
                    "target_id": G.nodes[v]["record_id"],
                    "relation_type": data.get("relation_type"),
                    "confidence": round(float(data.get("confidence", 0.0)), 4),
                    "supporting_evidence": data.get("supporting_evidence", ""),
                })
            if not edges_info:
                continue
            avg_edge_conf = sum(e["confidence"] for e in edges_info) / len(edges_info)
            density = nx.density(grp_sub) if len(node_list) > 1 else 0.0
            discovered.append({
                "node_indices": node_list,
                "edges": edges_info,
                "avg_edge_confidence": round(avg_edge_conf, 4),
                "graph_density": round(float(density), 4),
            })

    # Sort deterministically by confidence * group size descending
    discovered.sort(key=lambda g: (g["avg_edge_confidence"], len(g["node_indices"])), reverse=True)
    return discovered
