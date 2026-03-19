"""
Graph Features
===============
Extract network-level features from the transaction graph using NetworkX.

Features are computed per-account (node-level) and capture:
    - Centrality: degree, PageRank, betweenness
    - Community: Louvain community, size, inter-community ratio
    - Neighbourhood: counterparty diversity, clustering coefficient
    - Suspicion propagation: % of neighbours flagged as fraud
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from rich.console import Console

console = Console()


def build_transaction_graph(df: pd.DataFrame):
    """
    Build a directed, weighted NetworkX graph from transaction data.

    Nodes: accounts (sender_id, receiver_id)
    Edges: transactions (weight = total amount, count = num transactions)

    Args:
        df: Transaction DataFrame with sender_id, receiver_id, amount, is_fraud.

    Returns:
        nx.DiGraph with edge attributes.
    """
    import networkx as nx

    G = nx.DiGraph()

    # Aggregate edges: sum amounts, count transactions per (sender, receiver) pair
    edge_data = (
        df.groupby(["sender_id", "receiver_id"])
        .agg(
            total_amount=("amount", "sum"),
            tx_count=("amount", "count"),
            avg_amount=("amount", "mean"),
            max_amount=("amount", "max"),
            fraud_count=("is_fraud", "sum"),
        )
        .reset_index()
    )

    for _, row in edge_data.iterrows():
        G.add_edge(
            row["sender_id"],
            row["receiver_id"],
            total_amount=row["total_amount"],
            tx_count=row["tx_count"],
            avg_amount=row["avg_amount"],
            max_amount=row["max_amount"],
            fraud_count=row["fraud_count"],
        )

    console.print(
        f"  Graph: {G.number_of_nodes():,} nodes, "
        f"{G.number_of_edges():,} edges"
    )
    return G


def compute_centrality_features(G) -> pd.DataFrame:
    """
    Compute centrality metrics for each node in the graph.

    Features:
        - in_degree: Number of incoming edges
        - out_degree: Number of outgoing edges
        - total_degree: in_degree + out_degree
        - degree_ratio: out_degree / (in_degree + 1)
        - pagerank: PageRank score
        - betweenness: Betweenness centrality (sampled for large graphs)
    """
    import networkx as nx

    nodes = list(G.nodes())

    # Degree metrics
    in_deg = dict(G.in_degree())
    out_deg = dict(G.out_degree())

    # PageRank
    try:
        pagerank = nx.pagerank(G, max_iter=100, tol=1e-06)
    except Exception:
        pagerank = {n: 1.0 / len(nodes) for n in nodes}

    # Betweenness centrality (sample for large graphs)
    if len(nodes) > 5000:
        # Approximate with k random nodes
        betweenness = nx.betweenness_centrality(G, k=min(500, len(nodes)))
    else:
        betweenness = nx.betweenness_centrality(G)

    records = []
    for node in nodes:
        ind = in_deg.get(node, 0)
        outd = out_deg.get(node, 0)
        records.append({
            "account_id": node,
            "in_degree": ind,
            "out_degree": outd,
            "total_degree": ind + outd,
            "degree_ratio": outd / (ind + 1),
            "pagerank": pagerank.get(node, 0),
            "betweenness": betweenness.get(node, 0),
        })

    return pd.DataFrame(records)


def compute_community_features(G) -> pd.DataFrame:
    """
    Community detection using Louvain algorithm on undirected projection.

    Features:
        - community_id: Louvain community label
        - community_size: Number of nodes in the same community
        - inter_community_ratio: Fraction of edges going to other communities
    """
    import networkx as nx

    # Louvain requires undirected graph
    G_undirected = G.to_undirected()

    try:
        from networkx.algorithms.community import louvain_communities

        communities = louvain_communities(G_undirected, seed=42)
        # Convert to node → community_id mapping
        node_to_community = {}
        community_sizes = {}
        for cid, members in enumerate(communities):
            for node in members:
                node_to_community[node] = cid
            community_sizes[cid] = len(members)
    except Exception:
        # Fallback: each node is its own community
        node_to_community = {n: i for i, n in enumerate(G.nodes())}
        community_sizes = {i: 1 for i in range(len(G.nodes()))}

    # Compute inter-community edge ratio per node
    records = []
    for node in G.nodes():
        my_community = node_to_community.get(node, -1)
        neighbors = list(G.successors(node)) + list(G.predecessors(node))
        if len(neighbors) > 0:
            inter_community = sum(
                1 for n in neighbors
                if node_to_community.get(n, -1) != my_community
            )
            inter_ratio = inter_community / len(neighbors)
        else:
            inter_ratio = 0.0

        records.append({
            "account_id": node,
            "community_id": my_community,
            "community_size": community_sizes.get(my_community, 1),
            "inter_community_ratio": inter_ratio,
        })

    return pd.DataFrame(records)


def compute_neighbourhood_features(G) -> pd.DataFrame:
    """
    Neighbourhood statistics for each node.

    Features:
        - unique_counterparties: Total distinct connected accounts
        - avg_neighbour_degree: Average degree of connected nodes
        - clustering_coefficient: Local clustering coefficient
        - fraud_neighbour_count: Neighbours connected by fraud edges
        - fraud_neighbour_ratio: fraud_neighbour_count / total neighbours
    """
    import networkx as nx

    G_undirected = G.to_undirected()

    # Average neighbour degree
    avg_nbr_deg = nx.average_neighbor_degree(G_undirected)

    # Clustering coefficient
    clustering = nx.clustering(G_undirected)

    records = []
    for node in G.nodes():
        successors = set(G.successors(node))
        predecessors = set(G.predecessors(node))
        all_neighbours = successors | predecessors

        # Count fraud-connected neighbours
        fraud_nbr = 0
        for nbr in all_neighbours:
            # Check outgoing edges
            edge_data = G.get_edge_data(node, nbr)
            if edge_data and edge_data.get("fraud_count", 0) > 0:
                fraud_nbr += 1
                continue
            # Check incoming edges
            edge_data = G.get_edge_data(nbr, node)
            if edge_data and edge_data.get("fraud_count", 0) > 0:
                fraud_nbr += 1

        total_nbrs = len(all_neighbours)
        records.append({
            "account_id": node,
            "unique_counterparties": total_nbrs,
            "avg_neighbour_degree": avg_nbr_deg.get(node, 0),
            "clustering_coefficient": clustering.get(node, 0),
            "fraud_neighbour_count": fraud_nbr,
            "fraud_neighbour_ratio": fraud_nbr / max(total_nbrs, 1),
        })

    return pd.DataFrame(records)


def extract_all_graph_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build transaction graph and extract all graph features.

    Returns a DataFrame indexed by account_id with all graph features.
    This should be merged with the transaction DataFrame via sender_id
    and receiver_id.

    Args:
        df: Transaction DataFrame.

    Returns:
        DataFrame with columns: account_id + all graph features.
    """
    console.print("[bold]🕸️  Extracting graph features...[/]")

    G = build_transaction_graph(df)

    centrality = compute_centrality_features(G)
    console.print("  ✓ Centrality features (PageRank, betweenness)")

    community = compute_community_features(G)
    console.print("  ✓ Community features (Louvain)")

    neighbourhood = compute_neighbourhood_features(G)
    console.print("  ✓ Neighbourhood features (clustering, fraud propagation)")

    # Merge all graph features
    graph_features = centrality.merge(community, on="account_id", how="outer")
    graph_features = graph_features.merge(neighbourhood, on="account_id", how="outer")

    console.print(f"  Total graph features: {len(graph_features.columns) - 1}")

    return graph_features


def merge_graph_features_with_transactions(
    df: pd.DataFrame,
    graph_features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge graph features into the transaction DataFrame.

    Adds sender_* and receiver_* prefixed graph features.
    """
    # Merge for sender
    sender_features = graph_features.add_prefix("sender_graph_")
    sender_features = sender_features.rename(
        columns={"sender_graph_account_id": "sender_id"}
    )
    df = df.merge(sender_features, on="sender_id", how="left")

    # Merge for receiver
    receiver_features = graph_features.add_prefix("receiver_graph_")
    receiver_features = receiver_features.rename(
        columns={"receiver_graph_account_id": "receiver_id"}
    )
    df = df.merge(receiver_features, on="receiver_id", how="left")

    # Fill NaN graph features with 0 (new accounts with no graph history)
    graph_cols = [c for c in df.columns if "graph_" in c]
    df[graph_cols] = df[graph_cols].fillna(0)

    return df
