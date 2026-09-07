import numpy as np
import torch
from torch_geometric.data import Data


# ============================================================
# Configuration
# ============================================================

MFCC_DIM = 20
CHROMA_DIM = 12
NODE_FEATURE_DIM = MFCC_DIM + CHROMA_DIM


# ============================================================
# Cosine similarity
# ============================================================

def cosine_similarity(a, b):
    """
    Safe cosine similarity between two vectors.
    """

    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    denom = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denom <= 1e-12:
        return 0.0

    return float(
        np.dot(a, b) / denom
    )


# ============================================================
# Non-adjacent chroma similarities
# ============================================================

def get_nonadjacent_chroma_similarities(
    node_features
):
    """
    Return cosine similarities for all NON-ADJACENT
    segment pairs.

    Temporal neighbours are excluded because they already
    receive temporal edges.

    For 6 nodes this gives 10 possible non-adjacent pairs.
    """

    node_features = np.asarray(
        node_features,
        dtype=np.float32
    )

    if (
        node_features.ndim != 2
        or node_features.shape[1] != NODE_FEATURE_DIM
    ):
        raise ValueError(
            "Expected node feature matrix "
            f"(N, {NODE_FEATURE_DIM}), "
            f"got {node_features.shape}"
        )

    # Chroma occupies the final 12 dimensions
    chroma = node_features[:, MFCC_DIM:]

    similarities = []

    num_nodes = len(chroma)

    for i in range(num_nodes):
        for j in range(i + 2, num_nodes):

            similarity = cosine_similarity(
                chroma[i],
                chroma[j]
            )

            similarities.append(
                similarity
            )

    return np.asarray(
        similarities,
        dtype=np.float32
    )


# ============================================================
# Edge construction
# ============================================================

def build_edge_index(
    node_features,
    similarity_threshold
):
    """
    Build bidirectional graph edges:

    1. Temporal:
       i <-> i+1

    2. Segment-similarity:
       i <-> j when non-adjacent chroma cosine
       similarity > threshold.
    """

    node_features = np.asarray(
        node_features,
        dtype=np.float32
    )

    num_nodes = node_features.shape[0]

    edges = set()

    # --------------------------------------------------------
    # Temporal adjacency
    # --------------------------------------------------------

    for i in range(num_nodes - 1):

        edges.add((i, i + 1))
        edges.add((i + 1, i))

    # --------------------------------------------------------
    # Non-adjacent similarity edges
    # --------------------------------------------------------

    chroma = node_features[:, MFCC_DIM:]

    for i in range(num_nodes):

        # Start at i+2 so temporal neighbours are skipped
        for j in range(i + 2, num_nodes):

            similarity = cosine_similarity(
                chroma[i],
                chroma[j]
            )

            if similarity > similarity_threshold:

                edges.add((i, j))
                edges.add((j, i))

    if not edges:
        raise RuntimeError(
            "Graph contains no edges."
        )

    edges = sorted(edges)

    edge_index = torch.tensor(
        edges,
        dtype=torch.long
    ).t().contiguous()

    return edge_index


# ============================================================
# PyTorch Geometric graph
# ============================================================

def build_graph(
    node_features,
    similarity_threshold,
    labels=None,
    clip_id=None,
):
    """
    Create one PyTorch Geometric Data object.
    """

    node_features = np.asarray(
        node_features,
        dtype=np.float32
    )

    edge_index = build_edge_index(
        node_features,
        similarity_threshold
    )

    graph = Data(
        x=torch.tensor(
            node_features,
            dtype=torch.float32
        ),
        edge_index=edge_index
    )

    if labels is not None:

        graph.y = torch.tensor(
            labels,
            dtype=torch.float32
        )

    if clip_id is not None:
        graph.clip_id = str(clip_id)

    return graph


# ============================================================
# Graph statistics
# ============================================================

def graph_statistics(graph):
    """
    Return basic graph statistics.
    """

    return {
        "num_nodes": int(graph.num_nodes),
        "num_edges": int(graph.num_edges),
        "feature_dim": int(graph.x.shape[1]),
    }
