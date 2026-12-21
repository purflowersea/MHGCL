import numpy as np


def select_best_sampling_method(edge_index, rel_index):
    n_nodes = np.unique(edge_index).size
    n_edges = edge_index.shape[1]
    n_relations = np.unique(rel_index).size
    density = 2.0 * n_edges / (n_nodes * (n_nodes - 1)) if n_nodes > 1 else 0.0

    if n_relations >= 20:
        method = "probability"
    elif density < 0.001:
        method = "khop-subtree"
    else:
        method = "randomWalk"
    return method, n_relations, density
