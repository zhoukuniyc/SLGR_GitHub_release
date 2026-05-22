from __future__ import annotations

import numpy as np


def confusion_to_adjacency(confusion: np.ndarray, direction_mix: float = 0.0) -> np.ndarray:
    confusion = np.asarray(confusion, dtype=np.float64)
    direction_mix = float(direction_mix)
    if not (0.0 <= direction_mix <= 1.0):
        raise ValueError("graph_direction_mix must be in [0, 1].")
    row_sums = confusion.sum(axis=1, keepdims=True)
    transition = np.divide(
        confusion,
        row_sums,
        out=np.zeros_like(confusion, dtype=np.float64),
        where=row_sums > 0.0,
    )
    symmetric = 0.5 * (transition + transition.T)
    adjacency = (1.0 - direction_mix) * symmetric + direction_mix * transition
    np.fill_diagonal(adjacency, 1.0)
    return np.clip(adjacency, 0.0, 1.0)


def prepare_label_graph(adjacency: np.ndarray, loss_config: dict) -> np.ndarray:
    topk_value = loss_config.get("graph_topk", None)
    topk = None if topk_value in {None, "none", "None"} else int(topk_value)
    power_value = loss_config.get("graph_power", 1.0)
    power = 1.0 if power_value in {None, "none", "None"} else float(power_value)
    identity_weight_value = loss_config.get("graph_identity_weight", None)
    identity_weight = None if identity_weight_value in {None, "none", "None"} else float(identity_weight_value)

    adjacency = np.asarray(adjacency, dtype=np.float64)
    adjacency = np.clip(adjacency, 0.0, None)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError(f"Expected square adjacency, got shape {adjacency.shape}.")
    if power <= 0.0:
        raise ValueError("graph_power must be positive.")

    if identity_weight is None and topk is None and np.isclose(power, 1.0):
        return row_normalize(adjacency)

    num_classes = adjacency.shape[0]
    off_diagonal = adjacency.copy()
    np.fill_diagonal(off_diagonal, 0.0)

    if not np.isclose(power, 1.0):
        off_diagonal = np.power(off_diagonal, power)

    if topk is not None and topk > 0:
        off_diagonal = topk_symmetric(off_diagonal, topk=topk)
    elif topk == 0:
        off_diagonal = np.zeros_like(off_diagonal)

    off_diagonal = row_normalize_allow_zero(off_diagonal)

    if identity_weight is None:
        graph = off_diagonal.copy()
        np.fill_diagonal(graph, 1.0)
        return row_normalize(graph)

    if not (0.0 <= identity_weight <= 1.0):
        raise ValueError("graph_identity_weight must be in [0, 1].")
    identity = np.eye(num_classes, dtype=np.float64)
    graph = identity_weight * identity + (1.0 - identity_weight) * off_diagonal
    return row_normalize(graph)


def topk_symmetric(matrix: np.ndarray, topk: int) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    topk = min(max(int(topk), 0), max(matrix.shape[1] - 1, 0))
    if topk == 0:
        return np.zeros_like(matrix)

    mask = np.zeros_like(matrix, dtype=bool)
    for row_index, row in enumerate(matrix):
        positive_indices = np.flatnonzero(row > 0.0)
        if len(positive_indices) == 0:
            continue
        sorted_indices = positive_indices[np.argsort(row[positive_indices])[-topk:]]
        mask[row_index, sorted_indices] = True
    mask = mask | mask.T
    return np.where(mask, matrix, 0.0)


def row_normalize_allow_zero(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    row_sums = matrix.sum(axis=1, keepdims=True)
    return np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_sums > 0.0,
    )


def row_normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    matrix = np.clip(matrix, 0.0, None)
    row_sums = matrix.sum(axis=1, keepdims=True)
    return np.divide(
        matrix,
        row_sums,
        out=np.eye(matrix.shape[0], dtype=np.float64),
        where=row_sums > 0.0,
    )
