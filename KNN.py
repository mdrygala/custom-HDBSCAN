from dataclasses import dataclass
import torch
from typing import Optional, Callable, Tuple, List
import faiss
from scipy.spatial.distance import cdist
import math
import matplotlib.pyplot as plt
import numpy as np


###need to add neighbours function for cross distances.

class KNN_Methods:
    def __init__(
        self,
        metric: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        verbose: bool = False,
        chunk_size: int = 512
    ):
        self.metric = metric
        self.verbose = verbose
        self.chunk_size = chunk_size




    def _pairwise_distances(
        self, X: np.ndarray,  Y: np.ndarray, log_var_X: Optional[np.ndarray] = None, log_var_Y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute pairwise distances between two datasets X (n samples) and Y (m samples).
        """

        if self.metric is not None:
            return self.metric(X, Y, log_var_X=log_var_X, log_var_Y=log_var_Y)
        else:
            return cdist(X, Y, metric="euclidean").astype(np.float32)  # L2 distance

    def _knn(self, X: np.ndarray, k:int, log_var: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        
        """
        Compute k-nearest neighbors for each point in X using batched pairwise distance computation.

        """

        n = X.shape[0]
        if k < 1:
            raise ValueError("k must be >= 1")
        if k > n - 1:
            raise ValueError("k must be <= n-1 for self-kNN (excluding self).")
        knn_dist = np.empty((n, k), dtype=np.float32)
        knn_idx  = np.empty((n, k), dtype=np.int64)


        for start in range(0, n, self.chunk_size):
            end = min(start + self.chunk_size, n)
            X_chunk = X[start:end] # shape (chunk_size, d)
            log_var_chunk = log_var[start:end] if log_var is not None else None

            distances = self._pairwise_distances(X_chunk, X, log_var_X=log_var_chunk, log_var_Y=log_var) # shape (chunk_size, n)

            # Ignore self-distances by setting them to infinity
            rows = np.arange(end - start)        # [0, 1, ..., chunk_size-1]
            distances[rows, rows + start] = np.inf


            idx_part = np.argpartition(distances, kth=k-1, axis=1)[:, :k]
            dist_part = np.take_along_axis(distances, idx_part, axis=1)



            order = np.argsort(dist_part, axis=1)                   # (m, k)
            dist_sorted = np.take_along_axis(dist_part, order, axis=1)
            idx_sorted  = np.take_along_axis(idx_part, order, axis=1)

            knn_dist[start:end] = dist_sorted
            knn_idx[start:end]  = idx_sorted

        return knn_dist, knn_idx



    def _knn_faiss(self, X: np.ndarray, k:int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute k-nearest neighbors using FAISS (exact L2).
        
        """
        X = np.asarray(X, dtype=np.float32)
        n, d = X.shape

        index = faiss.IndexFlatL2(d) 

        index.add(X)
        dist, idx = index.search(X, k + 1)  # queries = X itself here

        knn_dist2 = np.empty((n, k), dtype=np.float32)
        knn_idx   = np.empty((n, k), dtype=np.int64)

        for i in range(n):
            row = idx[i]
            # find first occurrence of self index i (robust to duplicates / ties)
            self_pos = np.where(row == i)[0]
            if self_pos.size > 0:
                p = self_pos[0]
                # take all except that position, keep the first k
                keep_idx = np.concatenate([np.arange(0, p), np.arange(p+1, k+1)])
            else:
                # no explicit self (rare) -> just take first k
                keep_idx = np.arange(0, k)
            knn_idx[i]   = row[keep_idx][:k]
            knn_dist2[i] = dist[i][keep_idx][:k]

        knn_dist = np.sqrt(knn_dist2, out=knn_dist2)

        return knn_dist, knn_idx

