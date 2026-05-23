import numpy as np


class FAISSRetriever:
    """
    Top-k cosine similarity retrieval in data space.

    Implemented with pure numpy (inner product on L2-normalised vectors).
    Efficient enough for the datasets used in the paper (~16k–70k windows).
    """

    def __init__(self, xs: np.ndarray):
        xs = xs.astype(np.float32)
        norms = np.linalg.norm(xs, axis=1, keepdims=True)
        self.xs_norm = xs / (norms + 1e-8)   # (N, T) L2-normalised
        self.n = len(xs)

    def retrieve(
        self,
        queries: np.ndarray,
        k: int,
        exclude_self: bool = False,
        self_indices: np.ndarray = None,
    ) -> np.ndarray:
        """
        Args:
            queries      : (B, T) float32
            k            : number of neighbours to return
            exclude_self : remove the exact self-index from results
            self_indices : (B,) — dataset indices of each query
        Returns:
            indices: (B, k) int64
        """
        queries = queries.astype(np.float32)
        norms = np.linalg.norm(queries, axis=1, keepdims=True)
        q_norm = queries / (norms + 1e-8)

        search_k = min(k + (1 if exclude_self else 0), self.n)

        sims = q_norm @ self.xs_norm.T      # (B, N) cosine similarities
        part = np.argpartition(-sims, kth=min(search_k - 1, self.n - 1), axis=1)[:, :search_k]
        order = np.argsort(-sims[np.arange(len(sims))[:, None], part], axis=1)
        I = part[np.arange(len(sims))[:, None], order]

        if exclude_self and self_indices is not None:
            result = []
            for i, row in enumerate(I):
                filtered = [j for j in row if j != self_indices[i]][:k]
                while len(filtered) < k:
                    filtered.append(filtered[-1])
                result.append(filtered)
            return np.array(result, dtype=np.int64)

        return I[:, :k].astype(np.int64)
