"""Rating distributions -> recommended list. The only decision rule of the method."""
import numpy as np

from model_constants import GAIN


def expected_h_length(ids, rows, read, gain):
    """List length maximising 2QR/(Q+R), with Q and R replaced by their expectations under the model."""
    order = rows[np.lexsort((ids[rows], -read[rows]))]
    w = 1 / np.log2(np.arange(len(rows)) + 2)
    cum_w, covered, total = np.cumsum(w), np.cumsum(read[order]), read[rows].sum()
    best, best_k, current = -1., 1, np.empty(0)
    for k in range(1, len(order) + 1):
        value = gain[order[k - 1]]
        current = np.insert(current, np.searchsorted(-current, -value), value)
        q, r = w[:k] @ current / cum_w[k - 1], covered[k - 1] / total
        h = 2 * q * r / (q + r)
        if h > best:
            best, best_k = h, k
    return best_k


def recommend(ids, rows, probabilities, share=None):
    """Recommended rows in reading order. Select by P(rating>1), order by expected usefulness."""
    read, gain = 1 - probabilities[:, 0], probabilities @ GAIN
    k = round(share * len(rows)) if share else expected_h_length(ids, rows, read, gain)
    chosen = rows[np.lexsort((ids[rows], -read[rows]))][:k]
    return chosen[np.lexsort((ids[chosen], -gain[chosen]))]
