import numpy as np
import tskit

from scipy.optimize.elementwise import find_root
from scipy.special import exp1
from scipy.stats import invgamma

from forestsize.parameters import (
    CHANGETIMES,
    SAMPLE_SIZE,
    n_max,
    n_max_past
)



def likelihood_G(G):
    ts = G.tree_sequence
    
    # Identify sampled individuals in the node table
    sample = (ts.nodes_flags & tskit.NODE_IS_SAMPLE) != 0

    # Extract and sort coalescent times from internal nodes
    times = np.sort(ts.nodes_time[~sample])

    # Check that the genealogy contains exactly n-1 coalescences,
    # with finite, positive and strictly increasing times
    if (times.shape != (SAMPLE_SIZE - 1,)
            or not np.isfinite(times).all()
            or times[0] <= 0
            or np.any(times[1:] <= times[:-1])):
        raise ValueError("Invalid coalescent times")
            
    # Demographic time slices
    starts = np.asarray(CHANGETIMES[0])
    ends = np.r_[starts[1:], np.inf]

    # Coalescent intervals
    previous = np.r_[0.0, times[:-1]]

    # Number of ancestral lineages
    k = np.arange(SAMPLE_SIZE, 1, -1, dtype=np.float64)

    pairs = k * (k - 1) / 2

    # Number of coalescences per demographic period
    indices = np.searchsorted(times, np.r_[starts, np.inf])

    d = np.diff(indices)

    # Integrated coalescent exposure
    A = np.zeros(len(starts), dtype=np.float64)

    for j, (start, end) in enumerate(zip(starts, ends)):

        lo = indices[j]
        hi = min(indices[j + 1] + 1, len(times))

        A[j] = np.sum(
            pairs[lo:hi] * np.maximum(
                0.0,
                np.minimum(times[lo:hi], end)
                - np.maximum(previous[lo:hi], start)
            )
        )

    return np.stack((d, A))