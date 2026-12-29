import numpy as np
import csv
import sys


MASTER_SEED = 123456
SAMPLE_SIZE = 46736
time_slices = [[0, 21000, 3.3e6, 13.9e6, 33.7e6, 66e6]] # time slices are recovered from climate houses
GEN_TIME = 52
CHANGETIMES = (np.array(time_slices, dtype=np.float64) / GEN_TIME).tolist()
TMRCA_MAX = 250_000_000.0

n_min = np.log10(SAMPLE_SIZE+1)
n_max = np.log10(17.8e6 * 262900) # SAm surface * density of trees
n_max_past = n_max # Let's say that limit sup stayed the same
n5_max = np.log10(1e7)
mu_min = -7
mu_max = -3

# SAD_SIZE dynamic definition
SAD_BASE = 1.002
_logs = np.log2(np.arange(1, SAMPLE_SIZE+1))/np.log2(SAD_BASE)
SAD_SIZE = np.unique(np.ceil(_logs-4*np.spacing(_logs))).size
del _logs

# LTT_ grid definition
LTT_BASE = 1.05
_max_age = TMRCA_MAX / GEN_TIME
_log_age = LTT_BASE ** np.arange(np.log(_max_age) / np.log(LTT_BASE))
LTT_GRID = np.unique(np.r_[CHANGETIMES[0], _log_age, _max_age])
LTT_SIZE = LTT_GRID.size - 1
del _max_age, _log_age




def sample_parameters(sim_id, *, master_seed=MASTER_SEED):
    
    rng = np.random.default_rng(np.random.SeedSequence([master_seed, sim_id]))
    
    MU = rng.uniform(mu_min, mu_max)
    
    N0 = rng.uniform(n_min, n_max) 
    N1 = rng.uniform(n_min, n_max_past)
    N2 = rng.uniform(n_min, n_max_past)
    N3 = rng.uniform(n_min, n_max_past)
    N4 = rng.uniform(n_min, n_max_past)
    N5 = rng.uniform(n_min, n5_max)
    # we set a limit for ancestral population near to root of angiosperms
    
    theta = np.array([MU, N0, N1, N2, N3, N4, N5], dtype = np.float64)
    
    com_size = [[10**N0, 10**N1, 10**N2, 10**N3, 10**N4, 10**N5]]
        
    G_seed = int(rng.integers(1, 2**32))
    T_seed = int(rng.integers(1, 2**32))
    ind_sampling_seed = int(rng.integers(1, 2**32))
    seeds = {"G_seed": G_seed,
             "T_seed": T_seed,
             "ind_sampling_seed": ind_sampling_seed}
    
    return theta, SAMPLE_SIZE, CHANGETIMES, com_size, seeds


def log_writer(error_type, master_seed, sim_id, theta, seeds=None):
    mu, N0, N1, N2, N3, N4, N5 = 10**theta
    
    if seeds is None:
        seeds = {}
    
    writer = csv.writer(sys.stderr)
    writer.writerow([error_type,
                     master_seed,
                     sim_id,
                     
                     SAMPLE_SIZE,
                     CHANGETIMES,
                     
                     mu,
                     N0,
                     N1,
                     N2,
                     N3,
                     N4,
                     N5,
                     
                     seeds.get("G_seed"),
                     seeds.get("T_seed"),
                     seeds.get("ind_sampling_seed")])