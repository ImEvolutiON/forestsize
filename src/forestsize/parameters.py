import numpy as np
import csv
import sys


MASTER_SEED = 123456
SAMPLE_SIZE = 50000
time_slices = [[0, 21000, 3.3e6, 13.9e6, 33.7e6, 66e6]] # time slices are recovered from climate houses
gen_time = 52
CHANGETIMES = (np.array(time_slices) / gen_time).tolist()

n_max = np.log10(17.8e6 * 262900) # SAm surface * density of trees
n_max_past = n_max # Let's say that limit sup stayed the same

def sample_parameters(sim_id):
    
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, sim_id]))
    
    MU = rng.uniform(-12.0, -6.0)
    
    N0 = rng.uniform(np.log10(SAMPLE_SIZE+1), n_max) 
    N1 = rng.uniform(np.log10(SAMPLE_SIZE+1), n_max_past)
    N2 = rng.uniform(np.log10(SAMPLE_SIZE+1), n_max_past)
    N3 = rng.uniform(np.log10(SAMPLE_SIZE+1), n_max_past)
    N4 = rng.uniform(np.log10(SAMPLE_SIZE+1), n_max_past)
    N5 = rng.uniform(np.log10(SAMPLE_SIZE+1), n_max_past)
    
    theta = np.array([MU, N0, N1, N2, N3, N4, N5], dtype = np.float64)
    
    com_size = [[10**N0, 10**N1, 10**N2, 10**N3, 10**N4, 10**N5]]
    
    if min(com_size[0]) < SAMPLE_SIZE:
        log_writer(
            error_type="Invalid Prior : Ne(t) contains a value smaller than the sampling size",
            master_seed = MASTER_SEED,
            sim_id = sim_id,
            theta = theta)
        
        return None, SAMPLE_SIZE, CHANGETIMES, com_size, None
    
    G_seed = int(rng.integers(1, 2**32))
    T_seed = int(rng.integers(1, 2**32))
    ind_sampling_seed = int(rng.integers(1, 2**32))
    seeds = {"G_seed": G_seed,
             "T_seed": T_seed,
             "ind_sampling_seed": ind_sampling_seed}
    
    seeds["retries"] = rng.integers(1, 2**32, size=30).tolist() # a list of 30 fallback seeds
    
    return theta, SAMPLE_SIZE, CHANGETIMES, com_size, seeds


def log_writer(error_type, master_seed, sim_id, theta, seeds=None):
    mu, N0, N1, N2 = 10**theta
    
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
                     
                     seeds.get("G_seed"),
                     seeds.get("T_seed"),
                     seeds.get("ind_sampling_seed")])