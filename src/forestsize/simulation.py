import copy
import numpy as np
import ecophylo
from ecophylo.phylogen import toPhylo
from forestsize.parameters import sample_parameters, log_writer, MASTER_SEED, SAMPLE_SIZE, TMRCA_MAX, gen_time


class RejectedTMRCA(Exception):
    pass

def genealogy(sim_id):
    
    theta, sample_size, changetimes, com_size, seeds = sample_parameters(sim_id)

    try:
        G = ecophylo.simulate(
            samples = sample_size,
            deme_sizes = com_size,
            mu = 10**theta[0],
            changetimes = changetimes,
            spmodel = "genealogy",
            tau = 0,
            seed = seeds["G_seed"],
            verbose = False)
        
        _, tmrca = G.get_farthest_leaf()
        tmrca_years = float(tmrca) * gen_time
        
        if not np.isfinite(tmrca_years) or tmrca_years < 0:
            raise ValueError("Invalid TMRCA")
        
    except Exception as error:
        
        log_writer(
            error_type= f'Genealogy error : {error}',
            master_seed = MASTER_SEED,
            sim_id = sim_id,
            theta = theta,
            seeds = seeds)
        raise
        
    if tmrca_years > TMRCA_MAX:
        raise RejectedTMRCA(f"Simulation {sim_id}: TMRCA = {tmrca_years:.2f} years")
    
    return theta, G, seeds


def speciation(sim_id):
    
    theta, G, seeds = genealogy(sim_id)
    
    try:
        T = toPhylo(
            tree = copy.deepcopy(G),
            mu = 10**theta[0],
            tau = 0,
            spmodel = "loose",
            seed = seeds["T_seed"])
        
        if T is None:
            raise RuntimeError("No speciation tree")
        
    except Exception as error:
        
        log_writer(
            error_type = f'Speciation error : {error}',
            master_seed = MASTER_SEED,
            sim_id = sim_id,
            theta = theta,
            seeds = seeds)
        raise
    
    return theta, G, T, seeds


def SumStat(sim_id):

    theta, G, T, seeds = speciation(sim_id)

    try:
        if any(a < 1 or a > SAMPLE_SIZE for a in ecophylo.getAbund(T)):
            raise ValueError("Invalid Abundance")

        SAD = ecophylo.getSAD(T, method="exact")
        LTT = np.array(ecophylo.getLTT(T).get("age"), dtype=np.float64)

    except Exception as error:

        log_writer(
            error_type=f"SumStat error after retries: {error}",
            master_seed=MASTER_SEED,
            sim_id=sim_id,
            theta=theta,
            seeds=seeds)

        raise
        
    return theta, SAD, LTT, seeds