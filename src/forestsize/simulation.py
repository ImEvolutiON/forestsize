import numpy as np
import ecophylo
from forestsize.parameters import (sample_parameters, log_writer, MASTER_SEED,
                                   SAMPLE_SIZE, SAD_SIZE, SAD_BASE, TMRCA_MAX,
                                   GEN_TIME, LTT_GRID)


class RejectedTMRCA(Exception):
    pass



def genealogy(sim_id, master_seed=MASTER_SEED):
    
    theta, sample_size, changetimes, com_size, seeds = sample_parameters(sim_id, master_seed=master_seed)

    try:
        G = ecophylo.simulate(
            samples = sample_size,
            deme_sizes = com_size,
            changetimes = changetimes,
            speciation_initiation = 10**theta[0],
            species_definition = "genealogy",
            seed = seeds["G_seed"],
            verbose = False)
        
        tmrca_years = G.time(G.root) * GEN_TIME
        
        if not np.isfinite(tmrca_years) or tmrca_years < 0:
            raise ValueError("Invalid TMRCA")
        
    except Exception as error:
        
        log_writer(
            error_type= f'Genealogy error : {error}',
            master_seed = master_seed,
            sim_id = sim_id,
            theta = theta,
            seeds = seeds)
        raise
        
    if tmrca_years > TMRCA_MAX:
        raise RejectedTMRCA(f"Simulation {sim_id}: TMRCA = {tmrca_years:.2f} years")
    
    return theta, G, seeds


def speciation(sim_id, master_seed=MASTER_SEED):
    
    theta, G, seeds = genealogy(sim_id, master_seed=master_seed)
        
    try:
        T = ecophylo.toPhylo(
            G = G,
            speciation_model="point",
            speciation_initiation = 10**theta[0],
            species_definition = "loose",
            seed = seeds["T_seed"])
        
        if T is None:
            raise RuntimeError("No speciation tree")
        
    except Exception as error:
        
        log_writer(
            error_type = f'Speciation error : {error}',
            master_seed = master_seed,
            sim_id = sim_id,
            theta = theta,
            seeds = seeds)
        raise
    
    return theta, G, T, seeds


def SumStat(sim_id, *, return_G=False, master_seed = MASTER_SEED):

    theta, G, T, seeds = speciation(sim_id, master_seed=master_seed)

    try:
        
        abund = ecophylo.getAbund(T, samples=SAMPLE_SIZE)
        
        if any(a < 1 for a in abund):
            raise ValueError("Invalid abundance")
            
        # AgeAbund = np.empty((len(abund), 2), dtype=np.float64)
        # AgeAbund[:, 0] = abund
        
        # for i, tip in enumerate(T.iter_leaves()):
        #     AgeAbund[i, 1] = tip.dist
        # if not np.isfinite(AgeAbund[:, 1]).all() or np.any(AgeAbund[:, 1] < 0):
        #     raise ValueError("Invalid terminal branch length")
        
        SAD = ecophylo.getSAD(T, method="binned", base=SAD_BASE).astype(dtype=np.uint16, copy=False)
        
        if SAD.shape != (SAD_SIZE,):
            raise ValueError("Wrong output shape for SAD")
        
        curve = ecophylo.getLTT(T)
        events = np.diff(curve["lineages"], prepend=1)
        LTT, _ = np.histogram(curve["age"], bins=LTT_GRID, weights=events)
        
        if LTT.sum() != len(abund) - 1:
            raise ValueError("Invalid events")
        LTT = LTT.astype(np.uint16, copy=False)
        
    except Exception as error:

        log_writer(
            error_type=f"SumStat error after retries: {error}",
            master_seed=master_seed,
            sim_id=sim_id,
            theta=theta,
            seeds=seeds)

        raise
    if return_G:
        return theta, SAD, LTT, G
    return theta, SAD, LTT