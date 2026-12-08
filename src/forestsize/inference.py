import sys
import time
import wandb
import numpy as np
import torch
from itertools import batched
from sbi.neural_nets import posterior_nn
from torch.utils.data import Dataset, DataLoader
from forestsize.simulation import SumStat, RejectedTMRCA
from forestsize.parameters import SAMPLE_SIZE, n_max, n_max_past, MASTER_SEED, TMRCA_MAX, gen_time
from forestsize.encoders import EncoderSAD, EncoderLTT, ConcatFeatures
from forestsize.monitoring import ResourceMonitor




class SimDataset(Dataset):
    def __init__(self, sim_ids):
        self.sim_ids = sim_ids
    def __len__(self):
        return len(self.sim_ids)
    def __getitem__(self, index):
        sim_id = self.sim_ids[index]
        
        while True:
        
            try:
                theta, SAD, LTT, seeds = SumStat(sim_id)
                print(f"ACCEPTED : sim_id={sim_id}", file=sys.stdout, flush=True)  
                return theta, SAD, LTT
            
            except RejectedTMRCA as error:
                print(f"REJECTED TMRCA: {error}", file=sys.stderr, flush=True)
                
            except Exception as error:
                print(f"REJECTED simulation {sim_id} failed: {error}", file=sys.stderr, flush=True)
                
            sim_id += len(self.sim_ids)




class EcoEvoModel(torch.nn.Module):
    """
    Joint training of an embedding network and a NPE
    """
    
    def __init__(self, embedding_net, normalizing_flow):
        super().__init__()
        self.embedding_net = embedding_net       # Automatically registered encoder as submodule
        self.normalizing_flow = normalizing_flow # Automatically registered NPE as submodule
        
    def forward(self, theta, features):
        embedding = self.embedding_net(features)                   # Compute embeddings from the features of the current batch
        loss = self.normalizing_flow.loss(theta, embedding).mean() # Mean NPE loss over the batch
        return loss  
       
    


def ModelTraining(n_train=100, *, n_workers=0, batch_size=8, prefetch_factor=1):
    
    if type(n_train) is not int or n_train < 1:
        raise ValueError("n_train must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(n_workers) is not int or n_workers < 0:
        raise ValueError("n_workers must be a positive integer")
    if n_workers > 0 and (type(prefetch_factor) is not int or prefetch_factor < 1):
        raise ValueError("prefetch_factor must be positive when workers are used")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(MASTER_SEED)
    
    # Declare encoders
    Encoder_embSAD = EncoderSAD().to(device) # embSAD
    
    Encoder_embSAD_joint_embLTT = EncoderSAD().to(device) # embSAD+embLTT
    Encoder_embLTT_joint_embSAD = EncoderLTT().to(device) # embSAD+embLTT
    Encoder_embSAD_joint_embLTT_concat = ConcatFeatures(Encoder_embSAD_joint_embLTT, Encoder_embLTT_joint_embSAD) # joint embSAD+embLTT
    
    Encoder_rawSAD = torch.nn.Identity() # rawSAD alone
    
    Encoder_rawSAD_joint_embLTT = torch.nn.Identity() # rawSAD+embLTT
    Encoder_embLTT_joint_rawSAD = EncoderLTT().to(device) # rawSAD+embLTT
    Encoder_rawSAD_joint_embLTT_concat = ConcatFeatures(Encoder_rawSAD_joint_embLTT, Encoder_embLTT_joint_rawSAD) # joint rawSAD+embLTT
    
    # Declare NPE
    NPE_builder = posterior_nn(
        model="maf_rqs",
        z_score_theta="none", #standardised on prior distribution moments because on-the-fly
        z_score_x="none",
        hidden_features=50,   #default
        num_transforms=5,     #default
        num_bins=10)          #default

    theta_init = torch.zeros((1, 7), device=device)
    embSAD_init = torch.zeros((1, 64), device=device)
    embSAD_joint_embLTT_init = torch.zeros((1, 128), device=device)
    rawSAD_init = torch.zeros((1, SAMPLE_SIZE), device=device)
    rawSAD_joint_embLTT_init = torch.zeros((1, SAMPLE_SIZE + 64), device=device)

    NPE_embSAD = NPE_builder(theta_init, embSAD_init).to(device)
    NPE_embSAD_joint_embLTT = NPE_builder(theta_init, embSAD_joint_embLTT_init).to(device)
    NPE_rawSAD = NPE_builder(theta_init, rawSAD_init).to(device)
    NPE_rawSAD_joint_embLTT = NPE_builder(theta_init, rawSAD_joint_embLTT_init).to(device)
    
    # Declare joint models
    EcoEvo_embSAD = EcoEvoModel(Encoder_embSAD, NPE_embSAD).to(device)
    EcoEvo_embSAD_joint_embLTT = EcoEvoModel(Encoder_embSAD_joint_embLTT_concat, NPE_embSAD_joint_embLTT)
    EcoEvo_rawSAD = EcoEvoModel(Encoder_rawSAD, NPE_rawSAD)
    EcoEvo_rawSAD_joint_embLTT = EcoEvoModel(Encoder_rawSAD_joint_embLTT_concat, NPE_rawSAD_joint_embLTT)
    
    # Optimizers
    optim_embSAD = torch.optim.Adam(EcoEvo_embSAD.parameters(), lr=0.0005)
    optim_embSAD_joint_embLTT = torch.optim.Adam(EcoEvo_embSAD_joint_embLTT.parameters(), lr=0.0005)
    optim_rawSAD = torch.optim.Adam(EcoEvo_rawSAD.parameters(), lr=0.0005)
    optim_rawSAD_joint_embLTT = torch.optim.Adam(EcoEvo_rawSAD_joint_embLTT.parameters(), lr=0.0005)
    
    # Standardise theta manually because data are simulated on demand, tech from sbi see documentation
    # + voir moyenne et écart-type de la loi uniforme
    theta_mean = torch.tensor([(-12.0 - 6.0) / 2] + [(np.log10(SAMPLE_SIZE+1)+n_max)/2] + [(np.log10(SAMPLE_SIZE+1)+n_max_past)/2] * 5, dtype=torch.float64, device=device)
    theta_std = torch.tensor([6.0, n_max - np.log10(SAMPLE_SIZE+1)] + [n_max_past - np.log10(SAMPLE_SIZE+1)] * 5, dtype=torch.float64, device=device) / np.sqrt(12)
    
    run = wandb.init(
    project="forestsize",
    name=f"MAF-RQS_{n_train}sim_{batch_size}batch_{n_workers}workers",
    config={
        "n_train": n_train,
        "batch_size": batch_size,
        "n_workers": n_workers,
        "prefetch_factor": prefetch_factor,
        "master_seed": MASTER_SEED,
        "sample_size": SAMPLE_SIZE,
        "tmrca_max": TMRCA_MAX,
        "generation_time": gen_time,
        "n_parameters": 7,
        "learning_rate": 0.0005,
        "flow": "maf_rqs",
        "hidden_features": 50,
        "num_transforms": 5,
        "num_bins": 10,
        "z_score_theta": "manual_prior",
        "z_score_x": "none",
        "theta_mean": theta_mean.tolist(),
        "theta_std": theta_std.tolist(),
        "device": str(device)
        }
    )
        
    EcoEvo_embSAD.train()
    EcoEvo_embSAD_joint_embLTT.train()
    EcoEvo_rawSAD.train()
    EcoEvo_rawSAD_joint_embLTT.train()
    
    # Initiate Datasets
    train_ids = range(n_train)
    
    train_dataset = SimDataset(train_ids)
    
    monitor = ResourceMonitor(interval=10.0)
    run.config.update(monitor.config)
    
    train_loader = batched(
            DataLoader(
                train_dataset,
                batch_size=None,
                num_workers=n_workers,
                shuffle=False,
                collate_fn=tuple,
                prefetch_factor=prefetch_factor if n_workers > 0 else None),
            batch_size
            )
    
    # Accepted
    n_accepted = 0
    prior_store = np.lib.format.open_memmap("effective_prior.npy", mode="w+", dtype=np.float64, shape=(n_train, 7))
    
    # Batch
    
    cumulative_wait = 0.0
    cumulative_batch_time = 0.0
    
    with monitor:
        training_started_at = time.perf_counter()
        batch_wait_started_at = time.perf_counter()
        for batch_number, batch in enumerate(train_loader, start=1):
            
            batch_wait = time.perf_counter() - batch_wait_started_at
            batch_training_started_at = time.perf_counter()
            
            # Data curations
            theta, train_SAD, train_LTT = zip(*batch) # train_G, train_T,
                # transforms the list batch = 
                # [(theta_1, G_1, T_1, SAD_1, LTT_1),
                #  (theta_2, G_2, T_2, SAD_2, LTT_2),
                #  ...]
                #
                # into tuples grouped by information level
                # theta = (theta_1, theta_2, ...)
                # SAD = (SAD_1, SAD_2, ...)
                # T = (T_1, T_2, ...)
            
            # Data curation
            train_SAD = torch.as_tensor(
                np.stack(train_SAD),
                dtype=torch.float32, #INT ??????
                device=device)
                # each SAD_i NumPy array of shape (SAMPLE_SIZE,)
                # np.stack(SAD) combines them into a single array of shape
                # (batch_size, SAMPLE_SIZE) with one simulation per row
                # Then convertion to tensor
            train_SAD = torch.log1p(train_SAD)
            
            theta64 = np.stack(theta).astype(np.float64, copy=False)
            theta = torch.as_tensor(theta64, dtype=torch.float64, device=device)
            theta_scaled = ((theta-theta_mean)/theta_std).float()
    
            train_LTT_padded = np.zeros((len(train_LTT), SAMPLE_SIZE), dtype=np.float32)
            for line, ltt in enumerate(train_LTT):
                train_LTT_padded[line, :len(ltt)] = np.log1p(ltt) # we fill each full-0 line in LTT_padded
                                                            # with a log1p(ltt) going from first date
                                                            # to len(ltt) and keeping full-0 padding
                                                            
            train_LTT = torch.as_tensor(
                train_LTT_padded,
                dtype=torch.float32,
                device=device).unsqueeze(1)
            
            # Pass batch_embSAD to models
            optim_embSAD.zero_grad() # reset gradients
            loss_embSAD = EcoEvo_embSAD(theta_scaled, train_SAD) # pass SAD -> EncoderSAD -> NPE loss by comparing embedded parameters to real standardised parameters
            if not torch.isfinite(loss_embSAD):
                raise RuntimeError(f"Invalid embSAD loss at batch {batch_number}")
            loss_embSAD.backward() # compute gradient
            optim_embSAD.step() # update weights of both networks
            
            # Pass batch_embSAD_embLTT_joint to models
            optim_embSAD_joint_embLTT.zero_grad() # reset gradients
            loss_embSAD_joint_embLTT = EcoEvo_embSAD_joint_embLTT(theta_scaled, (train_SAD, train_LTT)) # pass LTT -> EncoderLTT -> embedding (LTT) -> NPE posterior conditionned on embedding
            if not torch.isfinite(loss_embSAD_joint_embLTT):
                raise RuntimeError(f"Invalid embSAD_joint_embLTT loss at batch {batch_number}")
            loss_embSAD_joint_embLTT.backward() # compute gradient
            optim_embSAD_joint_embLTT.step() # update weights of both networks
            
            # Pass batch_rawSAD to models
            optim_rawSAD.zero_grad() # reset gradients
            loss_rawSAD = EcoEvo_rawSAD(theta_scaled, train_SAD) # pass SAD -> EncoderSAD -> NPE loss by comparing embedded parameters to real standardised parameters
            if not torch.isfinite(loss_rawSAD):
                raise RuntimeError(f"Invalid rawSAD loss at batch {batch_number}")
            loss_rawSAD.backward() # compute gradient
            optim_rawSAD.step() # update weights of both networks
            
            # Pass batch_rawSAD_embLTT_joint to models
            optim_rawSAD_joint_embLTT.zero_grad() # reset gradients
            loss_rawSAD_joint_embLTT = EcoEvo_rawSAD_joint_embLTT(theta_scaled, (train_SAD, train_LTT)) # pass LTT -> EncoderLTT -> embedding (LTT) -> NPE posterior conditionned on embedding
            if not torch.isfinite(loss_rawSAD_joint_embLTT):
                raise RuntimeError(f"Invalid rawSAD_joint_embLTT loss at batch {batch_number}")
            loss_rawSAD_joint_embLTT.backward() # compute gradient
            optim_rawSAD_joint_embLTT.step() # update weights of both networks
            
            end = n_accepted + len(batch)
            prior_store[n_accepted:end] = theta64
            n_accepted = end
            
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            
            batch_training_time = (
                time.perf_counter() - batch_training_started_at
            )
            
            elapsed_time = time.perf_counter() - training_started_at
            cumulative_wait += batch_wait
            cumulative_batch_time += batch_wait + batch_training_time
            
            metrics = {
                # Losses
                "train/loss_embSAD": loss_embSAD.item(),
                "train/loss_embSAD_joint_embLTT":
                    loss_embSAD_joint_embLTT.item(),
                "train/loss_rawSAD": loss_rawSAD.item(),
                "train/loss_rawSAD_joint_embLTT":
                    loss_rawSAD_joint_embLTT.item(),
            
                # Progression
                "train/n_accepted": n_accepted,
                "train/batch_size": len(batch),
                "train/progress": n_accepted / n_train,
            
                # Performances
                "performance/batch_wait": batch_wait,
                "performance/batch_training_time": batch_training_time,
                "performance/batch_total_time":
                    batch_wait + batch_training_time,
                
                "performance/batch_wait_fraction":
                    batch_wait / (batch_wait + batch_training_time),
                
                "performance/cumulative_wait_fraction":
                    cumulative_wait / cumulative_batch_time,
                
                "performance/elapsed_time": elapsed_time,
                "performance/simulations_per_second":
                    n_accepted / elapsed_time
            }
    
            theta_names = ["MU", "N0", "N1", "N2", "N3", "N4", "N5"]
    
            for j, name in enumerate(theta_names):
            
                metrics[f"theta/mean_{name}"] = (
                    theta[:, j].mean().item()
                )
            
                metrics[f"theta/std_{name}"] = (
                    theta[:, j].std(unbiased=False).item()
                )
            
                metrics[f"theta_scaled/mean_{name}"] = (
                    theta_scaled[:, j].mean().item()
                )
            
                metrics[f"theta_scaled/std_{name}"] = (
                    theta_scaled[:, j].std(unbiased=False).item()
                )
                
                
                
            if device.type == "cuda":
    
                metrics["memory/gpu_allocated_MB"] = (
                    torch.cuda.memory_allocated(device) / 1024**2
                )
    
                metrics["memory/gpu_reserved_MB"] = (
                    torch.cuda.memory_reserved(device) / 1024**2
                )
    
                metrics["memory/gpu_peak_allocated_MB"] = (
                    torch.cuda.max_memory_allocated(device) / 1024**2
                )
    
                metrics["memory/gpu_peak_reserved_MB"] = (
                    torch.cuda.max_memory_reserved(device) / 1024**2
                )
    
            # CPU and RAM monitoring
            metrics.update(monitor.metrics(n_accepted))
            
            run.log(metrics, step=batch_number)
            
            batch_wait_started_at = time.perf_counter()

    # Final resource monitoring
    loop_wall_seconds = time.perf_counter() - training_started_at
    end_resources = monitor.metrics(n_accepted)
    
    output_save_started_at = time.perf_counter()
    
    # Save effective prior
    prior_store.flush()
    del prior_store

    np.save("n_accepted.npy", np.int64(n_accepted))

    # Save standardization moments
    np.savez(
        "theta_standardization.npz",
        mean=theta_mean.cpu().numpy(),
        std=theta_std.cpu().numpy()
    )

    # Save final trained models
    model_save_started_at = time.perf_counter()
    
    torch.save(EcoEvo_embSAD.state_dict(),
               "final_embSAD.pt")

    torch.save(EcoEvo_embSAD_joint_embLTT.state_dict(),
               "final_embSAD_joint_embLTT.pt")

    torch.save(EcoEvo_rawSAD.state_dict(),
               "final_rawSAD.pt")

    torch.save(EcoEvo_rawSAD_joint_embLTT.state_dict(),
               "final_rawSAD_joint_embLTT.pt")
    
    model_save_seconds = time.perf_counter() - model_save_started_at
    output_save_seconds = time.perf_counter() - output_save_started_at

    # W&B artifact
    artifact_prepare_started_at = time.perf_counter()
    
    artifact = wandb.Artifact(
        name="forestsize-NPE-models",
        type="model"
    )

    for filename in (
        "final_embSAD.pt",
        "final_embSAD_joint_embLTT.pt",
        "final_rawSAD.pt",
        "final_rawSAD_joint_embLTT.pt",
        "effective_prior.npy",
        "n_accepted.npy",
        "theta_standardization.npz"
    ):
        artifact.add_file(filename)

    artifact_prepare_seconds = (
    time.perf_counter() - artifact_prepare_started_at
    )
    
    artifact_submit_started_at = time.perf_counter()
    
    run.log_artifact(artifact)
    
    artifact_submit_seconds = (
        time.perf_counter() - artifact_submit_started_at
    )

    run.summary["n_accepted"] = n_accepted
    run.summary["training_time_seconds"] = elapsed_time
    
    # Performance summary
    run.summary["performance/loop_wall_seconds"] = loop_wall_seconds
    
    run.summary["performance/model_save_seconds"] = model_save_seconds
    
    run.summary["performance/output_save_seconds"] = output_save_seconds
    
    run.summary["performance/artifact_prepare_seconds"] = artifact_prepare_seconds
    
    run.summary["performance/artifact_submit_seconds"] = artifact_submit_seconds
    
    # Final resource summary
    for key, value in end_resources.items():
        run.summary[f"resources_end/{key}"] = value
    
    # W&B finalization
    finish_started_at = time.perf_counter()
    
    run.finish()
    
    print(
        f"WANDB_FINISH_SECONDS={time.perf_counter() - finish_started_at:.3f}",
        flush=True
    )

    run.finish()