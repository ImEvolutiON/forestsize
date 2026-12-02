import numpy as np
import torch
import time
import wandb
from itertools import batched
from sbi.neural_nets import posterior_nn
from torch.utils.data import Dataset, DataLoader
from forestsize.simulation import SumStat
from forestsize.parameters import SAMPLE_SIZE
from forestsize.encoders import EncoderSAD, EncoderLTT, ConcatFeatures




class SimDataset(Dataset):
    def __init__(self, sim_ids):
        self.sim_ids = sim_ids
    def __len__(self):
        return len(self.sim_ids)
    def __getitem__(self, index):
        sim_id = self.sim_ids[index]
        
        theta, G, T, SAD, LTT, seeds = SumStat(sim_id)
                
        if any(level is None for level in (theta, G, T, SAD, LTT)):
            raise RuntimeError(f"Incomplete simulation: sim_id={sim_id}")
        
        return theta, SAD, LTT#, G, T, 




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
       
    


def ModelTraining(n_train=100, *, n_workers=0, batch_size=8, prefetch_factor=2, benchmark_run=False):
    
    if type(n_train) is not int or n_train < 1:
        raise ValueError("n_train must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(n_workers) is not int or n_workers < 0:
        raise ValueError("n_workers must be a positive integer")
    if n_workers > 0 and (type(prefetch_factor) is not int or prefetch_factor < 1):
        raise ValueError("prefetch_factor must be positive when workers are used")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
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
    theta_mean = torch.tensor([(-7.0 - 3.0) / 2] + [(np.log10(SAMPLE_SIZE+1)+16.0)/2] * 3, dtype=torch.float32, device=device)
    theta_std = torch.tensor([4.0] + [16.0 - (np.log10(SAMPLE_SIZE+1))] * 3, dtype=torch.float32, device=device) / np.sqrt(12)
    
    
    # Initialize Weights & Biases
    run = None
    
    if not benchmark_run:
        run = wandb.init(
            project="forestsize",
            config={
                "n_train": n_train,
                "batch_size": batch_size,
                "n_workers": n_workers,
                "prefetch_factor": prefetch_factor,
                "sample_size": SAMPLE_SIZE,
                "learning_rate": 0.0005,
                "flow": "maf_rqs",
                "hidden_features": 50,
                "num_transforms": 5,
                "num_bins": 10,
                "z_score_theta": "manual_prior",
                "z_score_x": "none",
                "theta_mean": theta_mean.tolist(),
                "theta_std": theta_std.tolist(),
                "device": str(device),
                "validation": False
            }
        )
    
    if run is not None:
        run.watch(
            [
                EcoEvo_embSAD,
                EcoEvo_embSAD_joint_embLTT,
                EcoEvo_rawSAD,
                EcoEvo_rawSAD_joint_embLTT
            ],
            log="all",
            log_freq=1
        )
    
    EcoEvo_embSAD.train()
    EcoEvo_embSAD_joint_embLTT.train()
    EcoEvo_rawSAD.train()
    EcoEvo_rawSAD_joint_embLTT.train()
    
    # Initiate Datasets
    train_ids = range(n_train)
    
    train_dataset = SimDataset(train_ids)
        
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
    
    if benchmark_run:
        batch_waits = []
        batch_wait_started_at = time.perf_counter()
            
    # Batch
    for batch_number, batch in enumerate(train_loader, start=1):
        
        if benchmark_run:
            batch_wait = time.perf_counter() - batch_wait_started_at
            batch_waits.append(batch_wait)
                
        batch = [simulation for simulation in batch if simulation is not None]

        if not batch:
            continue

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
        
        theta = torch.as_tensor(
            np.stack(theta),
            dtype=torch.float32,
            device=device)
        
        theta_scaled = (theta-theta_mean)/theta_std # COMMENTAIRE IMPORTANT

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
        loss_embSAD.backward() # compute gradient
        optim_embSAD.step() # update weights of both networks
        
        # Pass batch_embSAD_embLTT_joint to models
        optim_embSAD_joint_embLTT.zero_grad() # reset gradients
        loss_embSAD_joint_embLTT = EcoEvo_embSAD_joint_embLTT(theta_scaled, (train_SAD, train_LTT)) # pass LTT -> EncoderLTT -> embedding (LTT) -> NPE posterior conditionned on embedding
        loss_embSAD_joint_embLTT.backward() # compute gradient
        optim_embSAD_joint_embLTT.step() # update weights of both networks
        
        # Pass batch_rawSAD to models
        optim_rawSAD.zero_grad() # reset gradients
        loss_rawSAD = EcoEvo_rawSAD(theta_scaled, train_SAD) # pass SAD -> EncoderSAD -> NPE loss by comparing embedded parameters to real standardised parameters
        loss_rawSAD.backward() # compute gradient
        optim_rawSAD.step() # update weights of both networks
        
        # Pass batch_rawSAD_embLTT_joint to models
        optim_rawSAD_joint_embLTT.zero_grad() # reset gradients
        loss_rawSAD_joint_embLTT = EcoEvo_rawSAD_joint_embLTT(theta_scaled, (train_SAD, train_LTT)) # pass LTT -> EncoderLTT -> embedding (LTT) -> NPE posterior conditionned on embedding
        loss_rawSAD_joint_embLTT.backward() # compute gradient
        optim_rawSAD_joint_embLTT.step() # update weights of both networks
        
        if run is not None:

            metrics = {
                "train/loss_embSAD": loss_embSAD.item(),
                "train/loss_embSAD_joint_embLTT": loss_embSAD_joint_embLTT.item(),
                "train/loss_rawSAD": loss_rawSAD.item(),
                "train/loss_rawSAD_joint_embLTT": loss_rawSAD_joint_embLTT.item()
            }

            for j in range(4):

                metrics[f"theta/mean_{j+1}"] = (
                    theta[:, j].mean().item()
                )

                metrics[f"theta/std_{j+1}"] = (
                    theta[:, j].std(unbiased=False).item()
                )

                metrics[f"theta_scaled/mean_{j+1}"] = (
                    theta_scaled[:, j].mean().item()
                )

                metrics[f"theta_scaled/std_{j+1}"] = (
                    theta_scaled[:, j].std(unbiased=False).item()
                )

            run.log(metrics, step=batch_number)
               
        if benchmark_run:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            batch_wait_started_at = time.perf_counter() # Start wait of next batch

    # Save final trained models
    if not benchmark_run:
        torch.save(EcoEvo_embSAD.state_dict(), "final_embSAD.pt")
        torch.save(EcoEvo_embSAD_joint_embLTT.state_dict(), "final_embSAD_joint_embLTT.pt")
        torch.save(EcoEvo_rawSAD.state_dict(), "final_rawSAD.pt")
        torch.save(EcoEvo_rawSAD_joint_embLTT.state_dict(), "final_rawSAD_joint_embLTT.pt")

    if benchmark_run:
        print("Attente par batch train (s) : " +
      " | ".join(f"{i}: {wait:.2f}" for i, wait in enumerate(batch_waits, 1)))


    if run is not None:

        artifact = wandb.Artifact(
            name="forestsize-NPE-models",
            type="model"
        )
    
        artifact.add_file("final_embSAD.pt")
        artifact.add_file("final_embSAD_joint_embLTT.pt")
        artifact.add_file("final_rawSAD.pt")
        artifact.add_file("final_rawSAD_joint_embLTT.pt")
    
        run.log_artifact(artifact)
        
    if run is not None:
       run.finish()
       
    if benchmark_run:
        return batch_waits[0], sum(batch_waits[1:])