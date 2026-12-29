import os
import time
import wandb
import numpy as np
import torch
from itertools import batched
from sbi.neural_nets import posterior_nn, posterior_flow_nn
from torch.utils.data import Dataset, DataLoader
from forestsize.simulation import SumStat, RejectedTMRCA
from forestsize.parameters import (SAMPLE_SIZE, SAD_SIZE, SAD_BASE, mu_min,
                                   mu_max, n_min, n_max, n_max_past, n5_max,
                                   MASTER_SEED, TMRCA_MAX, GEN_TIME, LTT_BASE,
                                   LTT_SIZE)
from forestsize.encoders import EncoderSAD, EncoderLTT, ConcatFeatures
from forestsize.monitoring import ResourceMonitor
from pathlib import Path



class SimDataset(Dataset):
    def __init__(self, sim_ids, master_seed=MASTER_SEED):
        self.master_seed = master_seed
        self.sim_ids = sim_ids
    def __len__(self):
        return len(self.sim_ids)
    def __getitem__(self, index):
        sim_id = self.sim_ids[index]
        
        for _ in range(100): # max 100 retries
        
            try:
                sim_stats = SumStat(sim_id, master_seed=self.master_seed)
            
            except RejectedTMRCA as error:
                sim_id += len(self.sim_ids)
                
                continue
                
            return (*sim_stats, sim_id)
        raise RuntimeError(f"100 rejected genealogies for index={index}")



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
       



def build_models(device):
    
    # Declare Builders
    NPE_builder = posterior_nn(
        model="maf_rqs",
        z_score_theta="none", #standardised on prior distribution moments because on-the-fly
        z_score_x="none",
        hidden_features=50,   #default
        num_transforms=5,     #default
        num_bins=10)          #default
    
    FMPE_builder = posterior_flow_nn(
        model="mlp",
        z_score_theta="none",
        z_score_x="none",
        hidden_features=100,
        num_layers=5)

    builders = {"NPE": NPE_builder,
                "FMPE": FMPE_builder}
    
    # Initialize dummy tensors
    theta_init = torch.zeros((1, 7), device=device)

    embSAD_init = torch.zeros((1, 64), device=device)
    embLTT_init = torch.zeros((1, 64), device=device)
    embSAD_joint_embLTT_init = torch.zeros((1, 128), device=device)
    rawSAD_init = torch.zeros((1, SAD_SIZE), device=device)
    rawSAD_joint_embLTT_init = torch.zeros((1, SAD_SIZE + 64), device=device)

    # Store all NPE and FMPE models.
    models = {}
    
    for method, builder in builders.items():
        encoders = {
            "embSAD": (EncoderSAD(), embSAD_init),
            "embLTT": (EncoderLTT(), embLTT_init),
            "embSAD_joint_embLTT": (ConcatFeatures(EncoderSAD(), EncoderLTT()), embSAD_joint_embLTT_init),
            "rawSAD": (torch.nn.Identity(), rawSAD_init),
            "rawSAD_joint_embLTT": (ConcatFeatures(torch.nn.Identity(), EncoderLTT()), rawSAD_joint_embLTT_init)}
    
        for name, (encoder, feature_init) in encoders.items():
            estimator = builder(theta_init, feature_init)
            models[f"{method}_{name}"] = EcoEvoModel(encoder, estimator).to(device)
    
    return models, builders
                


def ModelTraining(n_train=100, *, n_workers=0, batch_size=8, prefetch_factor=1, output_dir="results", master_seed=MASTER_SEED, profile_every=100, resume=False, checkpoint_every=100):
    
    if type(n_train) is not int or n_train < 1:
        raise ValueError("n_train must be a positive integer")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(n_workers) is not int or n_workers < 0:
        raise ValueError("n_workers must be a positive integer")
    if n_workers > 0 and (type(prefetch_factor) is not int or prefetch_factor < 1):
        raise ValueError("prefetch_factor must be positive when workers are used")
    if type(master_seed) is not int or not 0 <= master_seed < 2**63:
        raise ValueError("master_seed must be an integer")
    if type(profile_every) is not int or profile_every < 0:
        raise ValueError("profile_every must be a non-negative integer")
    if type(checkpoint_every) is not int or checkpoint_every < 1:
        raise ValueError("checkpoint_every must be a positive integer")
        
    run_dir = (Path(output_dir).expanduser().resolve()
    / f"seed_{master_seed}")
    
    if not resume:
        run_dir.mkdir(parents=True, exist_ok=False)
    
    print(f"Output directory: {run_dir}", flush=True)
    
    device = (torch.accelerator.current_accelerator(check_available=True) or torch.device("cpu"))
    torch.manual_seed(master_seed)
    
    # Build models
    models, builders = build_models(device)
    
    # Optimizers
    optimizers = {name: torch.optim.Adam(model.parameters(), lr=0.0005) for name, model in models.items()}
    # Start from the first simulation and batch by default.
    n_accepted = 0
    last_batch = 0

    if resume:

        # Load the latest complete checkpoint.
        checkpoint = torch.load(
            run_dir / "checkpoint.pt",
            map_location="cpu",
            weights_only=True
        )

        # Check the main training parameters.
        if "settings" in checkpoint and checkpoint["settings"] != (
            n_train, batch_size, master_seed
        ):
            raise ValueError(
                "Keep the original n_train, batch_size and master_seed"
            )

        # Recover the position of the last completed batch.
        n_accepted = checkpoint["n_accepted"]
        last_batch = checkpoint["batch"]

        # Restore each network and its corresponding optimizer.
        for name, model in models.items():

            model.load_state_dict(
                checkpoint["models"][name]
            )

            optimizers[name].load_state_dict(
                checkpoint["optimizers"][name]
            )

        # Release the checkpoint dictionary.
        del checkpoint

        print(
            f"Resuming after batch {last_batch}, "
            f"{n_accepted} simulations accepted"
        )
        
    # Standardise theta manually because data are simulated on demand, tech from sbi see documentation
    # + voir moyenne et écart-type de la loi uniforme

    theta_min = torch.tensor([mu_min] + [n_min]*6, dtype=torch.float64, device="cpu")
    theta_max = torch.tensor([mu_max, n_max] + [n_max_past]*4 + [n5_max], dtype=torch.float64, device="cpu")
    theta_mean = (theta_min + theta_max) / 2
    theta_std = (theta_max - theta_min) / np.sqrt(12)
    
    run = wandb.init(
    settings=wandb.Settings(x_disable_stats=True),
    project="forestsize",
    dir = str(run_dir),
    name=f"NPE-FMPE_{master_seed}_{n_train}sim_{batch_size}batch_{n_workers}workers",
    config={
        "n_train": n_train,
        "batch_size": batch_size,
        "n_workers": n_workers,
        "prefetch_factor": prefetch_factor,
        "master_seed": master_seed,
        "sample_size": SAMPLE_SIZE,
        "sad_method": "binned",
        "sad_size": SAD_SIZE,
        "sad_base": SAD_BASE,
        "ltt_base": LTT_BASE,
        "ltt_size": LTT_SIZE,
        "ltt_method": "binned",
        "tmrca_max": TMRCA_MAX,
        "generation_time": GEN_TIME,
        "n_parameters": 7,
        "learning_rate": 0.0005,
        "models": list(models),
        "NPE": {
            "model": "maf_rqs",
            "hidden_features": 50,
            "num_transforms": 5,
            "num_bins": 10
        },
        "FMPE": {
            "model": "mlp",
            "hidden_features": 100,
            "num_layers": 5
        },
        "z_score_theta": "manual_prior",
        "z_score_x": "none",
        "theta_mean": theta_mean.tolist(),
        "theta_std": theta_std.tolist(),
        "device": str(device)
        }
    )
        
    for model in models.values():
        model.train()
    
    # Initiate Datasets
    train_ids = range(n_train)
    
    train_dataset = SimDataset(train_ids, master_seed=master_seed)
    
    resources = {}

    monitor = ResourceMonitor(device, profile_every) if profile_every else None

    run.config.update({
        "profile_every": profile_every,
        "track_memory": monitor is not None and monitor.track_memory,
        "resource_source": monitor.source if monitor else "disabled",
    })
    
    train_loader = batched(
            DataLoader(
                train_dataset,
                batch_size=None,
                num_workers=n_workers,
                sampler=range(n_accepted, n_train),
                collate_fn=tuple,
                prefetch_factor=prefetch_factor if n_workers > 0 else None),
            batch_size
            )
    
    # Accepted
    start_count = n_accepted
    elapsed_time = 0.0
    mode = "r+" if resume else "w+"
    
    prior_store = np.lib.format.open_memmap(run_dir/"effective_prior.npy", mode=mode, dtype=np.float64, shape=(n_train, 7))
    id_store = np.lib.format.open_memmap(run_dir/"sim_ids.npy", mode=mode, dtype=np.int64, shape=(n_train,))
    sad_store = np.lib.format.open_memmap(run_dir/"SAD.npy", mode=mode, dtype=np.uint16, shape=(n_train, SAD_SIZE))
    ltt_store = np.lib.format.open_memmap(run_dir/"LTT.npy", mode=mode, dtype=np.uint16, shape=(n_train, LTT_SIZE))
    
    if prior_store.shape != (n_train, 7) or id_store.shape != (n_train,):
        raise ValueError("Incompatible training size")

    if sad_store.shape != (n_train, SAD_SIZE) or ltt_store.shape != (n_train, LTT_SIZE):
        raise ValueError("Incompatible SAD or LTT size")

    np.save(run_dir / "n_accepted.npy", np.int64(n_accepted))
    
    # Batch
    
    cumulative_wait = 0.0
    cumulative_batch_time = 0.0
    
    training_started_at = time.perf_counter()
    batch_wait_started_at = time.perf_counter()
    for batch_number, batch in enumerate(train_loader, start=last_batch + 1):
        
        profile = monitor is not None and (
            batch_number == 1
            or batch_number % profile_every == 0
            or n_accepted + len(batch) == n_train
        )
        
        batch_wait = time.perf_counter() - batch_wait_started_at
        batch_training_started_at = time.perf_counter()
        
        # Data curations
        theta, train_SAD, train_LTT, accepted_ids = zip(*batch) # train_G, train_T,
            # transforms the list batch = 
            # [(theta_1, G_1, T_1, SAD_1, LTT_1),
            #  (theta_2, G_2, T_2, SAD_2, LTT_2),
            #  ...]
            #
            # into tuples grouped by information level
            # theta = (theta_1, theta_2, ...)
            # SAD = (SAD_1, SAD_2, ...)
            # LTT = (LTT_1, LTT_2, ...)
        
        # Data curation
        
        sad_counts = np.stack(train_SAD)
        ltt_counts = np.stack(train_LTT)
        
        train_SAD = torch.as_tensor(
            sad_counts,
            dtype=torch.float32,
            device=device)
            # each SAD_i NumPy array of shape (SAD_SIZE,)
            # np.stack(SAD) combines them into a single array of shape
            # (batch_size, SAD_SIZE) with one simulation per row
            # Then convertion to tensor
        train_SAD = torch.log1p(train_SAD)
        
        theta64 = np.stack(theta).astype(np.float64, copy=False)
        theta = torch.as_tensor(theta64, dtype=torch.float64, device="cpu")
        theta_scaled = ((theta - theta_mean) / theta_std).float().to(device)
        
        train_LTT = torch.as_tensor(ltt_counts, dtype=torch.float32, device=device)
        train_LTT = torch.log1p(train_LTT)
        train_LTT = train_LTT.unsqueeze(1)
        
        inputs = {}
        
        for method in builders:
            inputs[f"{method}_embSAD"] = train_SAD
            inputs[f"{method}_embLTT"] = train_LTT
            inputs[f"{method}_embSAD_joint_embLTT"] = (train_SAD, train_LTT)
            inputs[f"{method}_rawSAD"] = train_SAD
            inputs[f"{method}_rawSAD_joint_embLTT"] = (train_SAD, train_LTT)
        
        losses = {}
        model_metrics = {}
        
        for name, model in models.items():
            optimizer = optimizers[name]
            
            if profile:
                monitor.start_model()

            loss = model(theta_scaled, inputs[name])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Invalid {name} loss at batch {batch_number}")
            loss.backward()
            optimizer.step()
            
            if profile:
                model_metrics.update(monitor.end_model(name))
                
            losses[f"train/loss_{name}"] = loss.item()
            
            optimizer.zero_grad(set_to_none=True)
            
        end = n_accepted + len(batch)
        prior_store[n_accepted:end] = theta64
        id_store[n_accepted:end] = accepted_ids
        sad_store[n_accepted:end] = sad_counts
        ltt_store[n_accepted:end] = ltt_counts
        n_accepted = end
        
        # Save periodically and after the last batch.
        if batch_number % checkpoint_every == 0 or n_accepted == n_train:

            # Save simulated data to disk.
            prior_store.flush()
            id_store.flush()
            sad_store.flush()
            ltt_store.flush()

            # Store the current training state.
            checkpoint = {
                "batch": batch_number,
                "n_accepted": n_accepted,
                "settings": (n_train, batch_size, master_seed),
                "models": {
                    name: model.state_dict()
                    for name, model in models.items()
                },
                "optimizers": {
                    name: optimizer.state_dict()
                    for name, optimizer in optimizers.items()
                }
            }

            # Save the new checkpoint before replacing the previous one.
            torch.save(checkpoint, run_dir / "checkpoint.tmp")

            os.replace(
                run_dir / "checkpoint.tmp",
                run_dir / "checkpoint.pt"
            )

            # Update the number of saved simulations.
            np.save(run_dir / "n_accepted.npy", np.int64(n_accepted))
            
        batch_training_time = (
            time.perf_counter() - batch_training_started_at
        )
        
        elapsed_time = time.perf_counter() - training_started_at
        cumulative_wait += batch_wait
        cumulative_batch_time += batch_wait + batch_training_time
        
        metrics = {
            # Losses
            **losses,
            **model_metrics,
        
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
                (n_accepted - start_count) / elapsed_time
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
            
            
            
        if profile:
            resources = monitor.metrics(n_accepted - start_count)
            metrics.update(resources)
        
        run.log(metrics, step=batch_number)
        
        batch_wait_started_at = time.perf_counter()

    # Final resource monitoring
    loop_wall_seconds = time.perf_counter() - training_started_at
    end_resources = resources
    
    output_save_started_at = time.perf_counter()
    
    # Save effective prior
    prior_store.flush()
    id_store.flush()
    sad_store.flush()
    ltt_store.flush()

    np.save(run_dir/"n_accepted.tmp.npy", np.int64(n_accepted))
    os.replace(run_dir/"n_accepted.tmp.npy", run_dir/"n_accepted.npy")

    del prior_store
    del id_store
    del sad_store
    del ltt_store

    # Save standardization moments
    np.savez(
        run_dir/"theta_standardization.npz",
        master_seed=np.int64(master_seed),
        mean=theta_mean.cpu().numpy(),
        std=theta_std.cpu().numpy()
    )

    # Save final trained models
    model_save_started_at = time.perf_counter()
    
    for name, model in models.items():
        torch.save(model.state_dict(), run_dir / f"final_{name}.pt")
    
    model_save_seconds = time.perf_counter() - model_save_started_at
    output_save_seconds = time.perf_counter() - output_save_started_at

    # W&B artifact
    artifact_prepare_started_at = time.perf_counter()
    
    artifact = wandb.Artifact(
        name="forestsize-NPE-FMPE-models",
        type="model"
    )
    
    for name in models:
        artifact.add_file(str(run_dir / f"final_{name}.pt"))
    
    for filename in (
        "effective_prior.npy",
        "n_accepted.npy",
        "sim_ids.npy",
        "theta_standardization.npz"
    ):
        artifact.add_file(str(run_dir/filename))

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
    
    print(
        f"WANDB_FINISH_SECONDS={time.perf_counter() - finish_started_at:.3f}",
        flush=True
    )

    run.finish()