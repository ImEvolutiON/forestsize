import sys
import time
import subprocess
import gc
import psutil
import torch
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from pympler.asizeof import asizeof
from forestsize.simulation import SumStat
from forestsize.parameters import SAMPLE_SIZE



def monitor_ram(stop):
    parent = psutil.Process()
    metric = "pss" if sys.platform.startswith("linux") else "uss"
    peak_bytes = None

    previous_cpu_s = {}                   # Last CPU reading for each observed process.
    total_cpu_s = 0.0                     # CPU seconds consumed by the parent and its workers.
    started_at = time.perf_counter()       # Wall-clock start of the monitoring period.
    first_sample = True                   # Use existing processes as the starting baseline.
    final_sample = False                  # Take one last reading after training ends.

    while True:
        total_bytes = 0
        complete_sample = True

        for process in [parent, *parent.children(recursive=True)]:
            try:
                key = (process.pid, process.create_time())  # Identify this process even if its PID is reused.
                times = process.cpu_times()
                current_cpu_s = times.user + times.system  # CPU seconds since this process started.

                if key in previous_cpu_s:
                    total_cpu_s += current_cpu_s - previous_cpu_s[key]
                elif not first_sample:
                    total_cpu_s += current_cpu_s           # Include work done before a new worker's first reading.

                previous_cpu_s[key] = current_cpu_s
                total_bytes += getattr(process.memory_full_info(), metric)

            except psutil.NoSuchProcess:
                continue
            except (psutil.AccessDenied, AttributeError):
                complete_sample = False
                continue

        if complete_sample and (peak_bytes is None or total_bytes > peak_bytes):
            peak_bytes = total_bytes

        first_sample = False
        if final_sample:
            break
        final_sample = stop.wait(0.5)

    mean_cpus = total_cpu_s / (time.perf_counter() - started_at)
    peak_ram_mib = None if peak_bytes is None else peak_bytes / 2**20
    return metric.upper(), peak_ram_mib, mean_cpus



def benchmark_one_sim(sim_id=0):
    start = time.perf_counter()
    theta, G, T, SAD, LTT, seeds = SumStat(sim_id)
    print(f"Simulation {sim_id} : {time.perf_counter() - start:.3f} s")

    print(f"theta : RAM ≈ {asizeof(theta) / 2**20:.3f} Mio | entrée GPU float32 = {theta.size * 4 / 2**20:.3f} Mio")
    print(f"G     : RAM ≈ {asizeof(G) / 2**20:.3f} Mio | GPU = 0")
    print(f"T     : RAM ≈ {asizeof(T) / 2**20:.3f} Mio | GPU = 0")
    print(f"SAD   : RAM ≈ {(SAD.base.nbytes + sys.getsizeof(SAD)) / 2**20:.3f} Mio | entrée GPU float32 = {SAD.size * 4 / 2**20:.3f} Mio")
    print(f"LTT   : RAM ≈ {asizeof(LTT) / 2**20:.3f} Mio | entrée GPU après padding = {SAMPLE_SIZE * 4 / 2**20:.3f} Mio")
    print(f"seeds : RAM ≈ {asizeof(seeds) / 2**20:.3f} Mio | GPU = 0")
    



def benchmark_mean_sim(sim_ids):
    
    total_time = ram_theta = ram_G = ram_T = ram_SAD = ram_LTT = ram_seeds = 0
    gpu_theta = gpu_SAD = gpu_LTT = 0
    
    for sim_id in range(0, 2 * sim_ids, 2):
        started_at = time.perf_counter()
        theta, G, T, SAD, LTT, seeds = SumStat(sim_id)
        total_time += time.perf_counter() - started_at
        
        ram_theta += asizeof(theta)
        ram_G += asizeof(G)
        ram_T += asizeof(T)
        ram_SAD += SAD.base.nbytes + sys.getsizeof(SAD)
        ram_LTT += asizeof(LTT)
        ram_seeds += asizeof(seeds)
        
        gpu_theta += theta.size * 4 # float32
        gpu_SAD += SAD.size * 4 # float32
        gpu_LTT += SAMPLE_SIZE * 4 # float32
        
        del theta, G, T, SAD, LTT, seeds
        gc.collect()

    print(f"{sim_ids} simulations | temps moyen = {total_time / sim_ids:.3f} s")
    print(f"theta : RAM moyenne ≈ {ram_theta / sim_ids / 2**20:.3f} Mio | entrée GPU = {gpu_theta / sim_ids / 2**20:.3f} Mio")
    print(f"G     : RAM moyenne ≈ {ram_G / sim_ids / 2**20:.3f} Mio | GPU = 0")
    print(f"T     : RAM moyenne ≈ {ram_T / sim_ids / 2**20:.3f} Mio | GPU = 0")
    print(f"SAD   : RAM moyenne ≈ {ram_SAD / sim_ids / 2**20:.3f} Mio | entrée GPU = {gpu_SAD / sim_ids / 2**20:.3f} Mio")
    print(f"LTT   : RAM moyenne ≈ {ram_LTT / sim_ids / 2**20:.3f} Mio | entrée GPU = {gpu_LTT / sim_ids / 2**20:.3f} Mio")
    print(f"seeds : RAM moyenne ≈ {ram_seeds / sim_ids / 2**20:.3f} Mio | GPU = 0")




def benchmark_several_sim(sim_ids):
    
    total_time = ram_theta = ram_G = ram_T = ram_SAD = ram_LTT = ram_seeds = 0
    gpu_theta = gpu_SAD = gpu_LTT = 0
    
    for sim_id in range(0, 2 * sim_ids, 2):
        started_at = time.perf_counter()
        theta, G, T, SAD, LTT, seeds = SumStat(sim_id)
        total_time += time.perf_counter() - started_at
        
        ram_theta += asizeof(theta)
        ram_G += asizeof(G)
        ram_T += asizeof(T)
        ram_SAD += SAD.base.nbytes + sys.getsizeof(SAD)
        ram_LTT += asizeof(LTT)
        ram_seeds += asizeof(seeds)

        gpu_theta += theta.size * 4 # float32
        gpu_SAD += SAD.size * 4 # float32
        gpu_LTT += SAMPLE_SIZE * 4 # float32
        
        cumulative_ram = ram_theta + ram_G + ram_T + ram_SAD + ram_LTT + ram_seeds
        
        print(f"{cumulative_ram}")
        
        del theta, G, T, SAD, LTT, seeds
        gc.collect()

    print(f"{sim_ids} simulations produites successivement en {total_time:.3f} s")
    print(f"theta cumulés ≈ {ram_theta / 2**20:.3f} Mio")
    print(f"G cumulés     ≈ {ram_G / 2**20:.3f} Mio")
    print(f"T cumulés     ≈ {ram_T / 2**20:.3f} Mio")
    print(f"SAD cumulés   ≈ {ram_SAD / 2**20:.3f} Mio")
    print(f"LTT cumulés   ≈ {ram_LTT / 2**20:.3f} Mio")
    print(f"seeds cumulés ≈ {ram_seeds / 2**20:.3f} Mio")



def benchmark_trial(cpus, workers, batch_size, prefetch, n_train, validation_epoch):
    process = psutil.Process()
    allowed_cpus = sorted(process.cpu_affinity())

    if not 1 <= cpus <= len(allowed_cpus):
        raise ValueError(f"{cpus} CPU demandés, {len(allowed_cpus)} accessibles")

    process.cpu_affinity(allowed_cpus[:cpus])
    
    from forestsize.inference import ModelTraining

    if not torch.cuda.is_available():
        raise RuntimeError("Aucun GPU disponible")

    prefetch = prefetch if workers > 0 else None
    print(f"CPU={cpus} | workers={workers} | batch={batch_size} | prefetch={prefetch}", flush=True)

    torch.manual_seed(123456)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    stop = Event()  # Tells the RAM monitor when the trial is over.

    with ThreadPoolExecutor(max_workers=1) as monitor:
        ram_result = monitor.submit(monitor_ram, stop)  # Start sampling RAM in the background.

        try:
            start = time.perf_counter()
            first_wait, later_wait = ModelTraining(
                n_train=n_train,
                validation_epoch=validation_epoch,
                n_workers=workers,
                batch_size=batch_size,
                prefetch_factor=prefetch,
                benchmark_run=True,
                loss_csv_path=f"loss_cpu{cpus}_w{workers}_b{batch_size}_p{prefetch}_n{n_train}_v{validation_epoch}.csv",
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        finally:
            stop.set()  # Also stop the monitor if training raises an exception.

        ram_metric, peak_ram_mib, mean_cpus = ram_result.result()
        
    reserved_cpus = os.getenv("SLURM_CPUS_PER_TASK", "hors Slurm")
    ram_display = "indisponible" if peak_ram_mib is None else f"{peak_ram_mib:.0f} Mio ({ram_metric})"
    
    print(
        f"durée train+val={elapsed:.2f} s | "
        f"débit global={n_train / elapsed:.3f} simulations train/s | "
        f"attente premier batch={first_wait:.2f} s | "
        f"attente autres batches={later_wait:.2f} s | "
        f"CPU réservés Slurm={reserved_cpus} | "
        f"CPU autorisés={cpus} | "
        f"CPU utilisés en moyenne≈{mean_cpus:.2f} ({100 * mean_cpus / cpus:.1f} % des autorisés) | "
        f"pic RAM observé={ram_display} | "
        f"pic VRAM réservée={torch.cuda.max_memory_reserved() / 2**20:.1f} Mio",
        flush=True,
    )
    
    
def benchmark(cpu_counts, worker_counts, batch_sizes, prefetch_factors, *, n_train, validation_epoch):
    for cpus in cpu_counts:
        for workers in worker_counts:
            for batch_size in batch_sizes:
                for prefetch in (prefetch_factors if workers > 0 else [0]):
                    subprocess.run(
                        [
                            sys.executable, __file__,
                            str(cpus), str(workers), str(batch_size),
                            str(prefetch), str(n_train), str(validation_epoch),
                        ],
                        check=True,
                    )


# MESURER LES TAILLES DES EMBEDINGS AUSSI + maybe déplacer l'embedding ou le calcul de la likelihood exacte
# directement dans le worker permettrait de réduire la RAM et on del G et T à la fin ?
# SumStat renverrait donc SAD embSAD etc...


if __name__ == "__main__":
    if len(sys.argv) > 1:
        benchmark_trial(*map(int, sys.argv[1:]))
    else:
        benchmark(
            cpu_counts=[2],
            worker_counts=[1, 2],
            batch_sizes=[2, 4],
            prefetch_factors=[1, 2],
            n_train=16,
            validation_epoch=4,
        )