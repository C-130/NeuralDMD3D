import numpy as np
import scipy
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from data_generation import generate_orbiting_hs, generate_shearing_hs
import os
import wandb
import optax
import equinox as eqx
from neuraldmd import NeuralDMD
from training import train_model_wandb, train_model_local
from utils import read_json, write_json, psnr, deg_to_rad, rad_to_deg
from dataloader import Dataloader
from pathlib import Path
from visualization import visualize_ground_truth, visualize_neuraldmd_results
import math
import random
from dotenv import load_dotenv


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(f"{PROJECT_DIR}/.env")
random_seed = 254
case_names = ["orbiting_hs", "shearing_hs", "2_orbiting_hs"]
sparsities = [1.0, 0.8, 0.5, 0.2]
data_parameter_case1 = {
    "resolution": 64,
    "frames": 128,
    "cycles": 2.5,
    "axis_lat": 60.0,
    "axis_long": 30.0,
    "orbit_radius": 0.4,
    "sigma": 0.06
}
data_parameter_case2 = {
    "resolution": 64,
    "frames": 128,
    "fov": 20.0,
    "spin": 0.2,
    "orbit_radius": 7.0,
    "sigma": 0.5,
    "mass_solar": 4.154e6,
    "duration_seconds": 3600.0
}
data_parameter_case3 = {
    "resolution": 64,
    "frames": 128,
    "cycles1": 2.5,
    "cycles2": 2.5 * (0.4 / 0.75) ** (2 / 3),
    "axis_lat1": 60.0,
    "axis_long1": 30.0,
    "axis_lat2": 45.0,
    "axis_long2": -45.0,
    "orbit_radius1": 0.4,
    "orbit_radius2": 0.75,
    "sigma1": 0.06,
    "sigma2": 0.04
}
data_parameters = [data_parameter_case1, data_parameter_case2, data_parameter_case3]
hyperparameters = {
    "random_seed": random_seed,
    "rank": 60,
    "hidden_size": 512,
    "hidden_layers": 8,
    "num_frequencies": 6,
    "temporal_latent_dim": 32,
    "temporal_hidden": 64,
    "temporal_hidden_layers": 2,
    "use_b": True,
    "time_scale": 320,
    "batch_size": 4096,
    "eval_batch_size": 16384,
    "time_fraction": 0.25,
    "norm_method": "Max",
    "beta_mae": 0.0,
    "beta_neg": 0.0,
    "lr": 1e-4,
    "noise_scale": 4e-3,
    "weight_decay": 1e-4
}
render_setting = {
    "resolution": 128,
    "frames": 128,
    "camera_r": 20.0,
    "view_lat": 60.0,
    "view_long": 30.0,
    "img_size": 0.2,
    "focal_length": 1.0,
    "near_radius": 18.0,
    "far_radius": 22.0,
    "n_samples": 128,
    "sigma_scale": 64.0,
    "bounding_box": True,
    "bounding_box_thickness": 0.05,
    "bg_white": True,
    "spatial_batch_size": 4096,
    "color_map": "seismic",
    "const_sigma": False
}

if __name__ == "__main__":
    random.seed(random_seed)
    np.random.seed(random_seed)
    case_num = 2
    sparsity_num = 0
    generate_data = False
    train = False
    visualize_generated = False
    visualize_results = True
    if generate_data:
        if case_num == 0:
            os.makedirs(f"{SCRIPT_DIR}/data/{case_names[0]}", exist_ok=True)
            ground_truth = generate_orbiting_hs(
                data_parameter_case1["resolution"],
                data_parameter_case1["frames"],
                data_parameter_case1["cycles"],
                deg_to_rad(90 - data_parameter_case1["axis_lat"]),
                deg_to_rad(data_parameter_case1["axis_long"]),
                data_parameter_case1["orbit_radius"],
                data_parameter_case1["sigma"]
            )
            ground_truth = np.array(ground_truth, dtype=np.float32)
            np.save(f"{SCRIPT_DIR}/data/{case_names[0]}/emission_data.npy", ground_truth)
        if case_num == 1:
            os.makedirs(f"{SCRIPT_DIR}/data/{case_names[1]}", exist_ok=True)
            ground_truth = generate_shearing_hs(
                data_parameter_case2["resolution"],
                data_parameter_case2["frames"],
                data_parameter_case2["fov"],
                data_parameter_case2["spin"],
                data_parameter_case2["orbit_radius"],
                data_parameter_case2["sigma"],
                data_parameter_case2["mass_solar"],
                data_parameter_case2["duration_seconds"]
            )
            np.save(f"{SCRIPT_DIR}/data/{case_names[1]}/emission_data.npy", ground_truth)
        if case_num == 2:
            os.makedirs(f"{SCRIPT_DIR}/data/{case_names[2]}", exist_ok=True)
            fields1 = generate_orbiting_hs(
                data_parameter_case3["resolution"],
                data_parameter_case3["frames"],
                data_parameter_case3["cycles1"],
                deg_to_rad(90 - data_parameter_case3["axis_lat1"]),
                deg_to_rad(data_parameter_case3["axis_long1"]),
                data_parameter_case3["orbit_radius1"],
                data_parameter_case3["sigma1"]
            )
            fields2 = generate_orbiting_hs(
                data_parameter_case3["resolution"],
                data_parameter_case3["frames"],
                data_parameter_case3["cycles2"],
                deg_to_rad(90 - data_parameter_case3["axis_lat2"]),
                deg_to_rad(data_parameter_case3["axis_long2"]),
                data_parameter_case3["orbit_radius2"],
                data_parameter_case3["sigma2"]
            )
            ground_truth = (fields1 + fields2) / 2
            ground_truth = np.array(ground_truth, dtype=np.float32)
            np.save(f"{SCRIPT_DIR}/data/{case_names[2]}/emission_data.npy", ground_truth)
    if visualize_generated:
        visualize_ground_truth(
            f"{SCRIPT_DIR}/data",
            case_names[case_num],
            render_setting["resolution"],
            render_setting["camera_r"],
            deg_to_rad(90 - render_setting["view_lat"]),
            deg_to_rad(render_setting["view_long"]),
            render_setting["img_size"],
            render_setting["focal_length"],
            render_setting["near_radius"],
            render_setting["far_radius"],
            render_setting["n_samples"],
            render_setting["sigma_scale"],
            bounding_box=render_setting["bounding_box"],
            bounding_box_thickness=render_setting["bounding_box_thickness"],
            bg_white=render_setting["bg_white"],
            color_map=render_setting["color_map"],
            const_sigma=render_setting["const_sigma"]
        )
    if train:
        use_wandb = False
        training_case_name = "_".join([case_names[case_num], "full" if sparsity_num == 0 else str(int(sparsities[sparsity_num] * 100))])
        fields = np.load(f"{SCRIPT_DIR}/data/{case_names[case_num]}/emission_data.npy")
        t, nx, ny, nz = fields.shape
        n = nx * ny * nz
        fields = fields.reshape((t, -1))
        coords = np.stack(np.meshgrid(
                    (np.arange(nx, dtype=np.float32) + 0.5) * (2 / nx) - 1.0,
                    (np.arange(ny, dtype=np.float32) + 0.5) * (2 / ny) - 1.0,
                    (np.arange(nz, dtype=np.float32) + 0.5) * (2 / nz) - 1.0,
                    indexing="ij"
                ), axis=-1)
        coords = coords.reshape(-1, 3)
        times = np.linspace(0, 1, t, dtype=np.float32)
        train_fields = fields
        train_coords = coords
        train_times = times
        if sparsity_num > 0:
            sparsity = sparsities[sparsity_num]
            chosen_t = round(sparsity * t)
            chosen_n = round(sparsity * n)
            chosen_time_idx = np.random.choice(t, chosen_t, replace=False)
            chosen_spatial_idx = np.random.choice(n, chosen_n, replace=False)
            train_coords = coords[chosen_spatial_idx]
            train_times = times[chosen_time_idx]
            train_fields = fields[chosen_time_idx[:, None], chosen_spatial_idx]
        train_data = (jnp.array(train_coords, dtype=jnp.float32), jnp.array(train_times, dtype=jnp.float32), jnp.array(train_fields, dtype=jnp.float32))
        epochs = 400
        resume = False
        epoch_start = 0
        save_interval = 100
        eval = False
        eval_data = None
        if sparsity_num > 0:
            eval = True
            eval_data = (jnp.array(coords, dtype=jnp.float32), jnp.array(times, jnp.float32), jnp.array(fields, jnp.float32))
        if use_wandb:
            wandb_settings = {
                "entity": "stingray-university-of-toronto",
                "project": "neuraldmd-3d-direct"
            }
            if not wandb.login(prompt=False):
                raise RuntimeError("W&B authentication failed")
            trained_model = train_model_wandb(
                train_data,
                wandb_settings,
                training_case_name,
                resume,
                epochs,
                epoch_start,
                save_interval,
                eval=eval,
                eval_data=eval_data,
                hyperparams=hyperparameters,
                root_dir=f"{SCRIPT_DIR}/training_wandb"
            )
        else:
            trained_model = train_model_local(
                train_data,
                training_case_name,
                resume,
                epochs,
                epoch_start,
                save_interval,
                eval=eval,
                eval_data=eval_data,
                hyperparams=hyperparameters,
                root_dir=f"{SCRIPT_DIR}/training_local"
            )
    if visualize_results:
        recon = True
        dynamic_modes = False
        modes_static = False
        full_case_name = "_".join([case_names[case_num], str(int(sparsities[sparsity_num] * 100)) if sparsity_num > 0 else "full"])
        os.makedirs(f"{SCRIPT_DIR}/results/{full_case_name}", exist_ok=True)
        visualize_neuraldmd_results(
            f"{SCRIPT_DIR}/training_local",
            f"{SCRIPT_DIR}/results",
            full_case_name,
            render_setting["frames"],
            render_setting["resolution"],
            render_setting["camera_r"],
            deg_to_rad(90 - render_setting["view_lat"]),
            deg_to_rad(render_setting["view_long"]),
            render_setting["img_size"],
            render_setting["focal_length"],
            render_setting["near_radius"],
            render_setting["far_radius"],
            render_setting["n_samples"],
            render_setting["sigma_scale"],
            spatial_batch_size=render_setting["spatial_batch_size"],
            bounding_box=render_setting["bounding_box"],
            bounding_box_thickness=render_setting["bounding_box_thickness"],
            recon=recon,
            dynamic_modes=dynamic_modes,
            modes_static=modes_static,
            bg_white=render_setting["bg_white"],
            color_map=render_setting["color_map"],
            const_sigma=render_setting["const_sigma"]
        )
