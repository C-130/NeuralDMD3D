import ipyvolume as ipv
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
from visualization import NeuralDMDIPVolumeVisualizer, NeuralDMDRaytraceVisualizer, plot_exp_eigen, plot_history, visualize_ground_truth
import math
import random
from configs import case_names, sparsities, full_case_names, data_parameters, hyperparameters, render_settings, run_settings, now_run, random_seed, use_wandb
from dotenv import load_dotenv


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    for case_num, sparsity_num in now_run:
        print(f"Running {full_case_names[(case_num, sparsity_num)]}.", flush=True)
        random.seed(random_seed)
        np.random.seed(random_seed)
        run_setting = run_settings[(case_num, sparsity_num)]
        render_setting = render_settings[case_num]
        if run_setting["generate_data"]:
            if case_num == 0:
                os.makedirs(f"{SCRIPT_DIR}/data/{case_names[0]}", exist_ok=True)
                ground_truth = generate_orbiting_hs(
                    data_parameters[0]["resolution"],
                    data_parameters[0]["frames"],
                    data_parameters[0]["cycles"],
                    deg_to_rad(90 - data_parameters[0]["axis_lat"]),
                    deg_to_rad(data_parameters[0]["axis_long"]),
                    data_parameters[0]["orbit_radius"],
                    data_parameters[0]["sigma"]
                )
                ground_truth = np.array(ground_truth, dtype=np.float32)
                np.save(f"{SCRIPT_DIR}/data/{case_names[0]}/emission_data.npy", ground_truth)
            if case_num == 1:
                os.makedirs(f"{SCRIPT_DIR}/data/{case_names[1]}", exist_ok=True)
                ground_truth = generate_shearing_hs(
                    data_parameters[1]["resolution"],
                    data_parameters[1]["frames"],
                    data_parameters[1]["fov"],
                    data_parameters[1]["spin"],
                    data_parameters[1]["orbit_radius"],
                    data_parameters[1]["sigma"],
                    data_parameters[1]["mass_solar"],
                    data_parameters[1]["duration_seconds"]
                )
                np.save(f"{SCRIPT_DIR}/data/{case_names[1]}/emission_data.npy", ground_truth)
            if case_num == 2:
                os.makedirs(f"{SCRIPT_DIR}/data/{case_names[2]}", exist_ok=True)
                fields1 = generate_orbiting_hs(
                    data_parameters[2]["resolution"],
                    data_parameters[2]["frames"],
                    data_parameters[2]["cycles1"],
                    deg_to_rad(90 - data_parameters[2]["axis_lat1"]),
                    deg_to_rad(data_parameters[2]["axis_long1"]),
                    data_parameters[2]["orbit_radius1"],
                    data_parameters[2]["sigma1"]
                )
                fields2 = generate_orbiting_hs(
                    data_parameters[2]["resolution"],
                    data_parameters[2]["frames"],
                    data_parameters[2]["cycles2"],
                    deg_to_rad(90 - data_parameters[2]["axis_lat2"]),
                    deg_to_rad(data_parameters[2]["axis_long2"]),
                    data_parameters[2]["orbit_radius2"],
                    data_parameters[2]["sigma2"]
                )
                ground_truth = (fields1 + fields2) / 2
                ground_truth = np.array(ground_truth, dtype=np.float32)
                np.save(f"{SCRIPT_DIR}/data/{case_names[2]}/emission_data.npy", ground_truth)
        if run_setting["visualize_generated"]:
            fields = np.load(f"{SCRIPT_DIR}/data/{case_names[case_num]}/emission_data.npy")
            visualize_ground_truth(
                fields,
                render_setting["resolution"],
                render_setting["camera_r_raytrace"],
                deg_to_rad(90 - render_setting["view_lat"]),
                deg_to_rad(render_setting["view_long"]),
                render_setting["img_size"],
                render_setting["focal_length"],
                render_setting["near_radius"],
                render_setting["far_radius"],
                render_setting["n_samples"],
                render_setting["sigma_scale"],
                f"{SCRIPT_DIR}/data/{case_names[case_num]}/ground_truth.gif",
                bounding_box=render_setting["bounding_box"],
                bounding_box_thickness=render_setting["bounding_box_thickness"],
                bg_white=render_setting["bg_white"],
                color_map=render_setting["color_map_raytrace"]
            )
        if run_setting["train"]:
            full_case_name = full_case_names[(case_num, sparsity_num)]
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
            eval = False
            eval_data = None
            if sparsity_num > 0:
                eval = True
                eval_data = (jnp.array(coords, dtype=jnp.float32), jnp.array(times, jnp.float32), jnp.array(fields, jnp.float32))
            if use_wandb:
                load_dotenv(f"{SCRIPT_DIR}/.env")
                wandb_settings = {
                    "entity": "stingray-university-of-toronto",
                    "project": "neuraldmd-3d-direct"
                }
                if not wandb.login(prompt=False):
                    raise RuntimeError("W&B authentication failed")
                trained_model = train_model_wandb(
                    train_data,
                    wandb_settings,
                    full_case_name,
                    run_setting["resume"],
                    run_setting["epochs"],
                    run_setting["epoch_start"],
                    run_setting["save_interval"],
                    eval=eval,
                    eval_data=eval_data,
                    hyperparams=hyperparameters[(case_num, sparsity_num)],
                    root_dir=f"{SCRIPT_DIR}/training_wandb"
                )
            else:
                trained_model = train_model_local(
                    train_data,
                    full_case_name,
                    run_setting["resume"],
                    run_setting["epochs"],
                    run_setting["epoch_start"],
                    run_setting["save_interval"],
                    eval=eval,
                    eval_data=eval_data,
                    hyperparams=hyperparameters[(case_num, sparsity_num)],
                    root_dir=f"{SCRIPT_DIR}/training_local"
                )
        if run_setting["visualize_results"]:
            full_case_name = full_case_names[(case_num, sparsity_num)]
            model = NeuralDMD(
                hyperparameters[(case_num, sparsity_num)]["rank"],
                jax.random.PRNGKey(hyperparameters[(case_num, sparsity_num)]["random_seed"]),
                hidden_size=hyperparameters[(case_num, sparsity_num)]["hidden_size"],
                hidden_layers=hyperparameters[(case_num, sparsity_num)]["hidden_layers"],
                num_frequencies=hyperparameters[(case_num, sparsity_num)]["num_frequencies"],
                temporal_latent_dim=hyperparameters[(case_num, sparsity_num)]["temporal_latent_dim"],
                temporal_hidden=hyperparameters[(case_num, sparsity_num)]["temporal_hidden"],
                temporal_hidden_layers=hyperparameters[(case_num, sparsity_num)]["temporal_hidden_layers"],
                use_b=hyperparameters[(case_num, sparsity_num)]["use_b"]
            )
            if use_wandb:
                model_dir = f"{SCRIPT_DIR}/training_wandb"
            else:
                model_dir = f"{SCRIPT_DIR}/training_local"
            result_dir = f"{SCRIPT_DIR}/results/"
            os.makedirs(f"{result_dir}/{full_case_name}", exist_ok=True)
            model = eqx.tree_deserialise_leaves(f"{model_dir}/{full_case_name}/best_model.eqx", model)
            alpha, theta = model.temporal_omega()
            omega = alpha + 1j * theta
            time_scale = hyperparameters[(case_num, sparsity_num)]["time_scale"]
            exp_eigen = jnp.exp(omega)
            mode_significant = jnp.abs(exp_eigen) >= 0.99
            sorted_mode_idx = jnp.argsort(jnp.abs(theta))
            sorted_significant_mode_idx = sorted_mode_idx[mode_significant[sorted_mode_idx]]

            # Visualizers use the convention: mode_idx=0 is DC, and mode_idx in [1, r_half]
            # refers to `w_half[:, mode_idx-1]`.
            sorted_mode_idx_vis = sorted_mode_idx + 1
            sorted_significant_mode_idx_vis = sorted_significant_mode_idx + 1
            raytrace_visualizer = NeuralDMDRaytraceVisualizer(
                model,
                time_scale,
                render_setting["resolution"],
                render_setting["camera_r_raytrace"],
                deg_to_rad(90 - render_setting["view_lat"]),
                deg_to_rad(render_setting["view_long"]),
                render_setting["img_size"],
                render_setting["focal_length"],
                render_setting["near_radius"],
                render_setting["far_radius"],
                render_setting["n_samples"],
                render_setting["spatial_batch_size"],
                render_setting["frames"]
            )
            if run_setting["visualize_recon"]:
                raytrace_visualizer.render_recon(
                    f"{result_dir}/{full_case_name}/reconstruction.gif", 
                    render_setting["color_map_raytrace"], 
                    render_setting["sigma_scale"], 
                    render_setting["bounding_box"],
                    render_setting["bounding_box_thickness"]
                )
            if run_setting["visualize_dynamic_modes"]:
                mode_idx = sorted_significant_mode_idx_vis if run_setting["dynamic_modes_significant_only"] else sorted_mode_idx_vis
                mode_idx = mode_idx[: run_setting["dynamic_modes_cutoff"]]
                for i in range(len(mode_idx)):
                    print(f"Sorted mode {i + 1}.", flush=True)
                    raytrace_visualizer.render_dynamic_mode(
                        int(jax.device_get(mode_idx[i])),
                        f"{result_dir}/{full_case_name}/sorted_mode_{i + 1}_real.gif",
                        f"{result_dir}/{full_case_name}/sorted_mode_{i + 1}_imag.gif",
                        render_setting["color_map_raytrace"],
                        render_setting["sigma_scale"],
                        render_setting["bounding_box"],
                        render_setting["bounding_box_thickness"],
                        render_setting["bg_white"]
                    )
            if run_setting["visualize_ipv"]:
                ipv_visualizer = NeuralDMDIPVolumeVisualizer(
                    model,
                    time_scale,
                    render_setting["res_ipv"],
                    render_setting["color_map_ipv"]
                )
                ipv_visualizer.set_rendering_params(
                    deg_to_rad(90 - render_setting["view_lat"]),
                    deg_to_rad(render_setting["view_long"]),
                    render_setting["camera_r_ipv"]
                )
                mode_idx = sorted_significant_mode_idx_vis if run_setting["ipv_significant_only"] else sorted_mode_idx_vis
                mode_idx = mode_idx[: run_setting["ipv_modes_cutoff"]]
                for i in range(len(mode_idx)):
                    print(f"Sorted mode {i + 1}.", flush=True)
                    for time in run_setting["ipv_times"]:
                        ipv_visualizer.save_volume_real(
                            int(jax.device_get(mode_idx[i])), 
                            time, 
                            run_setting["ipv_html"],
                            f"{result_dir}/{full_case_name}/sorted_mode_{i + 1}_t_{str(int(time * 100))}_real.html",
                            run_setting["ipv_npy"],
                            f"{result_dir}/{full_case_name}/sorted_mode_{i + 1}_t_{str(int(time * 100))}_real.npy"
                        )
                        ipv_visualizer.save_volume_imag(
                            int(jax.device_get(mode_idx[i])), 
                            time, 
                            run_setting["ipv_html"],
                            f"{result_dir}/{full_case_name}/sorted_mode_{i + 1}_t_{str(int(time * 100))}_imag.html",
                            run_setting["ipv_npy"],
                            f"{result_dir}/{full_case_name}/sorted_mode_{i + 1}_t_{str(int(time * 100))}_imag.npy"
                        )
            plot_exp_eigen(np.array(exp_eigen), "Exp of eigenvalues", f"{result_dir}/{full_case_name}/exp_eigen.png")
            plot_history(model_dir, result_dir, full_case_name, run_setting["epochs"])


# if __name__ == "__main__":
#     random.seed(random_seed)
#     np.random.seed(random_seed)
#     case_num = 0
#     sparsity_num = 0
#     generate_data = False
#     train = False
#     visualize_generated = False
#     visualize_results = True
#     if generate_data:
#         if case_num == 0:
#             os.makedirs(f"{SCRIPT_DIR}/data/{case_names[0]}", exist_ok=True)
#             ground_truth = generate_orbiting_hs(
#                 data_parameter_case1["resolution"],
#                 data_parameter_case1["frames"],
#                 data_parameter_case1["cycles"],
#                 deg_to_rad(90 - data_parameter_case1["axis_lat"]),
#                 deg_to_rad(data_parameter_case1["axis_long"]),
#                 data_parameter_case1["orbit_radius"],
#                 data_parameter_case1["sigma"]
#             )
#             ground_truth = np.array(ground_truth, dtype=np.float32)
#             np.save(f"{SCRIPT_DIR}/data/{case_names[0]}/emission_data.npy", ground_truth)
#         if case_num == 1:
#             os.makedirs(f"{SCRIPT_DIR}/data/{case_names[1]}", exist_ok=True)
#             ground_truth = generate_shearing_hs(
#                 data_parameter_case2["resolution"],
#                 data_parameter_case2["frames"],
#                 data_parameter_case2["fov"],
#                 data_parameter_case2["spin"],
#                 data_parameter_case2["orbit_radius"],
#                 data_parameter_case2["sigma"],
#                 data_parameter_case2["mass_solar"],
#                 data_parameter_case2["duration_seconds"]
#             )
#             np.save(f"{SCRIPT_DIR}/data/{case_names[1]}/emission_data.npy", ground_truth)
#         if case_num == 2:
#             os.makedirs(f"{SCRIPT_DIR}/data/{case_names[2]}", exist_ok=True)
#             fields1 = generate_orbiting_hs(
#                 data_parameter_case3["resolution"],
#                 data_parameter_case3["frames"],
#                 data_parameter_case3["cycles1"],
#                 deg_to_rad(90 - data_parameter_case3["axis_lat1"]),
#                 deg_to_rad(data_parameter_case3["axis_long1"]),
#                 data_parameter_case3["orbit_radius1"],
#                 data_parameter_case3["sigma1"]
#             )
#             fields2 = generate_orbiting_hs(
#                 data_parameter_case3["resolution"],
#                 data_parameter_case3["frames"],
#                 data_parameter_case3["cycles2"],
#                 deg_to_rad(90 - data_parameter_case3["axis_lat2"]),
#                 deg_to_rad(data_parameter_case3["axis_long2"]),
#                 data_parameter_case3["orbit_radius2"],
#                 data_parameter_case3["sigma2"]
#             )
#             ground_truth = (fields1 + fields2) / 2
#             ground_truth = np.array(ground_truth, dtype=np.float32)
#             np.save(f"{SCRIPT_DIR}/data/{case_names[2]}/emission_data.npy", ground_truth)
#     if visualize_generated:
#         visualize_ground_truth(
#             f"{SCRIPT_DIR}/data",
#             case_names[case_num],
#             render_setting["resolution"],
#             render_setting["camera_r"],
#             deg_to_rad(90 - render_setting["view_lat"]),
#             deg_to_rad(render_setting["view_long"]),
#             render_setting["img_size"],
#             render_setting["focal_length"],
#             render_setting["near_radius"],
#             render_setting["far_radius"],
#             render_setting["n_samples"],
#             render_setting["sigma_scale"],
#             bounding_box=render_setting["bounding_box"],
#             bounding_box_thickness=render_setting["bounding_box_thickness"],
#             bg_white=render_setting["bg_white"],
#             color_map=render_setting["color_map"],
#             const_sigma=render_setting["const_sigma"]
#         )
#     if train:
#         use_wandb = False
#         training_case_name = "_".join([case_names[case_num], "full" if sparsity_num == 0 else str(int(sparsities[sparsity_num] * 100))])
#         fields = np.load(f"{SCRIPT_DIR}/data/{case_names[case_num]}/emission_data.npy")
#         t, nx, ny, nz = fields.shape
#         n = nx * ny * nz
#         fields = fields.reshape((t, -1))
#         coords = np.stack(np.meshgrid(
#                     (np.arange(nx, dtype=np.float32) + 0.5) * (2 / nx) - 1.0,
#                     (np.arange(ny, dtype=np.float32) + 0.5) * (2 / ny) - 1.0,
#                     (np.arange(nz, dtype=np.float32) + 0.5) * (2 / nz) - 1.0,
#                     indexing="ij"
#                 ), axis=-1)
#         coords = coords.reshape(-1, 3)
#         times = np.linspace(0, 1, t, dtype=np.float32)
#         train_fields = fields
#         train_coords = coords
#         train_times = times
#         if sparsity_num > 0:
#             sparsity = sparsities[sparsity_num]
#             chosen_t = round(sparsity * t)
#             chosen_n = round(sparsity * n)
#             chosen_time_idx = np.random.choice(t, chosen_t, replace=False)
#             chosen_spatial_idx = np.random.choice(n, chosen_n, replace=False)
#             train_coords = coords[chosen_spatial_idx]
#             train_times = times[chosen_time_idx]
#             train_fields = fields[chosen_time_idx[:, None], chosen_spatial_idx]
#         train_data = (jnp.array(train_coords, dtype=jnp.float32), jnp.array(train_times, dtype=jnp.float32), jnp.array(train_fields, dtype=jnp.float32))
#         epochs = 400
#         resume = False
#         epoch_start = 0
#         save_interval = 100
#         eval = False
#         eval_data = None
#         if sparsity_num > 0:
#             eval = True
#             eval_data = (jnp.array(coords, dtype=jnp.float32), jnp.array(times, jnp.float32), jnp.array(fields, jnp.float32))
#         if use_wandb:
#             wandb_settings = {
#                 "entity": "stingray-university-of-toronto",
#                 "project": "neuraldmd-3d-direct"
#             }
#             if not wandb.login(prompt=False):
#                 raise RuntimeError("W&B authentication failed")
#             trained_model = train_model_wandb(
#                 train_data,
#                 wandb_settings,
#                 training_case_name,
#                 resume,
#                 epochs,
#                 epoch_start,
#                 save_interval,
#                 eval=eval,
#                 eval_data=eval_data,
#                 hyperparams=hyperparameters,
#                 root_dir=f"{SCRIPT_DIR}/training_wandb"
#             )
#         else:
#             trained_model = train_model_local(
#                 train_data,
#                 training_case_name,
#                 resume,
#                 epochs,
#                 epoch_start,
#                 save_interval,
#                 eval=eval,
#                 eval_data=eval_data,
#                 hyperparams=hyperparameters,
#                 root_dir=f"{SCRIPT_DIR}/training_local"
#             )
#     if visualize_results:
#         recon = True
#         dynamic_modes = False
#         modes_static = True
#         full_case_name = "_".join([case_names[case_num], str(int(sparsities[sparsity_num] * 100)) if sparsity_num > 0 else "full"])
#         os.makedirs(f"{SCRIPT_DIR}/results/{full_case_name}", exist_ok=True)
#         visualize_neuraldmd_results(
#             f"{SCRIPT_DIR}/training_local",
#             f"{SCRIPT_DIR}/results",
#             full_case_name,
#             render_setting["frames"],
#             render_setting["resolution"],
#             render_setting["camera_r"],
#             deg_to_rad(90 - render_setting["view_lat"]),
#             deg_to_rad(render_setting["view_long"]),
#             render_setting["img_size"],
#             render_setting["focal_length"],
#             render_setting["near_radius"],
#             render_setting["far_radius"],
#             render_setting["n_samples"],
#             render_setting["sigma_scale"],
#             spatial_batch_size=render_setting["spatial_batch_size"],
#             bounding_box=render_setting["bounding_box"],
#             bounding_box_thickness=render_setting["bounding_box_thickness"],
#             recon=recon,
#             dynamic_modes=dynamic_modes,
#             modes_static=modes_static,
#             bg_white=render_setting["bg_white"],
#             color_map=render_setting["color_map"],
#             const_sigma=render_setting["const_sigma"]
#         )
