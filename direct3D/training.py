import numpy as np
import jax
import jax.numpy as jnp
from typing import Callable, Optional, Any
from neuraldmd import NeuralDMD
import optax
import equinox as eqx
from dataloader import Dataloader, EvalLoader
from scheduler import PlateauScheduler
import os
import wandb
from utils import read_json, write_json, normalize, psnr
from loss import voxel_loss_fn
from utils import to_builtin


@eqx.filter_jit
def train_onestep(
    model: NeuralDMD,
    loss_fn: Callable[[NeuralDMD, jax.Array, jax.Array, jax.Array, float, float], tuple[jax.Array, dict[str, jax.Array]]],
    optimizer: optax.GradientTransformation,
    opt_state: optax.OptState,
    coords: jax.Array,
    times: jax.Array,
    fields: jax.Array,
    beta_mae: float = 1e-2,
    beta_neg: float = 1e-2
) -> tuple[NeuralDMD, optax.OptState, jax.Array, dict[str, jax.Array]]:
    (loss, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
        model, coords, times, fields, beta_mae=beta_mae, beta_neg=beta_neg
    )
    updates, opt_state = optimizer.update(
        grads,
        opt_state,
        params=eqx.filter(model, eqx.is_inexact_array)
    )
    model = eqx.apply_updates(model, updates)
    # NOTE: Avoid returning `grads` from this jitted function. Some MPS builds
    # can SIGTRAP when returning large gradient pytrees.
    return model, opt_state, loss, aux


def train_model_wandb(
    train_data: tuple[jax.Array, jax.Array, jax.Array],
    wandb_settings: dict[str, Any],
    case_name: str,
    resume: bool,
    epochs: int,
    epoch_start: int,
    save_interval: int,
    eval: bool = False,
    eval_data: Optional[tuple[jax.Array, jax.Array, jax.Array]] = None,
    hyperparams: Optional[dict[str, Any]] = None,
    root_dir: str = "."
) -> tuple[NeuralDMD]:
    os.makedirs(f"{root_dir}/{case_name}", exist_ok=True)
    resume_from = None
    configs = None
    if resume:
        essential_state = read_json(f"{root_dir}/{case_name}/essential_state.json")
        run_id = essential_state["run_id"]
        resume_from = f"{run_id}?_step={epoch_start}"
    else:
        configs = hyperparams
        write_json(f"{root_dir}/{case_name}/hyperparams.json", hyperparams)
    with wandb.init(
        entity=wandb_settings["entity"],
        project=wandb_settings["project"],
        dir=f"{root_dir}/{case_name}",
        resume_from=resume_from,
        config=configs
    ) as run:
        run_id = run.id
        key = jax.random.PRNGKey(run.config["random_seed"])
        model = NeuralDMD(
            r=run.config["rank"],
            key=key,
            hidden_size=run.config["hidden_size"],
            hidden_layers=run.config["hidden_layers"],
            num_frequencies=run.config["num_frequencies"],
            temporal_latent_dim=run.config["temporal_latent_dim"],
            temporal_hidden=run.config["temporal_hidden"],
            temporal_hidden_layers=run.config["temporal_hidden_layers"],
            use_b=run.config["use_b"]
        )
        train_coords, train_times, train_fields = train_data
        train_fields_normalized, train_norm_info = normalize(run.config["norm_method"], train_fields)
        essential_state = { "run_id": run_id, "norm_info": train_norm_info }
        write_json(f"{root_dir}/{case_name}/essential_state.json", essential_state)
        train_loader = Dataloader(
            coords=train_coords, 
            times = train_times * run.config["time_scale"],
            obs = train_fields_normalized,
            spatial_batch_size=run.config["batch_size"],
            rand=True,
            time_fraction=run.config["time_fraction"],
            seed=run.config["random_seed"]
        )
        if eval:
            eval_coords, eval_times, eval_fields = eval_data
            eval_fields_normalized, _ = normalize(run.config["norm_method"], eval_fields, train_norm_info)
            eval_loader = EvalLoader(eval_coords, eval_times, eval_fields_normalized, spatial_batch_size=run.config["eval_batch_size"])
        run.summary["norm_info"] = train_norm_info
        best_model = None
        best_recon = float("inf")
        scheduler = None
        if resume:
            best_recon = run.summary["best_recon_loss"]
            best_model = eqx.tree_deserialise_leaves(f"{root_dir}/{case_name}/best_model.eqx", model)
            model = eqx.tree_deserialise_leaves(f"{root_dir}/{case_name}/epoch_{epoch_start}/model.eqx", model)
            state_dict = read_json(f"{root_dir}/{case_name}/epoch_{epoch_start}/aux_state.json")
            scheduler_state = state_dict["scheduler"]
            key = jax.random.wrap_key_data(state_dict["key"]["key_data"], impl=state_dict["key"]["impl"])
            scheduler = PlateauScheduler.load_state_dict(scheduler_state)
        else:
            scheduler = PlateauScheduler(initial_lr=run.config["lr"])
        optimizer = optax.inject_hyperparams(optax.adamw)(
            learning_rate = lambda step: scheduler.get_lr(),
            weight_decay = run.config["weight_decay"]
        )
        opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
        if resume:
            opt_state = eqx.tree_deserialise_leaves(f"{root_dir}/{case_name}/epoch_{epoch_start}/optimizer.eqx")
        run.define_metric("epoch")
        train_metrics = ["recon_loss"]
        eval_metrics = None
        if run.config["beta_mae"] > 0:
            train_metrics.append("mae_loss")
        if run.config["beta_neg"] > 0:
            train_metrics.append("neg_loss")
        if len(train_metrics) > 1:
            train_metrics.append("total_loss")
        for k in train_metrics:
            run.define_metric(f"train/{k}", step_metric="epoch")
        if eval:
            eval_metrics = train_metrics.copy()
            eval_metrics.append("psnr")
            for k in eval_metrics:
                run.define_metric(f"eval/{k}", step_metric="epoch")
        for epoch in range(epoch_start + 1, epoch_start + epochs + 1):
            print(f"[Epoch {epoch}, learning_rate = {scheduler.get_lr():.4e}]\n", flush=True)
            count = 0
            epoch_log = {"epoch": epoch}
            epoch_train_metrics = {k: 0.0 for k in train_metrics}
            for coords, times, fields in train_loader:
                if run.config["noise_scale"] > 0:
                    key, subkey = jax.random.split(key)
                    noise = jax.random.normal(subkey, shape=coords.shape) * run.config["noise_scale"]
                    coords += noise
                model, opt_state, loss, aux = train_onestep(
                    model,
                    voxel_loss_fn,
                    optimizer,
                    opt_state,
                    coords,
                    times,
                    fields,
                    beta_mae=run.config["beta_mae"],
                    beta_neg=run.config["beta_neg"]
                )
                cur_batch_size = coords.shape[0] * times.shape[0]
                new_count = count + cur_batch_size
                for k in train_metrics:
                    metric_val = epoch_train_metrics[k]
                    if k == "total_loss":
                        new_val = float(jax.device_get(loss))
                    else:
                        new_val = float(jax.device_get(aux[k]))
                    epoch_train_metrics[k] = (metric_val * count + new_val * cur_batch_size) / new_count
                count = new_count
            print("Training metrics:", flush=True)
            for k in train_metrics:
                print(f"{k}: {epoch_train_metrics[k]:.4e}", flush=True)
                epoch_log[f"train/{k}"] = epoch_train_metrics[k]
            print("\n", flush=True)
            if eval:
                eval_count = 0
                epoch_eval_metrics = {metric: 0.0 for metric in eval_metrics}
                # eval_loss, eval_aux, eval_recon = voxel_loss_fn(
                #     model,
                #     eval_coords,
                #     eval_times * run.config["time_scale"],
                #     eval_fields_normalized,
                #     beta_mae=run.config["beta_mae"],
                #     beta_neg=run.config["beta_neg"],
                #     return_recon=True
                # )
                # for k in eval_metrics:
                #     if k == "psnr":
                #         psnr_val = psnr(eval_fields_normalized, eval_recon)
                #         epoch_eval_metrics[k] = float(jax.device_get(psnr_val))
                #     elif k == "total_loss":
                #         epoch_eval_metrics[k] = float(jax.device_get(eval_loss))
                #     else:
                #         epoch_eval_metrics[k] = float(jax.device_get(eval_aux[k]))
                eval_full_recon = jnp.zeros_like(eval_fields_normalized, dtype=jnp.float32)
                for i, (coords, times, fields) in enumerate(eval_loader):
                    eval_loss, eval_aux, eval_recon = voxel_loss_fn(
                        model,
                        coords,
                        times * run.config["time_scale"],
                        fields,
                        beta_mae=run.config["beta_mae"],
                        beta_neg=run.config["beta_neg"],
                        return_recon=True
                    )
                    temporal_idx = eval_loader.t * (i // eval_loader.spatial_batches)
                    spatial_idx = eval_loader.spatial_batch_size * (i % eval_loader.spatial_batches)
                    eval_full_recon = eval_full_recon.at[
                        temporal_idx:temporal_idx + eval_loader.t,
                        spatial_idx:spatial_idx + eval_loader.spatial_batch_size,
                    ].set(eval_recon)
                    batch_size = min(eval_loader.t, len(eval_times) - temporal_idx) * min(eval_loader.spatial_batch_size, eval_coords.shape[0] - spatial_idx)
                    new_eval_count = eval_count + batch_size
                    for k in eval_metrics:
                        if k == "total_loss":
                            new_val = float(jax.device_get(eval_loss))
                        elif k != "psnr":
                            new_val = float(jax.device_get(eval_aux[k]))
                        metric_val = epoch_eval_metrics[k]
                        epoch_eval_metrics[k] = metric_val * (eval_count / new_eval_count) + new_val * (batch_size / new_eval_count)
                    eval_count = new_eval_count
                epoch_eval_metrics["psnr"] = float(jax.device_get(psnr(eval_fields_normalized, eval_full_recon)))
                print("Evaluation metrics:", flush=True)
                for k in eval_metrics:
                    print(f"{k}: {epoch_eval_metrics[k]:.4e}", flush=True)
                    epoch_log[f"eval/{k}"] = epoch_eval_metrics[k]
                print("\n", flush=True)
            run.log(epoch_log, step=epoch)
            if epoch_train_metrics["recon_loss"] < best_recon:
                print("Saving best state...", flush=True)
                best_recon = epoch_train_metrics["recon_loss"]
                best_model = model
                run.summary["best_epoch"] = epoch
                for k in train_metrics:
                    run.summary[f"best_{k}"] = epoch_train_metrics[k]
                eqx.tree_serialise_leaves(f"{root_dir}/{case_name}/best_model.eqx", best_model)
                # write_json(f"{root_dir}/{case_name}/summary.json", to_builtin(run.summary))
                print("Done.", flush=True)
            if epoch % save_interval == 0:
                print(f"Saving epoch {epoch}...", flush=True)
                os.makedirs(f"{root_dir}/{case_name}/epoch_{epoch}", exist_ok=True)
                eqx.tree_serialise_leaves(f"{root_dir}/{case_name}/epoch_{epoch}/model.eqx", model)
                eqx.tree_serialise_leaves(f"{root_dir}/{case_name}/epoch_{epoch}/optimizer.eqx", opt_state)
                aux_state = { "key": { "key_data": np.asarray(jax.random.key_data(key)).tolist(), "impl": str(jax.random.key_impl(key)) }, "scheduler": scheduler.state_dict() }
                write_json(f"{root_dir}/{case_name}/epoch_{epoch}/aux_state.json", aux_state)
                print(f"Done.", flush=True)
    return best_model    


def train_model_local(
    train_data: tuple[jax.Array, jax.Array, jax.Array],
    case_name: str,
    resume: bool,
    epochs: int,
    epoch_start: int,
    save_interval: int,
    eval: bool = False,
    eval_data: Optional[tuple[jax.Array, jax.Array, jax.Array]] = None,
    hyperparams: Optional[dict[str, Any]] = None,
    root_dir: str = "."
) -> NeuralDMD:
    os.makedirs(f"{root_dir}/{case_name}", exist_ok=True)
    if resume:
        hyperparams = read_json(f"{root_dir}/{case_name}/hyperparams.json")
    else:
        write_json(f"{root_dir}/{case_name}/hyperparams.json", hyperparams)
    key = jax.random.PRNGKey(hyperparams["random_seed"])
    model = NeuralDMD(
        r=hyperparams["rank"],
        key=key,
        hidden_size=hyperparams["hidden_size"],
        hidden_layers=hyperparams["hidden_layers"],
        num_frequencies=hyperparams["num_frequencies"],
        temporal_latent_dim=hyperparams["temporal_latent_dim"],
        temporal_hidden=hyperparams["temporal_hidden"],
        temporal_hidden_layers=hyperparams["temporal_hidden_layers"],
        use_b=hyperparams["use_b"]
    )
    train_coords, train_times, train_fields = train_data
    train_fields_normalized, train_norm_info = normalize(hyperparams["norm_method"], train_fields)
    write_json(f"{root_dir}/{case_name}/norm_info.json", train_norm_info)
    train_loader = Dataloader(
        coords=train_coords, 
        times = train_times * hyperparams["time_scale"],
        obs = train_fields_normalized,
        spatial_batch_size=hyperparams["batch_size"],
        rand=True,
        time_fraction=hyperparams["time_fraction"],
        seed=hyperparams["random_seed"]
    )
    if eval:
        eval_coords, eval_times, eval_fields = eval_data
        eval_fields_normalized, _ = normalize(hyperparams["norm_method"], eval_fields, train_norm_info)
        eval_loader = EvalLoader(eval_coords, eval_times, eval_fields_normalized, spatial_batch_size=hyperparams["eval_batch_size"])
    best_model = None
    best_recon = float("inf")
    scheduler = None
    best_stats = {}
    history = []
    if resume:
        best_stats = read_json(f"{root_dir}/{case_name}/best_stats.json")
        history = read_json(f"{root_dir}/{case_name}/epoch_{epoch_start}/history.json")
        best_recon = best_stats["best_recon_loss"]
        best_model = eqx.tree_deserialise_leaves(f"{root_dir}/{case_name}/best_model.eqx", model)
        model = eqx.tree_deserialise_leaves(f"{root_dir}/{case_name}/epoch_{epoch_start}/model.eqx", model)
        state_dict = read_json(f"{root_dir}/{case_name}/epoch_{epoch_start}/aux_state.json")
        scheduler_state = state_dict["scheduler"]
        key = jax.random.wrap_key_data(state_dict["key"]["key_data"], impl=state_dict["key"]["impl"])
        scheduler = PlateauScheduler.load_state_dict(scheduler_state)
    else:
        scheduler = PlateauScheduler(initial_lr=hyperparams["lr"])
    optimizer = optax.inject_hyperparams(optax.adamw)(
        learning_rate = lambda step: scheduler.get_lr(),
        weight_decay = hyperparams["weight_decay"]
    )
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    if resume:
        opt_state = eqx.tree_deserialise_leaves(f"{root_dir}/{case_name}/epoch_{epoch_start}/optimizer.eqx")
    train_metrics = ["recon_loss"]
    eval_metrics = None
    if hyperparams["beta_mae"] > 0:
        train_metrics.append("mae_loss")
    if hyperparams["beta_neg"] > 0:
        train_metrics.append("neg_loss")
    if len(train_metrics) > 1:
        train_metrics.append("total_loss")
    if eval:
        eval_metrics = train_metrics.copy()
        eval_metrics.append("psnr")
    for epoch in range(epoch_start + 1, epoch_start + epochs + 1):
        print(f"[Epoch {epoch}, learning_rate = {scheduler.get_lr():.4e}]\n", flush=True)
        count = 0
        epoch_log = {"epoch": epoch}
        epoch_train_metrics = {k: 0.0 for k in train_metrics}
        for coords, times, fields in train_loader:
            if hyperparams["noise_scale"] > 0:
                key, subkey = jax.random.split(key)
                noise = jax.random.normal(subkey, shape=coords.shape) * hyperparams["noise_scale"]
                coords += noise
            model, opt_state, loss, aux = train_onestep(
                model,
                voxel_loss_fn,
                optimizer,
                opt_state,
                coords,
                times,
                fields,
                beta_mae=hyperparams["beta_mae"],
                beta_neg=hyperparams["beta_neg"]
            )
            cur_batch_size = coords.shape[0] * times.shape[0]
            new_count = count + cur_batch_size
            for k in train_metrics:
                metric_val = epoch_train_metrics[k]
                if k == "total_loss":
                    new_val = float(jax.device_get(loss))
                else:
                    new_val = float(jax.device_get(aux[k]))
                epoch_train_metrics[k] = (metric_val * count + new_val * cur_batch_size) / new_count
            count = new_count
        print("Training metrics:", flush=True)
        for k in train_metrics:
            print(f"{k}: {epoch_train_metrics[k]:.4e}", flush=True)
            epoch_log[f"train/{k}"] = epoch_train_metrics[k]
        print("\n", flush=True)
        if eval:
            eval_count = 0
            epoch_eval_metrics = {metric: 0.0 for metric in eval_metrics}
            # eval_loss, eval_aux, eval_recon = voxel_loss_fn(
            #     model,
            #     eval_coords,
            #     eval_times * hyperparams["time_scale"],
            #     eval_fields_normalized,
            #     beta_mae=hyperparams["beta_mae"],
            #     beta_neg=hyperparams["beta_neg"],
            #     return_recon=True
            # )
            # for k in eval_metrics:
            #     if k == "psnr":
            #         psnr_val = psnr(eval_fields_normalized, eval_recon)
            #         epoch_eval_metrics[k] = float(jax.device_get(psnr_val))
            #     elif k == "total_loss":
            #         epoch_eval_metrics[k] = float(jax.device_get(eval_loss))
            #     else:
            #         epoch_eval_metrics[k] = float(jax.device_get(eval_aux[k]))
            eval_full_recon = jnp.zeros_like(eval_fields_normalized, dtype=jnp.float32)
            for i, (coords, times, fields) in enumerate(eval_loader):
                eval_loss, eval_aux, eval_recon = voxel_loss_fn(
                    model,
                    coords,
                    times * hyperparams["time_scale"],
                    fields,
                    beta_mae=hyperparams["beta_mae"],
                    beta_neg=hyperparams["beta_neg"],
                    return_recon=True
                )
                temporal_idx = eval_loader.t * (i // eval_loader.spatial_batches)
                spatial_idx = eval_loader.spatial_batch_size * (i % eval_loader.spatial_batches)
                eval_full_recon = eval_full_recon.at[
                    temporal_idx:temporal_idx + eval_loader.t,
                    spatial_idx:spatial_idx + eval_loader.spatial_batch_size,
                ].set(eval_recon)
                batch_size = min(eval_loader.t, len(eval_times) - temporal_idx) * min(eval_loader.spatial_batch_size, eval_coords.shape[0] - spatial_idx)
                new_eval_count = eval_count + batch_size
                for k in eval_metrics:
                    if k == "total_loss":
                        new_val = float(jax.device_get(eval_loss))
                    elif k != "psnr":
                        new_val = float(jax.device_get(eval_aux[k]))
                    metric_val = epoch_eval_metrics[k]
                    epoch_eval_metrics[k] = metric_val * (eval_count / new_eval_count) + new_val * (batch_size / new_eval_count)
                eval_count = new_eval_count
            epoch_eval_metrics["psnr"] = float(jax.device_get(psnr(eval_fields_normalized, eval_full_recon)))
            print("Evaluation metrics:", flush=True)
            for k in eval_metrics:
                print(f"{k}: {epoch_eval_metrics[k]:.4e}", flush=True)
                epoch_log[f"eval/{k}"] = epoch_eval_metrics[k]
            print("\n", flush=True)
        history.append(epoch_log)
        if epoch_train_metrics["recon_loss"] < best_recon:
            print("Saving best state...", flush=True)
            best_recon = epoch_train_metrics["recon_loss"]
            best_model = model
            best_stats["best_epoch"] = epoch
            for k in train_metrics:
                best_stats[f"best_{k}"] = epoch_train_metrics[k]
            eqx.tree_serialise_leaves(f"{root_dir}/{case_name}/best_model.eqx", best_model)
            write_json(f"{root_dir}/{case_name}/best_stats.json", best_stats)
            print("Done.", flush=True)
        if epoch % save_interval == 0:
            print(f"Saving epoch {epoch}...", flush=True)
            os.makedirs(f"{root_dir}/{case_name}/epoch_{epoch}", exist_ok=True)
            eqx.tree_serialise_leaves(f"{root_dir}/{case_name}/epoch_{epoch}/model.eqx", model)
            eqx.tree_serialise_leaves(f"{root_dir}/{case_name}/epoch_{epoch}/optimizer.eqx", opt_state)
            aux_state = { "key": { "key_data": np.asarray(jax.random.key_data(key)).tolist(), "impl": str(jax.random.key_impl(key)) }, "scheduler": scheduler.state_dict() }
            write_json(f"{root_dir}/{case_name}/epoch_{epoch}/aux_state.json", aux_state)
            write_json(f"{root_dir}/{case_name}/epoch_{epoch}/history.json", history)
            print("Done.", flush=True)
    return best_model
