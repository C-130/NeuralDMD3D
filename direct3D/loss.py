import jax
import jax.numpy as jnp
from neuraldmd import NeuralDMD

def voxel_loss_fn(
    model: NeuralDMD,
    coords: jax.Array,
    times: jax.Array,
    fields: jax.Array,
    beta_mae: float = 1e-2,
    beta_neg: float = 1e-2,
    return_recon: bool = False
) -> tuple[jax.Array, dict[str, jax.Array]]:
    w0, w_half, _ = jax.vmap(model.spatial_forward)(coords)
    alpha, theta = model.temporal_omega()
    omega = alpha + 1j * theta
    coefs = jnp.exp(omega[:,None] * times[None,:])
    if model.use_b:
        b0, b_half = model.temporal_b()
        recon = 2 * jnp.real(jnp.einsum("br, rt, r -> bt", w_half, coefs, b_half)) + w0 * b0[0]
    else:
        recon = 2 * jnp.real(jnp.einsum("br,rt->bt", w_half, coefs)) + w0
    recon = recon.T
    rec_loss = jnp.mean((fields - recon) ** 2)
    loss = rec_loss
    loss_breakdown = {"recon_loss": rec_loss}
    if beta_neg > 0:
        neg_penalty = jnp.mean(jax.nn.relu(-recon) ** 2)
        loss += beta_neg * neg_penalty
        loss_breakdown["neg_loss"] = neg_penalty
    if beta_mae > 0:
        mae_loss = jnp.mean(jnp.abs(fields - recon))
        loss += beta_mae * mae_loss
        loss_breakdown["mae_loss"] = mae_loss
    loss_breakdown["total_loss"] = loss
    if return_recon:
        return loss, loss_breakdown, recon
    else:
        return loss, loss_breakdown
