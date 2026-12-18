import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import equinox as eqx
import matplotlib.pyplot as plt
from typing import Callable, Optional
try:
    # When imported as `direct3D.visualization` (e.g. from notebooks).
    from .neuraldmd import NeuralDMD
except ImportError:  # pragma: no cover
    # When running from inside `direct3D/` as a script.
    from neuraldmd import NeuralDMD
from functools import partial
import imageio.v3 as iio
try:
    from .utils import read_json, rad_to_deg, spherical_to_cartesian, cartesian_to_spherical
except ImportError:  # pragma: no cover
    from utils import read_json, rad_to_deg, spherical_to_cartesian, cartesian_to_spherical
import ipyvolume as ipv
import ipywidgets as widgets
from ipywidgets import Box
import os
import math


def make_gif(
        frames: np.ndarray,
        save_path: str,
        flip: bool = False
):
    gif_frames = []
    for t in range(frames.shape[0]):
        frame = np.clip(frames[t], 0, 1)
        cur_img = np.round(frame * 255).astype(np.uint8)
        if flip:
            cur_img = np.flipud(cur_img)
        gif_frames.append(cur_img)
    gif_frames = np.stack(gif_frames, axis=0)
    iio.imwrite(save_path, gif_frames, duration=20, loop=0)


def make_mp4(
        frames: np.ndarray,
        save_path: str,
        flip: bool = False
):
    with iio.get_writer(
        save_path,
        fps=50,
        codec="libx264",
        pixelformat="yuv420p"
    ) as writer:
        for t in range(frames.shape[0]):
            frame = np.clip(frames[t], 0, 1)
            cur_img = np.round(frame * 255).astype(np.uint8)
            if flip:
                cur_img = np.flipud(cur_img)
            writer.append_data(cur_img)


def add_bounding_box(
    rays: np.ndarray, # (n, 3)
    rays_rgb: np.ndarray, # (n, [batch], 3)
    rays_sigma: np.ndarray, # (n, [batch])
    x_range: tuple[float, float] = (-1.0, 1.0),
    y_range: tuple[float, float] = (-1.0, 1.0),
    z_range: tuple[float, float] = (-1.0, 1.0),
    thickness: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    ranges = np.array([x_range, y_range, z_range], dtype=np.float32)
    colors_xyz = np.array([[[0, 0.5, 0], [0, 1, 0]], [[0.5, 0, 0.5], [1, 0, 1]], [[0, 0.5, 0.5], [0, 1, 1]]], dtype=np.float32)
    for i in range(1, -1, -1):
        for j in range(1, -1, -1):
            for coord_axis in range(3):
                is_close = (rays[:, coord_axis] >= ranges[coord_axis, 0]) & (rays[:, coord_axis] <= ranges[coord_axis, 1]) & (np.sqrt((rays[:, (coord_axis + 1) % 3] - ranges[(coord_axis + 1) % 3, i]) ** 2 + (rays[:, (coord_axis + 2) % 3] - ranges[(coord_axis + 2) % 3, j]) ** 2) <= thickness)
                if i == 1 and j == 1:
                    interp_w = (rays[is_close, coord_axis] - ranges[coord_axis, 0]) / (ranges[coord_axis, 1] - ranges[coord_axis, 0])
                    interp_w = np.expand_dims(interp_w, axis=tuple(range(1, len(rays_rgb.shape))))
                    rays_rgb[is_close] = colors_xyz[coord_axis, 0] * (1.0 - interp_w) + colors_xyz[coord_axis, 1] * interp_w
                else:
                    rays_rgb[is_close] = np.zeros((3,), dtype=np.float32)
                rays_sigma[is_close] = np.inf
    return rays_rgb, rays_sigma


def interpolation_ray_data_sampler(
    rays: np.ndarray,
    fields: np.ndarray,
    sigma_scale: float,
    x_range: tuple[float, float] = (-1.0, 1.0),
    y_range: tuple[float, float] = (-1.0, 1.0),
    z_range: tuple[float, float] = (-1.0, 1.0),
    bounding_box: bool = True,
    bounding_box_thickness: float = 0.01,
    color_map: Optional[str] = None,
    const_sigma: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    print("Interpolation.", flush=True)
    w, h, n_samples, _ = rays.shape
    n = w * h * n_samples
    rays = rays.reshape((-1, 3))
    in_range_mask = (rays[:, 0] >= x_range[0]) & (rays[:, 0] <= x_range[1]) & (rays[:, 1] >= y_range[0]) & (rays[:, 1] <= y_range[1]) & (rays[:, 2] >= z_range[0]) & (rays[:, 2] <= z_range[1])
    rays_coords = rays[in_range_mask]
    fields = np.permute_dims(fields, (1, 2, 3, 0))
    nx, ny, nz, t = fields.shape
    grid_x = (np.arange(nx, dtype=np.float32) + 0.5) * (x_range[1] - x_range[0]) / nx + x_range[0]
    grid_y = (np.arange(ny, dtype=np.float32) + 0.5) * (y_range[1] - y_range[0]) / ny + y_range[0]
    grid_z = (np.arange(nz, dtype=np.float32) + 0.5) * (z_range[1] - z_range[0]) / nz + z_range[0]
    interpolator = RegularGridInterpolator(
        (grid_x, grid_y, grid_z),
        fields,
        bounds_error=False,
        fill_value=0.0
    )
    rays_intensity = interpolator(rays_coords) # (n_valid, t)
    rays_intensity /= np.max(np.abs(rays_intensity))
    print("Convert scalar values to color and opacity.", flush=True)
    rays_rgb = np.zeros((n, t, 3), dtype=np.float32)
    rays_sigma = np.zeros((n, t), dtype=np.float32)
    if color_map is not None:
        cmap = plt.get_cmap(color_map)
        rays_rgb[in_range_mask] = cmap((1.0 + rays_intensity) / 2)[...,:-1]
    else:
        rays_rgb[in_range_mask] = np.array([1, 0, 0], dtype=np.float32) * (rays_intensity >= 0).astype(np.float32)[:, :, None] + np.array([0, 0, 1], dtype=np.float32) * (rays_intensity < 0).astype(np.float32)[:, :, None]
    if const_sigma:
        rays_sigma[in_range_mask] = np.ones_like(rays_intensity, dtype=np.float32) * sigma_scale
    else:
        rays_sigma[in_range_mask] = np.abs(rays_intensity) * sigma_scale
    if bounding_box:
        print("Bounding box.", flush=True)
        rays_rgb, rays_sigma = add_bounding_box(rays, rays_rgb, rays_sigma, x_range=x_range, y_range=y_range, z_range=z_range, thickness=bounding_box_thickness)
        print("Bounding box: Done.", flush=True)
    rays_rgb = np.permute_dims(rays_rgb, (1, 0, 2)).reshape((t, w, h, n_samples, 3))
    rays_sigma = rays_sigma.T.reshape((t, w, h, n_samples))
    print("Interpolation ray sampling: Done", flush=True)
    return rays_rgb, rays_sigma


@eqx.filter_jit
def get_rays_jit(
    img_w: float,
    img_h: float,
    nx: int,
    ny: int,
    camera_r: float,
    view_theta: float,
    view_phi: float,
    focal_length: float,
    near_radius: float,
    far_radius: float,
    n_samples: int
) -> jax.Array:
    print("Generating rays.", flush=True)
    x, y = jnp.meshgrid((jnp.arange(nx, dtype=jnp.float32) + 0.5) * (img_w / nx) - img_w / 2, (jnp.arange(ny, dtype=jnp.float32) + 0.5) * (img_h / ny) - img_h / 2, indexing="ij") # (W, H)
    rays_d = jnp.stack([x, y, -focal_length * jnp.ones((nx, ny), dtype=jnp.float32)], axis=-1) # (W, H, 3)
    rays_d = rays_d / jnp.sqrt(jnp.sum(rays_d ** 2, axis=-1, keepdims=True)) # (W, H, 3)
    x_img = jnp.array([-jnp.sin(view_phi), jnp.cos(view_phi), 0.0], dtype=jnp.float32)
    y_img = jnp.array([-jnp.cos(view_theta) * jnp.cos(view_phi), -jnp.cos(view_theta) * jnp.sin(view_phi), jnp.sin(view_theta)], dtype=jnp.float32)
    z_img = jnp.array([jnp.sin(view_theta) * jnp.cos(view_phi), jnp.sin(view_theta) * jnp.sin(view_phi), jnp.cos(view_theta)], dtype=jnp.float32)
    rot = jnp.stack([x_img, y_img, z_img], axis=1)
    rays_d = jnp.matmul(rays_d, rot.T) # (W, H, 3)
    rays_o = camera_r * z_img # (3,)
    radii = jnp.linspace(near_radius, far_radius, n_samples + 1, dtype=jnp.float32) # (n_samples + 1,)
    rays = rays_o + radii[:, None] * rays_d[:, :, None, :] # (W, H, n_samples + 1, 3)
    print("Done.", flush=True)
    return rays


@eqx.filter_jit
def render_rays_jit(
    rays: jax.Array,
    rays_rgb: jax.Array,
    rays_sigma: jax.Array
) -> tuple[jax.Array, jax.Array]:
    # `rays` has shape (..., n_samples + 1, 3); support both batched and unbatched
    # callers by always operating on the last two axes.
    print("Ray tracing.", flush=True)
    dists = jnp.sqrt(jnp.sum((rays[..., 1:, :] - rays[..., :-1, :]) ** 2, axis=-1, keepdims=False)) # (..., n_samples)
    p = jnp.exp(-dists * rays_sigma) # ([batch], W, H, n_samples)
    alpha = 1.0 - p # ([batch], W, H, n_samples)
    transmittance = jnp.concat([jnp.ones(alpha.shape[:-1] + (1,), dtype=jnp.float32), jnp.cumprod(p, axis=-1)], axis=-1) # ([batch], W, H, n_samples + 1)
    rendered_imgs = jnp.sum(alpha[..., None] * transmittance[..., :-1, None] * rays_rgb, axis=-2, keepdims=False) # ([batch], W, H, 3)
    opacities = 1.0 - transmittance[..., -1] # ([batch], W, H)
    rendered_imgs = jnp.flip(jnp.swapaxes(rendered_imgs, -3, -2), axis=-3) # ([batch], H, W, 3)
    # Swap only the spatial axes (W,H) -> (H,W), regardless of whether a batch axis exists.
    opacities = jnp.flip(jnp.swapaxes(opacities, -2, -1), axis=-2) # ([batch], H, W)
    print("Done.", flush=True)
    return rendered_imgs, opacities


# @eqx.filter_jit
# def neuraldmd_recon_intensity(rays_coords: jax.Array, times: jax.Array, model: NeuralDMD) -> tuple[jax.Array, jax.Array, jax.Array]:
#     # n = rays_coords.shape[0]
#     # t = times.shape[0]
#     # print("Sampling reconstruction data...", flush=True)
#     w0, w_half, _ = jax.vmap(model.spatial_forward)(rays_coords) # (n, 1), (n, r_half)
#     alpha, theta = model.temporal_omega() # (r_half,), (r_half,)
#     omega = alpha + 1j * theta # (r_half,)
#     coefs = jnp.exp(omega[:, None] * times) # (r_half, t)
#     if model.use_b:
#         b0, b_half = model.temporal_b() # (1,), (r_half,)
#         recon = 2 * jnp.real(jnp.einsum("br, rt, r -> bt", w_half, coefs, b_half)) + w0 * b0 # (n, t)
#     else:
#         recon = 2 * jnp.real(jnp.einsum("br, rt -> bt", w_half, coefs)) + w0 # (n, t)
#     # print("Done.", flush=True)
#     return recon, w0, w_half


@eqx.filter_jit
def neuraldmd_recon_from_cached(times: jax.Array, w0: jax.Array, w_half: jax.Array, omega: jax.Array, b0: Optional[jax.Array] = None, b_half: Optional[jax.Array] = None) -> tuple[jax.Array]:
    coefs = jnp.exp(omega[:, None] * times) # (r_half, t)
    if (b0 is None) or (b_half is None):
        recon = 2 * jnp.real(jnp.einsum("br, rt -> bt", w_half, coefs)) + w0 # (n, t)
    else:
        recon = 2 * jnp.real(jnp.einsum("br, rt, r -> bt", w_half, coefs, b_half)) + w0 * b0 # (n, t)
    return recon


@eqx.filter_jit
def neuraldmd_mode_dynamic_from_cached(times: jax.Array, mode_idx: int, w_half: jax.Array, omega: jax.Array, b_half: Optional[jax.Array] = None) -> tuple[jax.Array, jax.Array]:
    coefs = jnp.exp(omega[mode_idx - 1] * times) # (t,)
    if b_half is None:
        evo_real = jnp.real(w_half[:, mode_idx - 1:mode_idx] * coefs) # (n, t)
        evo_imag = jnp.imag(w_half[:, mode_idx - 1:mode_idx] * coefs) # (n, t)
    else:
        evo_real = jnp.real(b_half[mode_idx - 1] * w_half[:, mode_idx - 1:mode_idx] * coefs) # (n, t)
        evo_imag = jnp.imag(b_half[mode_idx - 1] * w_half[:, mode_idx - 1:mode_idx] * coefs) # (n, t)
    return evo_real, evo_imag


# @eqx.filter_jit
# def neuraldmd_mode_dynamic(
#     rays_coords: jax.Array, 
#     times: jax.Array, 
#     model: NeuralDMD, 
#     mode_idx: int, 
#     cached_w_half: Optional[jax.Array] = None
# ) -> tuple[jax.Array, jax.Array]:
#     w_half = cached_w_half
#     if cached_w_half is None:
#         _, w_half, _ = jax.vmap(model.spatial_forward)(rays_coords) # (n, r_half)
#     alpha, theta = model.temporal_omega() # (r_half,), (r_half,)
#     omega = alpha + 1j * theta # (r_half,)
#     coefs = jnp.exp(omega[mode_idx - 1] * times) # (t,)
#     if model.use_b:
#         _, b_half = model.temporal_b() # (r_half,)
#         evo_real = jnp.real(b_half[mode_idx - 1] * w_half[:, mode_idx - 1:mode_idx] * coefs) # (n, t)
#         evo_imag = jnp.imag(b_half[mode_idx - 1] * w_half[:, mode_idx - 1:mode_idx] * coefs) # (n, t)
#     else:
#         evo_real = jnp.real(w_half[:, mode_idx - 1:mode_idx] * coefs) # (n, t)
#         evo_imag = jnp.imag(w_half[:, mode_idx - 1:mode_idx] * coefs) # (n, t)
#     return evo_real, evo_imag


# @eqx.filter_jit
# def neuraldmd_modes_static(
#     rays_coords: jax.Array,
#     model: NeuralDMD,
#     cached_w0: Optional[jax.Array] = None,
#     cached_w_half: Optional[jax.Array] = None
# ) -> tuple[jax.Array, jax.Array, jax.Array]:
#     w0 = cached_w0
#     w_half = cached_w_half
#     if cached_w0 is None or cached_w_half is None:
#         w0, w_half, _ = jax.vmap(model.spatial_forward)(rays_coords) # (n, 1), (n, r_half)
#     if model.use_b:
#         b0, b_half = model.temporal_b() # (1,), (r_half,)
#         dc_mode = w0 * b0 # (n, 1)
#         modes_real = jnp.real(w_half * b_half) # (n, r_half)
#         modes_imag = jnp.imag(w_half * b_half) # (n, r_half)
#     else:
#         dc_mode = w0 # (n, 1)
#         modes_real = jnp.real(w_half) # (n, r_half)
#         modes_imag = jnp.imag(w_half) # (n, r_half)
#     return dc_mode, modes_real, modes_imag # (n, 1), (n, r_half), (n, r_half)


# def neuraldmd_ray_data_sampler(
#     rays: np.ndarray,
#     model: NeuralDMD,
#     frames: int,
#     time_scale: float,
#     sigma_scale: float,
#     spatial_batch_size: int = 4096,
#     x_range: tuple[float, float] = (-1.0, 1.0),
#     y_range: tuple[float, float] = (-1.0, 1.0),
#     z_range: tuple[float, float] = (-1.0, 1.0),
#     bounding_box: bool = True,
#     bounding_box_thickness: float = 0.01,
#     recon: bool = True,
#     dynamic_mode_indices: Optional[list[int]] = None,
#     modes_static: bool = True,
#     color_map: Optional[str] = None,
#     const_sigma: bool = False
# ) -> tuple[np.ndarray, np.ndarray]:
#     assert(recon or (dynamic_mode_indices is not None and len(dynamic_mode_indices) > 0) or modes_static) # avoid giving empty outputs
#     eps=1e-6
#     w, h, n_samples, _ = rays.shape
#     n = w * h * n_samples
#     rays = rays.reshape(-1, 3) # (n, 3)
#     in_range_mask = (rays[:, 0] >= x_range[0]) & (rays[:, 0] <= x_range[1]) & (rays[:, 1] >= y_range[0]) & (rays[:, 1] <= y_range[1]) & (rays[:, 2] >= z_range[0]) & (rays[:, 2] <= z_range[1])
#     rays_coords = rays[in_range_mask] # (n_valid, 3)
#     n_valid = rays_coords.shape[0]
#     times = jnp.linspace(0, 1, frames, dtype=jnp.float32) * time_scale # (frames,)
#     cached_w0 = None
#     cached_w_half = None
#     results = []
#     if recon:
#         recon_frames = []
#         cached_w0 = []
#         cached_w_half = []
#         for idx in range(0, n_valid, spatial_batch_size):
#             recon_spatial_batch, cached_w0_spatial_batch, cached_w_half_spatial_batch = neuraldmd_recon_intensity(rays_coords[idx:idx+spatial_batch_size], times, model) # (frames, spatial_batch_size)
#             recon_frames.append(recon_spatial_batch)
#             cached_w0.append(cached_w0_spatial_batch)
#             cached_w_half.append(cached_w_half_spatial_batch)
#         recon_frames = jnp.concat(recon_frames, axis=0) # (n_valid, frames)
#         # cached_w0 = jnp.concat(cached_w0, axis=0)
#         # cached_w_half = jnp.concat(cached_w_half, axis=0)
#         recon_frames /= jnp.max(jnp.abs(recon_frames))
#         results.append(recon_frames)
#     if dynamic_mode_indices is not None and len(dynamic_mode_indices) > 0:
#         for i, mode_idx in enumerate(dynamic_mode_indices):
#             print(f"Dynamic mode, sorted idx {i}.", flush=True)
#             mode_idx = int(mode_idx)
#             evo_real = []
#             evo_imag = []
#             for idx in range(0, n_valid, spatial_batch_size):
#                 cached_w_half_spatial_batch = None
#                 if cached_w_half is not None:
#                     cached_w_half_spatial_batch = cached_w_half[idx // spatial_batch_size]
#                 evo_real_spatial_batch, evo_imag_spatial_batch = neuraldmd_mode_dynamic(rays_coords, times, model, mode_idx, cached_w_half=cached_w_half_spatial_batch) # (spatial_batch_size, frames), (spatial_batch_size, frames)
#                 evo_real.append(evo_real_spatial_batch)
#                 evo_imag.append(evo_imag_spatial_batch)
#             evo_real = jnp.concat(evo_real, axis=0) # (n_valid, frames)
#             evo_imag = jnp.concat(evo_imag, axis=0) # (n_valid, frames)
#             evo_real_max_norm = jnp.max(jnp.abs(evo_real))
#             evo_imag_max_norm = jnp.max(jnp.abs(evo_imag))
#             if evo_real_max_norm >= eps:
#                 evo_real /= evo_real_max_norm
#             else:
#                 evo_real = jnp.zeros_like(evo_real)
#             if evo_imag_max_norm >= eps:
#                 evo_imag /= jnp.max(jnp.abs(evo_imag))
#             else:
#                 evo_imag = jnp.zeros_like(evo_imag)
#             results.append(evo_real)
#             results.append(evo_imag)
#             print("Done.", flush=True)
#     if modes_static:
#         print("Static modes.", flush=True)
#         dc_mode = []
#         modes_real = []
#         modes_imag = []
#         for idx in range(0, n_valid, spatial_batch_size):
#             cached_w0_spatial_batch = None
#             cached_w_half_spatial_batch = None
#             if cached_w0 is not None:
#                 cached_w0_spatial_batch = cached_w0[idx // spatial_batch_size]
#             if cached_w_half is not None:
#                 cached_w_half_spatial_batch = cached_w_half[idx // spatial_batch_size]
#             dc_mode_spatial_batch, modes_real_spatial_batch, modes_imag_spatial_batch = neuraldmd_modes_static(rays_coords, model, cached_w0=cached_w0_spatial_batch, cached_w_half=cached_w_half_spatial_batch)
#             dc_mode.append(dc_mode_spatial_batch)
#             modes_real.append(modes_real_spatial_batch)
#             modes_imag.append(modes_imag_spatial_batch)
#         dc_mode = jnp.concat(dc_mode, axis=0) # (n_valid, 1)
#         modes_real = jnp.concat(modes_real, axis=0) # (n_valid, r)
#         modes_imag = jnp.concat(modes_imag, axis=0) # (n_valid, r)
#         # dc_mode, modes_real, modes_imag = neuraldmd_modes_static(rays_coords, model, cached_w0=cached_w0, cached_w_half=cached_w_half) # (1, n_valid), (r_half, n_valid), (r_half, n_valid)
#         dc_mode_max_norm = jnp.max(jnp.abs(dc_mode), axis=0)
#         modes_real_max_norm = jnp.max(jnp.abs(modes_real), axis=0)
#         modes_imag_max_norm = jnp.max(jnp.abs(modes_imag), axis=0)
#         dc_mode = jnp.where(dc_mode_max_norm >= eps, dc_mode / dc_mode_max_norm, jnp.array(0.0, dtype=jnp.float32))
#         modes_real = jnp.where(modes_real_max_norm >= eps, modes_real / modes_real_max_norm, jnp.array(0.0, dtype=jnp.float32))
#         modes_imag = jnp.where(modes_imag_max_norm >= eps, modes_imag / modes_imag_max_norm, jnp.array(0.0, dtype=jnp.float32))
#         results.append(dc_mode)
#         results.append(modes_real)
#         results.append(modes_imag)
#         print("Done.", flush=True)
#     results = jnp.concat(results, axis=1) # (n_valid, batch_dim)
#     results = np.array(results, dtype=np.float32)
#     batch_dim = results.shape[1]
#     print("Converting scalar values to colors and opacity...", flush=True)
#     rays_rgb = np.zeros((n, batch_dim, 3), dtype=np.float32)
#     rays_sigma = np.zeros((n, batch_dim), dtype=np.float32)
#     if color_map is not None:
#         cmap = plt.get_cmap(color_map)
#         rays_rgb[in_range_mask] = cmap((1.0 + results) / 2)[...,:-1]
#     else:
#         rays_rgb[in_range_mask] = np.array([1, 0, 0], dtype=np.float32) * (results >= 0).astype(np.float32)[:, :, None] + np.array([0, 0, 1], dtype=np.float32) * (results < 0).astype(np.float32)[:, :, None]
#     if const_sigma:
#         rays_sigma[in_range_mask] = np.ones_like(results, dtype=np.float32) * sigma_scale
#     else:
#         rays_sigma[in_range_mask] = np.abs(results) * sigma_scale
#     if bounding_box:
#         print("Adding bounding box...", flush=True)
#         rays_rgb, rays_sigma = add_bounding_box(rays, rays_rgb, rays_sigma, x_range=x_range, y_range=y_range, z_range=z_range, thickness=bounding_box_thickness)
#         print("Bounding box: Done.", flush=True)
#     rays_rgb = np.permute_dims(rays_rgb, (1, 0, 2)).reshape(batch_dim, w, h, n_samples, 3) # (batch_dim, W, H, n_samples, 3)
#     rays_sigma = rays_sigma.T.reshape(batch_dim, w, h, n_samples) # (batch_dim, W, H, n_samples)
#     print("Done.", flush=True)
#     return rays_rgb, rays_sigma


def volumetric_render(
    ray_data_sampler: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    img_w: float,
    img_h: float,
    nx: int,
    ny: int,
    camera_r: float,
    view_theta: float,
    view_phi: float,
    focal_length: float,
    near_radius: float,
    far_radius: float,
    n_samples: int
) -> tuple[jax.Array, jax.Array]:
    assert(0 < focal_length and near_radius > jnp.sqrt(focal_length ** 2 + (img_w / 2) ** 2 + (img_h / 2) ** 2) and near_radius < far_radius)
    rays = get_rays_jit(img_w, img_h, nx, ny, camera_r, view_theta, view_phi, focal_length, near_radius, far_radius, n_samples) # (W, H, n_samples + 1, 3)
    rays = np.array(rays, dtype=np.float32)
    print("Sampling ray colors.", flush=True)
    rays_rgb, rays_sigma = ray_data_sampler(rays[:, :, 1:]) # ([batch], W, H, n_samples, 3), ([batch], W, H, n_samples)
    rays_rgb = jnp.array(rays_rgb, dtype=jnp.float32)
    rays_sigma = jnp.array(rays_sigma, dtype=jnp.float32)
    print("Done.", flush=True)
    # if len(rays_sigma.shape) == 3:
    #     rendered_imgs, opacities = render_rays_jit(rays, rays_rgb, rays_sigma) # (H, W, 3), (H, W)
    # else:
    #     rendered_imgs, opacities = [], []
    #     for idx in range(rays_sigma.shape[0]):
    #         # `rays` has shape (W, H, n_samples + 1, 3) and does NOT have a batch dimension.
    #         # In batched mode only `rays_rgb`/`rays_sigma` are batched, so keep `rays` intact.
    #         rendered_img, opacity = render_rays_jit(rays, rays_rgb[idx], rays_sigma[idx])
    #         rendered_imgs.append(rendered_img)
    #         opacities.append(opacity)
    #     rendered_imgs = jnp.stack(rendered_imgs, axis=0)
    #     opacities = jnp.stack(opacities, axis=0)
    rendered_imgs, opacities = render_rays_jit(rays, rays_rgb, rays_sigma)
    return rendered_imgs, opacities


@jax.jit
def composite_background(
    images: jax.Array,
    opacities: jax.Array,
    background: jax.Array
) -> tuple[jax.Array]:
    """Images and opacities share common shape except that images have a last dim=3. 
       Background is broadcastable to images.
    """
    composite_image = opacities[..., None] * images + (1.0 - opacities[..., None]) * background
    return composite_image


def plot_exp_eigen(exp_eigen: np.ndarray, title: str, save_path: str):
    plt.figure(figsize=(8, 8))
    plt.scatter(exp_eigen.real, exp_eigen.imag, c=range(len(exp_eigen)))
    plt.colorbar(label="index")
    plt.title(title)
    theta = np.linspace(0, 2 * np.pi, 500)
    x = np.cos(theta)
    y = np.sin(theta)
    plt.plot(x, y, label="Unit Circle")
    plt.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    plt.axvline(0, color="gray", linewidth=0.5, linestyle="--")
    plt.gca().set_aspect("equal", adjustable="box")
    plt.xlabel("Re")
    plt.ylabel("Im")
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()


def get_tf(color_map: str) -> ipv.TransferFunction:
    cmap = plt.get_cmap(color_map)
    ticks = np.linspace(0, 1, 256, dtype=np.float32)
    rgba = cmap(ticks)
    rgba[:, 3] = np.abs(ticks * 2.0 - 1.0)
    tf = ipv.TransferFunction(rgba=rgba.tolist())
    return tf


class NeuralDMDRaytraceVisualizer:
    def __init__(
        self,
        model: NeuralDMD,
        time_scale: float,
        res: int,
        camera_r: float,
        view_theta: float,
        view_phi: float,
        img_size: float,
        focal_length: float,
        near_radius: float,
        far_radius: float,
        n_samples: int,
        spatial_batch_size: int,
        frames: int = 128
    ):
        self._model = model
        self._time_scale = time_scale
        self._res = res
        self.frames = frames
        self._camera_r = camera_r
        self._view_theta = view_theta
        self._view_phi = view_phi
        self._img_size = img_size
        self._focal_length = focal_length
        self._near_radius = near_radius
        self._far_radius = far_radius
        self._n_samples = n_samples
        self._spatial_batch_size = spatial_batch_size
        self._rays = None
        self._rays_np = None
        self._in_range_mask = None
        self._in_range_mask_np = None
        self._rays_valid = None
        self._w0 = None
        self._w_half = None
        self._omega = None
        self._b0 = None
        self._b_half = None
        self._n_valid = 0
        self._times = jnp.linspace(0, 1, frames, dtype=jnp.float32) * jnp.asarray(self._time_scale, dtype=jnp.float32)

    def set_frames(self, frames: int):
        self.frames = frames
        self._times = jnp.linspace(0, 1, frames, dtype=jnp.float32) * jnp.asarray(self._time_scale, dtype=jnp.float32)

    def _evaluate(self):
        # Full ray points (W, H, n_samples+1, 3) are needed for integration.
        print("RaytraceVisualizer: evaluation.", flush=True)
        rays_full = get_rays_jit(
            self._img_size,
            self._img_size,
            self._res,
            self._res,
            self._camera_r,
            self._view_theta,
            self._view_phi,
            self._focal_length,
            self._near_radius,
            self._far_radius,
            self._n_samples
        )

        # Sample values at the first `n_samples` points so rgb/sigma have shape (W,H,n_samples,...)
        # and match `render_rays_jit` (which uses `n_samples` segment distances).
        rays_pts = rays_full[..., 1:, :]  # (W, H, n_samples, 3)
        rays_pts_flat = rays_pts.reshape(-1, 3)  # (W*H*n_samples, 3)

        self._rays = rays_full
        self._rays_np = np.array(rays_pts_flat, dtype=np.float32)
        self._in_range_mask = (
            (rays_pts_flat[:, 0] >= -1.0)
            & (rays_pts_flat[:, 0] <= 1.0)
            & (rays_pts_flat[:, 1] >= -1.0)
            & (rays_pts_flat[:, 1] <= 1.0)
            & (rays_pts_flat[:, 2] >= -1.0)
            & (rays_pts_flat[:, 2] <= 1.0)
        )
        self._in_range_mask_np = np.array(self._in_range_mask, dtype=bool)
        rays_coords = rays_pts_flat[self._in_range_mask] # (n_valid, 3)
        self._n_valid = rays_coords.shape[0]
        self._w0 = []
        self._w_half = []
        for idx in range(0, self._n_valid, self._spatial_batch_size):
            # `spatial_forward` is defined for a single 3-vector; batch via vmap.
            w0_batch, w_half_batch, _ = jax.vmap(self._model.spatial_forward)(
                rays_coords[idx : idx + self._spatial_batch_size]
            )
            self._w0.append(w0_batch)
            self._w_half.append(w_half_batch)
        alpha, theta = self._model.temporal_omega()
        self._omega = alpha + 1j * theta
        self._b0 = None
        self._b_half = None
        if self._model.use_b:
            self._b0, self._b_half = self._model.temporal_b()
        print("Done.", flush=True)

    def get_recon_data(self) -> jax.Array:
        if self._w_half is None:
            self._evaluate()
        recon = []
        for idx in range(0, self._n_valid, self._spatial_batch_size):
            recon_batch = neuraldmd_recon_from_cached(self._times, self._w0[idx // self._spatial_batch_size], self._w_half[idx // self._spatial_batch_size], self._omega, self._b0, self._b_half)
            recon.append(recon_batch) # (spatial_batch_size, frames)
        recon = jnp.concat(recon, axis=0) # (n_valid, frames)
        recon = jnp.clip(recon, -1.0, 1.0)
        return recon

    def get_dynamic_mode_data(self, mode_idx: int) -> jax.Array:
        eps = 1e-6
        if self._w_half is None:
            self._evaluate()
        mode_real = []
        mode_imag = []
        for idx in range(0, self._n_valid, self._spatial_batch_size):
            mode_real_batch, mode_imag_batch = neuraldmd_mode_dynamic_from_cached(self._times, mode_idx, self._w_half[idx // self._spatial_batch_size], self._omega, self._b_half)
            mode_real.append(mode_real_batch) # (spatial_batch_size, frames)
            mode_imag.append(mode_imag_batch) # (spatial_batch_size, frames)
        mode_real = jnp.concat(mode_real, axis=0)
        mode_imag = jnp.concat(mode_imag, axis=0)
        mode_real_max_norm = jnp.max(jnp.abs(mode_real))
        mode_imag_max_norm = jnp.max(jnp.abs(mode_imag))
        if mode_real_max_norm < eps:
            mode_real = jnp.zeros_like(mode_real)
        else:
            mode_real /= mode_real_max_norm
        if mode_imag_max_norm < eps:
            mode_imag = jnp.zeros_like(mode_imag)
        else:
            mode_imag /= mode_imag_max_norm
        return mode_real, mode_imag

    def get_rgb_sigma(self, frames_data: jax.Array, color_map: str, sigma_scale: float) -> np.array:
        cmap = plt.get_cmap(color_map)
        frames_data = np.array(frames_data, dtype=np.float32)
        frames_rgb = cmap((frames_data + 1.0) / 2.0)[..., :3]
        frames_sigma = sigma_scale * np.abs(frames_data)
        return frames_rgb, frames_sigma

    def render_evolution(self, frames_data: jax.Array, save_path: str, color_map: str, sigma_scale: float, bounding_box: bool = True, bounding_box_thickness: float = 0.05, bg_white: bool = True) -> None:
        rays_rgb = np.zeros((self._res * self._res * self._n_samples, self.frames, 3))
        rays_sigma = np.zeros((self._res * self._res * self._n_samples, self.frames))
        frames_rgb, frames_sigma = self.get_rgb_sigma(frames_data, color_map, sigma_scale) # (n_valid, frames, 3), (n_valid, frames)
        rays_rgb[self._in_range_mask_np] = frames_rgb
        rays_sigma[self._in_range_mask_np] = frames_sigma
        if bounding_box:
            rays_rgb, rays_sigma = add_bounding_box(self._rays_np, rays_rgb, rays_sigma, thickness=bounding_box_thickness)
        rays_rgb = np.permute_dims(rays_rgb, (1, 0, 2)).reshape((self.frames, self._res, self._res, self._n_samples, 3))
        rays_sigma = rays_sigma.T.reshape((self.frames, self._res, self._res, self._n_samples))
        rays_rgb = jnp.array(rays_rgb, dtype=jnp.float32)
        rays_sigma = jnp.array(rays_sigma, dtype=jnp.float32)
        rendered_imgs, opacities = render_rays_jit(self._rays, rays_rgb, rays_sigma)
        if bg_white:
            rendered_imgs = composite_background(rendered_imgs, opacities, jnp.ones((3,), dtype=jnp.float32))
        rendered_imgs = np.array(rendered_imgs, dtype=np.float32)
        rendered_imgs = np.round(rendered_imgs * 255).astype(np.uint8)
        iio.imwrite(save_path, rendered_imgs, duration=20, loop=0)

    def render_recon(self, save_path: str, color_map: str, sigma_scale: float, bounding_box: bool = True, bounding_box_thickness: float = 0.05, bg_white: bool = True) -> None:
        print("Rendering reconstruction.", flush=True)
        frames_data = self.get_recon_data()
        self.render_evolution(frames_data, save_path, color_map, sigma_scale, bounding_box, bounding_box_thickness, bg_white)
        print("Done.", flush=True)

    def render_dynamic_mode(self, mode_idx: int, real_path: str, imag_path: str, color_map: str, sigma_scale: float, bounding_box: bool = True, bounding_box_thickness: float = 0.05, bg_white: bool = True) -> None:
        print(f"Rendering mode {mode_idx}")
        frames_data_real, frames_data_imag = self.get_dynamic_mode_data(mode_idx)
        self.render_evolution(frames_data_real, real_path, color_map, sigma_scale, bounding_box, bounding_box_thickness, bg_white)
        self.render_evolution(frames_data_imag, imag_path, color_map, sigma_scale, bounding_box, bounding_box_thickness, bg_white)
        print("Done.", flush=True)
        
        
class NeuralDMDIPVolumeVisualizer:
    def __init__(
        self,
        model: NeuralDMD,
        time_scale: float,
        res: int,
        color_map: str = "bwr"
    ):
        self._model = model
        self._time_scale = time_scale
        self._res = res
        self._w0 = None
        self._w_half = None
        self._omega = None
        self._b0 = None
        self._b_half = None
        self.view_theta = 0.0
        self.view_phi = 0.0
        # self._ipv_azimuth = 0.0
        # self._ipv_elevation = 0.0
        self.camera_r = 1.0
        self._extent = [[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]]
        self.xyzlabel = ["y", "z", "x"]
        self._tf = get_tf(color_map)


    def set_rendering_params(
        self,
        view_theta: float,
        view_phi: float,
        camera_r: float,
        color_map: Optional[str] = None,
        domain_size: Optional[float] = None,
        xyzlabel: Optional[list[str]] = None
    ) -> None:
        # view_axis = spherical_to_cartesian(1.0, view_theta, view_phi)
        # x = float(jax.device_get(view_axis[0]))
        # y = float(jax.device_get(view_axis[1]))
        # z = float(jax.device_get(view_axis[2]))
        # _, ipv_theta, ipv_phi = cartesian_to_spherical(z, x, y) # ipyvolume considers +y as upward vertical, and +z as 0-azimuth direction
        # self._ipv_azimuth = rad_to_deg(ipv_phi)
        # self._ipv_elevation = 90.0 - rad_to_deg(ipv_theta)
        self.view_theta = view_theta
        self.view_phi = view_phi
        self.camera_r = camera_r
        if color_map is not None:
            self._tf = get_tf(color_map)
        if domain_size is not None:
            self._extent = [[-domain_size / 2, domain_size / 2], [-domain_size / 2, domain_size / 2], [-domain_size / 2, domain_size / 2]]
        if xyzlabel is not None:
            self.xyzlabel = xyzlabel

    def _evaluate(self) -> None:
        print("IPV: evaluation.", flush=True)
        coords = jnp.meshgrid(
            jnp.arange(self._res, dtype=jnp.float32) * (2.0 / self._res) - 1.0,
            jnp.arange(self._res, dtype=jnp.float32) * (2.0 / self._res) - 1.0,
            jnp.arange(self._res, dtype=jnp.float32) * (2.0 / self._res) - 1.0,
            indexing="ij"
        )
        coords = jnp.stack(coords, axis=-1).reshape(-1, 3)
        # `spatial_forward` is defined for a single 3-vector; batch via vmap.
        self._w0, self._w_half, _ = jax.vmap(self._model.spatial_forward)(coords)
        alpha, theta = self._model.temporal_omega()
        self._omega = alpha + 1j * theta
        if self._model.use_b:
            self._b0, self._b_half = self._model.temporal_b()
        print("Done.", flush=True)

    def render_volume(self, volume_data: np.array) -> ipv.Volume:
        volume_data = np.permute_dims(volume_data, (1, 2, 0))
        volume = ipv.volshow(volume_data, extent=self._extent, tf=self._tf)
        volume.opacity_scale = 0.05
        volume.brightness = 1.25
        ipv.view(rad_to_deg(self.view_phi), 90.0 - rad_to_deg(self.view_theta), self.camera_r)
        ipv.xyzlabel(*self.xyzlabel)
        return volume

    def get_volume_data_real(self, mode_idx: int, time: float) -> np.array:
        eps = jnp.array(1e-6, dtype=jnp.float32)
        if self._w_half is None:
            self._evaluate()
        volume_data = None
        if mode_idx == 0:
            if self._model.use_b:
                volume_data = (self._b0 * self._w0).reshape(-1)
            else:
                volume_data = self._w0.reshape(-1)
        else:
            coef = jnp.exp(self._omega[mode_idx - 1] * time * self._time_scale)
            if self._model.use_b:
                volume_data = 2 * jnp.real(self._b_half[mode_idx - 1] * coef * self._w_half[:, mode_idx - 1])
            else:
                volume_data = 2 * jnp.real(coef * self._w_half[:, mode_idx - 1])
        volume_data_max_norm = jnp.max(jnp.abs(volume_data))
        if volume_data_max_norm < eps:
            volume_data = jnp.zeros_like(volume_data)
        else:
            volume_data /= volume_data_max_norm
        volume_data = volume_data.reshape(self._res, self._res, self._res)
        volume_data = np.array(volume_data, dtype=np.float32)
        return volume_data

    def get_volume_data_imag(self, mode_idx: int, time: float) -> np.array:
        eps = jnp.array(1e-6, dtype=jnp.float32)
        if self._w_half is None:
            self._evaluate()
        volume_data = None
        coef = jnp.exp(self._omega[mode_idx - 1] * time * self._time_scale)
        if self._model.use_b:
            volume_data = jnp.imag(self._b_half[mode_idx - 1] * coef * self._w_half[:, mode_idx - 1])
        else:
            volume_data = jnp.imag(coef * self._w_half[:, mode_idx - 1])
        volume_data_max_norm = jnp.max(jnp.abs(volume_data))
        if volume_data_max_norm < eps:
            volume_data = jnp.zeros_like(volume_data)
        else:
            volume_data /= volume_data_max_norm
        volume_data = volume_data.reshape(self._res, self._res, self._res)
        volume_data = np.array(volume_data, dtype=np.float32)
        return volume_data

    def save_volume(self, volume_data: np.array, save_path: str) -> None:
        ipv.figure()
        self.render_volume(volume_data)
        ipv.save(save_path)

    def create_widget(self, volume_data: np.array) -> Box:
        # Avoid `ipv.gcc()` global container state (can duplicate renders in VS Code).
        # Instead, return the figure widget plus explicit controls bound to the volume.
        fig = ipv.figure()
        volume = self.render_volume(volume_data)

        opacity_slider = widgets.FloatSlider(
            value=float(volume.opacity_scale),
            min=0.0,
            max=0.25,
            step=0.005,
            description="Opacity",
            readout_format=".3f",
            continuous_update=True,
            layout=widgets.Layout(width="320px"),
        )
        brightness_slider = widgets.FloatSlider(
            value=float(volume.brightness),
            min=0.1,
            max=3.0,
            step=0.05,
            description="Brightness",
            readout_format=".2f",
            continuous_update=True,
            layout=widgets.Layout(width="320px"),
        )

        def _set_opacity(change):
            volume.opacity_scale = float(change["new"])

        def _set_brightness(change):
            volume.brightness = float(change["new"])

        opacity_slider.observe(_set_opacity, names="value")
        brightness_slider.observe(_set_brightness, names="value")

        controls = widgets.HBox([opacity_slider, brightness_slider])
        return widgets.VBox([controls, fig])

    def save_volume_real(self, mode_idx: int, time: float, save_html: bool, html_path: str, save_npy: bool, npy_path: str) -> None:
        print(f"IPV: mode {mode_idx}, time {time}, real.", flush=True)
        volume_data = self.get_volume_data_real(mode_idx, time)
        if save_html:
            self.save_volume(volume_data, html_path)
        if save_npy:
            np.save(npy_path, volume_data)
        print(f"Done.")

    def save_volume_imag(self, mode_idx: int, time: float, save_html: bool, html_path: str, save_npy: bool, npy_path: str) -> None:
        print(f"IPV: mode {mode_idx}, time {time}, imag.", flush=True)
        volume_data = self.get_volume_data_imag(mode_idx, time)
        if save_html:
            self.save_volume(volume_data, html_path)
        if save_npy:
            np.save(npy_path, volume_data)
        print(f"Done.")

    def create_widget_real(self, mode_idx: int, time: float) -> Box:
        volume_data = self.get_volume_data_real(mode_idx, time)
        container = self.create_widget(volume_data)
        return container

    def create_widget_imag(self, mode_idx: int, time: float) -> Box:
        volume_data = self.get_volume_data_imag(mode_idx, time)
        container = self.create_widget(volume_data)
        return container


# def export_modes_ipyvolume_html(
#     model: NeuralDMD,
#     resolution: int,
#     save_path: str,
#     *,
#     time_scale: float = 1.0,
#     eps: float = 1e-6,
#     significance_threshold: float = 5e-3,
#     max_modes: Optional[int] = None,
# ) -> None:
#     """Export each significant mode's real/imag parts to ipyvolume HTML.

#     Modes are filtered/sorted in the same way as `visualize_neuraldmd_results`:
#     - Sort by `theta` (imag part of omega)
#     - Keep modes where `exp(alpha * time_scale) >= significance_threshold`

#     Each volume is max-normalized independently. If `max(abs(volume)) < eps`,
#     the entire volume is set to 0.

#     Output files:
#       - `{save_path}/sorted_mode_{i}_real.html`
#       - `{save_path}/sorted_mode_{i}_imag.html`

#     The spatial field of view is always [-1, 1] for x/y/z.
#     """

#     os.makedirs(save_path, exist_ok=True)

#     # Build spatial grid in [-1, 1]^3.
#     axis = (jnp.arange(resolution, dtype=jnp.float32) + 0.5) * (2.0 / resolution) - 1.0
#     gx, gy, gz = jnp.meshgrid(axis, axis, axis, indexing="ij")
#     coords = jnp.stack([gx, gy, gz], axis=-1).reshape(-1, 3)  # (N, 3)

#     # Compute spatial modes.
#     _w0, w_half, _w = jax.vmap(model.spatial_forward)(coords)  # (N, 1), (N, r_half)
#     if model.use_b:
#         _b0, b_half = model.temporal_b()  # (1,), (r_half,)
#         modes = w_half * b_half  # (N, r_half)
#     else:
#         modes = w_half
#     modes_real = jnp.real(modes)
#     modes_imag = jnp.imag(modes)

#     # Sort/filter indices as in `visualize_neuraldmd_results`.
#     alpha, theta = model.temporal_omega()  # (r_half,)
#     sorted_modes_idx = jnp.argsort(theta)
#     mode_significant = jnp.exp(alpha * time_scale) >= significance_threshold
#     sorted_mode_significant = mode_significant[sorted_modes_idx]
#     sorted_significant_modes_idx = sorted_modes_idx[sorted_mode_significant] + 1  # 1-based
#     sorted_significant_modes_idx = jax.device_get(sorted_significant_modes_idx)

#     if max_modes is not None:
#         sorted_significant_modes_idx = sorted_significant_modes_idx[:max_modes]

#     cmap = plt.get_cmap("bwr")
#     extent = [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]

#     for i, mode_idx in enumerate(sorted_significant_modes_idx, start=1):
#         col = int(mode_idx) - 1

#         vol_r = modes_real[:, col].reshape((resolution, resolution, resolution))
#         vol_i = modes_imag[:, col].reshape((resolution, resolution, resolution))

#         def _normalize(v: jax.Array) -> np.ndarray:
#             max_abs = jnp.max(jnp.abs(v))
#             v = jnp.where(max_abs >= eps, v / max_abs, jnp.array(0.0, dtype=jnp.float32))
#             return np.array(v, dtype=np.float32)

#         vol_r_np = _normalize(vol_r)
#         vol_i_np = _normalize(vol_i)

#         # Build a diverging transfer function similar to 'bwr': blue (neg) -> white (0) -> red (pos).
#         # We approximate this by sampling matplotlib's bwr colormap into a 256-entry RGBA table.
#         x = np.linspace(-1.0, 1.0, 256, dtype=np.float32)
#         rgba = cmap((x + 1.0) / 2.0).astype(np.float32)
#         rgba[:, 3] = np.clip(np.abs(x), 0.0, 1.0)  # more transparent near 0

#         def _save_volume(vol: np.ndarray, suffix: str) -> None:
#             fig = ipv.figure()
#             vol_widget = ipv.volshow(vol, extent=extent)
#             # Best-effort: configure transferfunction if present.
#             try:
#                 if hasattr(vol_widget, "tf") and hasattr(vol_widget.tf, "rgba"):
#                     vol_widget.tf.rgba = rgba.tolist()
#             except Exception:
#                 pass
#             out_path = os.path.join(save_path, f"sorted_mode_{i}_{suffix}.html")
#             ipv.save(out_path)
#             ipv.clear()

#         _save_volume(vol_r_np, "real")
#         _save_volume(vol_i_np, "imag")


def visualize_ground_truth(
    fields: np.ndarray,
    res: int,
    camera_r: float,
    view_theta: float,
    view_phi: float,
    img_size: float,
    focal_length: float,
    near_radius: float,
    far_radius: float,
    n_samples: int,
    sigma_scale: float,
    save_path: str,
    bounding_box: bool = True,
    bounding_box_thickness: float = 0.01,
    bg_white: bool = True,
    color_map: Optional[str] = None,
    const_sigma: bool = False
) -> None:
    ray_data_sampler = partial(
        interpolation_ray_data_sampler,
        fields=fields,
        sigma_scale=sigma_scale,
        bounding_box=bounding_box,
        bounding_box_thickness=bounding_box_thickness,
        color_map=color_map,
        const_sigma=const_sigma
    )
    images, opacities = volumetric_render(
        ray_data_sampler,
        img_size,
        img_size,
        res,
        res,
        camera_r,
        view_theta,
        view_phi,
        focal_length,
        near_radius,
        far_radius,
        n_samples
    )
    if bg_white:
        print("Adding white background...", flush=True)
        images = composite_background(images, opacities, jnp.array([1, 1, 1], dtype=jnp.float32))
        print("Done.", flush=True)
    images = np.array(images, dtype=np.float32)
    images = np.round(images * 255).astype(np.uint8)
    iio.imwrite(save_path, images, duration=20, loop=0)
    # make_gif(images, f"{root_dir}/{case_name}/ground_truth.gif")


# def visualize_neuraldmd_results(
#     model_dir: str,
#     results_dir: str,
#     case_name: str,
#     frames: int,
#     res: int,
#     camera_r: float,
#     view_theta: float,
#     view_phi: float,
#     img_size: float,
#     focal_length: float,
#     near_radius: float,
#     far_radius: float,
#     n_samples: int,
#     sigma_scale: float,
#     bounding_box: bool = True,
#     bounding_box_thickness: float = 0.01,
#     spatial_batch_size: int = 4096,
#     recon: bool = True,
#     dynamic_modes: bool = False,
#     modes_static: bool = False,
#     bg_white: bool = True,
#     color_map: Optional[str] = None,
#     const_sigma: bool = False
# ) -> None:
#     hyperparams = read_json(f"{model_dir}/{case_name}/hyperparams.json")
#     model = NeuralDMD(
#         r=hyperparams["rank"],
#         key=jax.random.PRNGKey(hyperparams["random_seed"]),
#         hidden_size=hyperparams["hidden_size"],
#         hidden_layers=hyperparams["hidden_layers"],
#         num_frequencies=hyperparams["num_frequencies"],
#         temporal_latent_dim=hyperparams["temporal_latent_dim"],
#         temporal_hidden=hyperparams["temporal_hidden"],
#         temporal_hidden_layers=hyperparams["temporal_hidden_layers"],
#         use_b=hyperparams["use_b"]
#     )
#     model = eqx.tree_deserialise_leaves(f"{model_dir}/{case_name}/best_model.eqx", model)
#     dynamic_mode_indices = None
#     alpha, theta = model.temporal_omega()
#     sorted_modes_idx = jnp.argsort(theta)
#     mode_significant = jnp.exp(alpha * hyperparams["time_scale"]) >= 5e-3
#     sorted_mode_significant = mode_significant[sorted_modes_idx]
#     sorted_significant_modes_idx = sorted_modes_idx[sorted_mode_significant] + 1
#     if dynamic_modes:
#         dynamic_mode_indices = list(jax.device_get(sorted_significant_modes_idx))
#     ray_data_sampler = partial(
#         neuraldmd_ray_data_sampler, 
#         model=model, 
#         frames=frames, 
#         time_scale=hyperparams["time_scale"], 
#         sigma_scale=sigma_scale,
#         spatial_batch_size=spatial_batch_size,
#         bounding_box=bounding_box, 
#         bounding_box_thickness=bounding_box_thickness,
#         recon=recon,
#         dynamic_mode_indices=dynamic_mode_indices,
#         modes_static=modes_static,
#         color_map=color_map,
#         const_sigma=const_sigma
#     )
#     images, opacities = volumetric_render(
#         ray_data_sampler,
#         img_size,
#         img_size,
#         res,
#         res,
#         camera_r,
#         view_theta,
#         view_phi,
#         focal_length,
#         near_radius,
#         far_radius,
#         n_samples
#     ) # (batch, h, w, 3), (batch, h, w)
#     if bg_white:
#         print("Adding white background...",flush=True)
#         images = composite_background(images, opacities, jnp.array([1, 1, 1], dtype=jnp.float32)) # (batch, h, w, 3)
#         print("Done.", flush=True)
#     images = np.array(images, dtype=np.float32)
#     start_batch_idx = 0
#     if recon:
#         recon_frames = np.round(images[start_batch_idx:start_batch_idx + frames] * 255).astype(np.uint8)
#         iio.imwrite(f"{results_dir}/{case_name}/reconstruction.gif", recon_frames, duration=20, loop=0)
#         start_batch_idx += frames
#     if dynamic_modes:
#         for i in range(1, len(dynamic_mode_indices) + 1):
#             evo_real_frames = np.round(images[start_batch_idx:start_batch_idx + frames] * 255).astype(np.uint8)
#             iio.imwrite(f"{results_dir}/{case_name}/sorted_mode_{i}_real.gif", evo_real_frames, duration=20, loop=0)
#             start_batch_idx += frames
#             evo_imag_frames = np.round(images[start_batch_idx:start_batch_idx + frames] * 255).astype(np.uint8)
#             iio.imwrite(f"{results_dir}/{case_name}/sorted_mode_{i}_imag.gif", evo_imag_frames, duration=20, loop=0)
#             start_batch_idx += frames
#     if modes_static:
#         iio.imwrite(f"{results_dir}/{case_name}/dc_mode.png", np.round(images[start_batch_idx] * 255).astype(np.uint8))
#         for i in range(1, len(sorted_significant_modes_idx)):
#             idx = jax.device_get(sorted_significant_modes_idx[i])
#             iio.imwrite(f"{results_dir}/{case_name}/sorted_mode_{i}_real.png", np.round(images[start_batch_idx + 2 * idx - 1] * 255).astype(np.uint8))
#             iio.imwrite(f"{results_dir}/{case_name}/sorted_mode_{i}_imag.png", np.round(images[start_batch_idx + 2 * idx] * 255).astype(np.uint8))
#     omega = alpha + 1j * theta
#     exp_eigen = jnp.exp(omega)
#     plot_exp_eigen(np.array(exp_eigen, dtype=np.complex64), "Exp of Eigenvalues", f"{results_dir}/{case_name}/exp_eigen_plot.png")

# def plot_history(
#     model_dir: str,
#     result_dir: str,
#     case_name: str,
#     epochs: int
# ) -> None:
#     history = read_json(f"{model_dir}/{case_name}/epoch_{epochs}/history.json")
#     keys = list(history[0].keys())
#     n = len(keys)
#     m = math.ceil(n / 2)
#     fig, ax = plt.subplots(m, 2, squeeze=False)
#     for i, k in enumerate(keys):
#         ax[i // 2, i % 2].plot([record[k] for record in history])
#         ax[i // 2, i % 2].set_xlabel("Epochs")
#         ax[i // 2, i % 2].set_title(k)
#     fig.savefig(f"{result_dir}/history.png")

def plot_history(
    model_dir: str,
    result_dir: str,
    case_name: str,
    epochs: int,
) -> None:
    history = read_json(f"{model_dir}/{case_name}/epoch_{epochs}/history.json")
    keys = list(history[0].keys())
    for k in keys:
        if k.lower() != "epoch":
            plt.figure()
            plt.plot([record[k] for record in history])
            plt.xlabel("Epoch")
            plt.title(k)
            plt.savefig(f"{result_dir}/{case_name}/{str.replace(k, '/', '_')}.png")
            plt.close()
