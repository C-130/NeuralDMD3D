import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import equinox as eqx
import matplotlib.pyplot as plt
from typing import Callable, Optional
from neuraldmd import NeuralDMD
from functools import partial
import imageio.v3 as iio
from utils import read_json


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
    return rays


@eqx.filter_jit
def render_rays_jit(
    rays: jax.Array,
    rays_rgb: jax.Array,
    rays_sigma: jax.Array
) -> tuple[jax.Array, jax.Array]:
    # `rays` has shape (..., n_samples + 1, 3); support both batched and unbatched
    # callers by always operating on the last two axes.
    dists = jnp.sqrt(jnp.sum((rays[..., 1:, :] - rays[..., :-1, :]) ** 2, axis=-1, keepdims=False)) # (..., n_samples)
    p = jnp.exp(-dists * rays_sigma) # ([batch], W, H, n_samples)
    alpha = 1.0 - p # ([batch], W, H, n_samples)
    transmittance = jnp.concat([jnp.ones(alpha.shape[:-1] + (1,), dtype=jnp.float32), jnp.cumprod(p, axis=-1)], axis=-1) # ([batch], W, H, n_samples + 1)
    rendered_imgs = jnp.sum(alpha[..., None] * transmittance[..., :-1, None] * rays_rgb, axis=-2, keepdims=False) # ([batch], W, H, 3)
    opacities = 1.0 - transmittance[..., -1] # ([batch], W, H)
    rendered_imgs = jnp.flip(jnp.swapaxes(rendered_imgs, -3, -2), axis=-3) # ([batch], H, W, 3)
    # Swap only the spatial axes (W,H) -> (H,W), regardless of whether a batch axis exists.
    opacities = jnp.flip(jnp.swapaxes(opacities, -2, -1), axis=-2) # ([batch], H, W)
    return rendered_imgs, opacities


@eqx.filter_jit
def neuraldmd_recon_intensity(rays_coords: jax.Array, times: jax.Array, model: NeuralDMD) -> tuple[jax.Array, jax.Array, jax.Array]:
    # n = rays_coords.shape[0]
    # t = times.shape[0]
    print("Sampling reconstruction data...", flush=True)
    w0, w_half, _ = jax.vmap(model.spatial_forward)(rays_coords) # (n, 1), (n, r_half)
    alpha, theta = model.temporal_omega() # (r_half,), (r_half,)
    omega = alpha + 1j * theta # (r_half,)
    coefs = jnp.exp(omega[:, None] * times) # (r_half, t)
    if model.use_b:
        b0, b_half = model.temporal_b() # (1,), (r_half,)
        recon = 2 * jnp.real(jnp.einsum("br, rt, r -> bt", w_half, coefs, b_half)) + w0 * b0 # (n, t)
    else:
        recon = 2 * jnp.real(jnp.einsum("br, rt -> bt", w_half, coefs)) + w0 # (n, t)
    print("Done.", flush=True)
    return recon, w0, w_half


@eqx.filter_jit
def neuraldmd_mode_dynamic(
    rays_coords: jax.Array, 
    times: jax.Array, 
    model: NeuralDMD, 
    mode_idx: int, 
    cached_w_half: Optional[jax.Array] = None
) -> tuple[jax.Array, jax.Array]:
    w_half = cached_w_half
    if cached_w_half is None:
        _, w_half, _ = jax.vmap(model.spatial_forward)(rays_coords) # (n, r_half)
    alpha, theta = model.temporal_omega() # (r_half,), (r_half,)
    omega = alpha + 1j * theta # (r_half,)
    coefs = jnp.exp(omega[mode_idx - 1] * times) # (t,)
    if model.use_b:
        _, b_half = model.temporal_b() # (r_half,)
        evo_real = jnp.real(b_half[mode_idx - 1] * w_half[:, mode_idx - 1:mode_idx] * coefs) # (n, t)
        evo_imag = jnp.imag(b_half[mode_idx - 1] * w_half[:, mode_idx - 1:mode_idx] * coefs) # (n, t)
    else:
        evo_real = jnp.real(w_half[:, mode_idx - 1:mode_idx] * coefs) # (n, t)
        evo_imag = jnp.imag(w_half[:, mode_idx - 1:mode_idx] * coefs) # (n, t)
    return evo_real, evo_imag


@eqx.filter_jit
def neuraldmd_modes_static(
    rays_coords: jax.Array,
    model: NeuralDMD,
    cached_w0: Optional[jax.Array] = None,
    cached_w_half: Optional[jax.Array] = None
) -> tuple[jax.Array, jax.Array, jax.Array]:
    w0 = cached_w0
    w_half = cached_w_half
    if cached_w0 is None or cached_w_half is None:
        w0, w_half, _ = jax.vmap(model.spatial_forward)(rays_coords) # (n, 1), (n, r_half)
    if model.use_b:
        b0, b_half = model.temporal_b() # (1,), (r_half,)
        dc_mode = w0 * b0 # (n, 1)
        modes_real = jnp.real(w_half * b_half) # (n, r_half)
        modes_imag = jnp.imag(w_half * b_half) # (n, r_half)
    else:
        dc_mode = w0 # (n, 1)
        modes_real = jnp.real(w_half) # (n, r_half)
        modes_imag = jnp.imag(w_half) # (n, r_half)
    return dc_mode, modes_real, modes_imag # (n, 1), (n, r_half), (n, r_half)


def neuraldmd_ray_data_sampler(
    rays: np.ndarray,
    model: NeuralDMD,
    frames: int,
    time_scale: float,
    sigma_scale: float,
    spatial_batch_size: int = 4096,
    x_range: tuple[float, float] = (-1.0, 1.0),
    y_range: tuple[float, float] = (-1.0, 1.0),
    z_range: tuple[float, float] = (-1.0, 1.0),
    bounding_box: bool = True,
    bounding_box_thickness: float = 0.01,
    recon: bool = True,
    dynamic_mode_indices: Optional[list[int]] = None,
    modes_static: bool = True,
    color_map: Optional[str] = None,
    const_sigma: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    assert(recon or (dynamic_mode_indices is not None and len(dynamic_mode_indices) > 0) or modes_static) # avoid giving empty outputs
    eps=1e-6
    w, h, n_samples, _ = rays.shape
    n = w * h * n_samples
    rays = rays.reshape(-1, 3) # (n, 3)
    in_range_mask = (rays[:, 0] >= x_range[0]) & (rays[:, 0] <= x_range[1]) & (rays[:, 1] >= y_range[0]) & (rays[:, 1] <= y_range[1]) & (rays[:, 2] >= z_range[0]) & (rays[:, 2] <= z_range[1])
    rays_coords = rays[in_range_mask] # (n_valid, 3)
    n_valid = rays_coords.shape[0]
    times = jnp.linspace(0, 1, frames, dtype=jnp.float32) * time_scale # (frames,)
    cached_w0 = None
    cached_w_half = None
    results = []
    if recon:
        recon_frames = []
        cached_w0 = []
        cached_w_half = []
        for idx in range(0, n_valid, spatial_batch_size):
            recon_spatial_batch, cached_w0_spatial_batch, cached_w_half_spatial_batch = neuraldmd_recon_intensity(rays_coords[idx:idx+spatial_batch_size], times, model) # (frames, spatial_batch_size)
            recon_frames.append(recon_spatial_batch)
            cached_w0.append(cached_w0_spatial_batch)
            cached_w_half.append(cached_w_half_spatial_batch)
        recon_frames = jnp.concat(recon_frames, axis=0) # (n_valid, frames)
        # cached_w0 = jnp.concat(cached_w0, axis=0)
        # cached_w_half = jnp.concat(cached_w_half, axis=0)
        recon_frames /= jnp.max(jnp.abs(recon_frames))
        results.append(recon_frames)
    if dynamic_mode_indices is not None and len(dynamic_mode_indices) > 0:
        for i, mode_idx in enumerate(dynamic_mode_indices):
            print(f"Dynamic mode, sorted idx {i}.", flush=True)
            mode_idx = int(mode_idx)
            evo_real = []
            evo_imag = []
            for idx in range(0, n_valid, spatial_batch_size):
                cached_w_half_spatial_batch = None
                if cached_w_half is not None:
                    cached_w_half_spatial_batch = cached_w_half[idx // spatial_batch_size]
                evo_real_spatial_batch, evo_imag_spatial_batch = neuraldmd_mode_dynamic(rays_coords, times, model, mode_idx, cached_w_half=cached_w_half_spatial_batch) # (spatial_batch_size, frames), (spatial_batch_size, frames)
                evo_real.append(evo_real_spatial_batch)
                evo_imag.append(evo_imag_spatial_batch)
            evo_real = jnp.concat(evo_real, axis=0) # (n_valid, frames)
            evo_imag = jnp.concat(evo_imag, axis=0) # (n_valid, frames)
            evo_real_max_norm = jnp.max(jnp.abs(evo_real))
            evo_imag_max_norm = jnp.max(jnp.abs(evo_imag))
            if evo_real_max_norm >= eps:
                evo_real /= evo_real_max_norm
            else:
                evo_real = jnp.zeros_like(evo_real)
            if evo_imag_max_norm >= eps:
                evo_imag /= jnp.max(jnp.abs(evo_imag))
            else:
                evo_imag = jnp.zeros_like(evo_imag)
            results.append(evo_real)
            results.append(evo_imag)
            print("Done.", flush=True)
    if modes_static:
        print("Static modes.", flush=True)
        dc_mode = []
        modes_real = []
        modes_imag = []
        for idx in range(0, n_valid, spatial_batch_size):
            cached_w0_spatial_batch = None
            cached_w_half_spatial_batch = None
            if cached_w0 is not None:
                cached_w0_spatial_batch = cached_w0[idx // spatial_batch_size]
            if cached_w_half is not None:
                cached_w_half_spatial_batch = cached_w_half[idx // spatial_batch_size]
            dc_mode_spatial_batch, modes_real_spatial_batch, modes_imag_spatial_batch = neuraldmd_modes_static(rays_coords, model, cached_w0=cached_w0_spatial_batch, cached_w_half=cached_w_half_spatial_batch)
            dc_mode.append(dc_mode_spatial_batch)
            modes_real.append(modes_real_spatial_batch)
            modes_imag.append(modes_imag_spatial_batch)
        dc_mode = jnp.concat(dc_mode, axis=0) # (n_valid, 1)
        modes_real = jnp.concat(modes_real, axis=0) # (n_valid, r)
        modes_imag = jnp.concat(modes_imag, axis=0) # (n_valid, r)
        # dc_mode, modes_real, modes_imag = neuraldmd_modes_static(rays_coords, model, cached_w0=cached_w0, cached_w_half=cached_w_half) # (1, n_valid), (r_half, n_valid), (r_half, n_valid)
        dc_mode_max_norm = jnp.max(jnp.abs(dc_mode), axis=0)
        modes_real_max_norm = jnp.max(jnp.abs(modes_real), axis=0)
        modes_imag_max_norm = jnp.max(jnp.abs(modes_imag), axis=0)
        dc_mode = jnp.where(dc_mode_max_norm >= eps, dc_mode / dc_mode_max_norm, jnp.array(0.0, dtype=jnp.float32))
        modes_real = jnp.where(modes_real_max_norm >= eps, modes_real / modes_real_max_norm, jnp.array(0.0, dtype=jnp.float32))
        modes_imag = jnp.where(modes_imag_max_norm >= eps, modes_imag / modes_imag_max_norm, jnp.array(0.0, dtype=jnp.float32))
        results.append(dc_mode)
        results.append(modes_real)
        results.append(modes_imag)
        print("Done.", flush=True)
    results = jnp.concat(results, axis=1) # (n_valid, batch_dim)
    results = np.array(results, dtype=np.float32)
    batch_dim = results.shape[1]
    print("Converting scalar values to colors and opacity...", flush=True)
    rays_rgb = np.zeros((n, batch_dim, 3), dtype=np.float32)
    rays_sigma = np.zeros((n, batch_dim), dtype=np.float32)
    if color_map is not None:
        cmap = plt.get_cmap(color_map)
        rays_rgb[in_range_mask] = cmap((1.0 + results) / 2)[...,:-1]
    else:
        rays_rgb[in_range_mask] = np.array([1, 0, 0], dtype=np.float32) * (results >= 0).astype(np.float32)[:, :, None] + np.array([0, 0, 1], dtype=np.float32) * (results < 0).astype(np.float32)[:, :, None]
    if const_sigma:
        rays_sigma[in_range_mask] = np.ones_like(results, dtype=np.float32) * sigma_scale
    else:
        rays_sigma[in_range_mask] = np.abs(results) * sigma_scale
    if bounding_box:
        print("Adding bounding box...", flush=True)
        rays_rgb, rays_sigma = add_bounding_box(rays, rays_rgb, rays_sigma, x_range=x_range, y_range=y_range, z_range=z_range, thickness=bounding_box_thickness)
        print("Bounding box: Done.", flush=True)
    rays_rgb = np.permute_dims(rays_rgb, (1, 0, 2)).reshape(batch_dim, w, h, n_samples, 3) # (batch_dim, W, H, n_samples, 3)
    rays_sigma = rays_sigma.T.reshape(batch_dim, w, h, n_samples) # (batch_dim, W, H, n_samples)
    print("Done.", flush=True)
    return rays_rgb, rays_sigma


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
    print("Generating rays.", flush=True)
    rays = get_rays_jit(img_w, img_h, nx, ny, camera_r, view_theta, view_phi, focal_length, near_radius, far_radius, n_samples) # (W, H, n_samples + 1, 3)
    rays = np.array(rays, dtype=np.float32)
    print("Sampling ray colors.", flush=True)
    rays_rgb, rays_sigma = ray_data_sampler(rays[:, :, 1:]) # ([batch], W, H, n_samples, 3), ([batch], W, H, n_samples)
    rays_rgb = jnp.array(rays_rgb, dtype=jnp.float32)
    rays_sigma = jnp.array(rays_sigma, dtype=jnp.float32)
    print("Tracing rays.", flush=True)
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
    print("Volumetric render: Done.", flush=True)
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
    plt.show()


def visualize_ground_truth(
    root_dir: str,
    case_name: str,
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
    bounding_box: bool = True,
    bounding_box_thickness: float = 0.01,
    bg_white: bool = True,
    color_map: Optional[str] = None,
    const_sigma: bool = False
) -> None:
    fields = np.load(f"{root_dir}/{case_name}/emission_data.npy")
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
    iio.imwrite(f"{root_dir}/{case_name}/ground_truth.gif", images, duration=20, loop=0)
    # make_gif(images, f"{root_dir}/{case_name}/ground_truth.gif")


def visualize_neuraldmd_results(
    model_dir: str,
    results_dir: str,
    case_name: str,
    frames: int,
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
    bounding_box: bool = True,
    bounding_box_thickness: float = 0.01,
    spatial_batch_size: int = 4096,
    recon: bool = True,
    dynamic_modes: bool = False,
    modes_static: bool = False,
    bg_white: bool = True,
    color_map: Optional[str] = None,
    const_sigma: bool = False
) -> None:
    hyperparams = read_json(f"{model_dir}/{case_name}/hyperparams.json")
    model = NeuralDMD(
        r=hyperparams["rank"],
        key=jax.random.PRNGKey(hyperparams["random_seed"]),
        hidden_size=hyperparams["hidden_size"],
        hidden_layers=hyperparams["hidden_layers"],
        num_frequencies=hyperparams["num_frequencies"],
        temporal_latent_dim=hyperparams["temporal_latent_dim"],
        temporal_hidden=hyperparams["temporal_hidden"],
        temporal_hidden_layers=hyperparams["temporal_hidden_layers"],
        use_b=hyperparams["use_b"]
    )
    model = eqx.tree_deserialise_leaves(f"{model_dir}/{case_name}/best_model.eqx", model)
    dynamic_mode_indices = None
    alpha, theta = model.temporal_omega()
    sorted_modes_idx = jnp.argsort(theta)
    mode_significant = jnp.exp(alpha * hyperparams["time_scale"]) >= 5e-3
    sorted_mode_significant = mode_significant[sorted_modes_idx]
    sorted_significant_modes_idx = sorted_modes_idx[sorted_mode_significant] + 1
    if dynamic_modes:
        dynamic_mode_indices = list(jax.device_get(sorted_significant_modes_idx))
    ray_data_sampler = partial(
        neuraldmd_ray_data_sampler, 
        model=model, 
        frames=frames, 
        time_scale=hyperparams["time_scale"], 
        sigma_scale=sigma_scale,
        spatial_batch_size=spatial_batch_size,
        bounding_box=bounding_box, 
        bounding_box_thickness=bounding_box_thickness,
        recon=recon,
        dynamic_mode_indices=dynamic_mode_indices,
        modes_static=modes_static,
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
    ) # (batch, h, w, 3), (batch, h, w)
    if bg_white:
        print("Adding white background...",flush=True)
        images = composite_background(images, opacities, jnp.array([1, 1, 1], dtype=jnp.float32)) # (batch, h, w, 3)
        print("Done.", flush=True)
    images = np.array(images, dtype=np.float32)
    start_batch_idx = 0
    if recon:
        recon_frames = np.round(images[start_batch_idx:start_batch_idx + frames] * 255).astype(np.uint8)
        iio.imwrite(f"{results_dir}/{case_name}/reconstruction.gif", recon_frames, duration=20, loop=0)
        start_batch_idx += frames
    if dynamic_modes:
        for i in range(1, len(dynamic_mode_indices) + 1):
            evo_real_frames = np.round(images[start_batch_idx:start_batch_idx + frames] * 255).astype(np.uint8)
            iio.imwrite(f"{results_dir}/{case_name}/sorted_mode_{i}_real.gif", evo_real_frames, duration=20, loop=0)
            start_batch_idx += frames
            evo_imag_frames = np.round(images[start_batch_idx:start_batch_idx + frames] * 255).astype(np.uint8)
            iio.imwrite(f"{results_dir}/{case_name}/sorted_mode_{i}_imag.gif", evo_imag_frames, duration=20, loop=0)
            start_batch_idx += frames
    if modes_static:
        iio.imwrite(f"{results_dir}/{case_name}/dc_mode.png", np.round(images[start_batch_idx] * 255).astype(np.uint8))
        for i in range(1, len(sorted_significant_modes_idx)):
            idx = jax.device_get(sorted_significant_modes_idx[i])
            iio.imwrite(f"{results_dir}/{case_name}/sorted_mode_{i}_real.png", np.round(images[start_batch_idx + 2 * idx - 1] * 255).astype(np.uint8))
            iio.imwrite(f"{results_dir}/{case_name}/sorted_mode_{i}_imag.png", np.round(images[start_batch_idx + 2 * idx] * 255).astype(np.uint8))
    omega = alpha + 1j * theta
    exp_eigen = jnp.exp(omega)
    plot_exp_eigen(np.array(exp_eigen, dtype=np.complex64), "Exp of Eigenvalues", f"{results_dir}/{case_name}/exp_eigen_plot.png")
