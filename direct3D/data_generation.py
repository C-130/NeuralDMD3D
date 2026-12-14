import jax
import jax.numpy as jnp
import numpy as np
from utils import spherical_to_cartesian
from scipy.ndimage import map_coordinates


def generate_orbiting_hs(
        res: int,
        frames: int,
        cycles: float,
        axis_theta: float,
        axis_phi: float,
        orbit_r: float,
        sigma: float
) -> jax.Array:
    # Keep everything in float32 so MPS stays happy.
    axis_theta = jnp.asarray(axis_theta, dtype=jnp.float32)
    axis_phi = jnp.asarray(axis_phi, dtype=jnp.float32)
    cycles = jnp.asarray(cycles, dtype=jnp.float32)
    orbit_r = jnp.asarray(orbit_r, dtype=jnp.float32)
    sigma = jnp.asarray(sigma, dtype=jnp.float32)

    coords_x, coords_y, coords_z = jnp.meshgrid(
        (jnp.arange(res, dtype=jnp.float32) + 0.5) * 2.0 / res - 1.0,
        (jnp.arange(res, dtype=jnp.float32) + 0.5) * 2.0 / res - 1.0,
        (jnp.arange(res, dtype=jnp.float32) + 0.5) * 2.0 / res - 1.0,
        indexing="ij"
    )
    coords = jnp.stack([coords_x, coords_y, coords_z], axis=-1)
    angles = jnp.linspace(0.0, 2.0 * jnp.pi * cycles, frames, dtype=jnp.float32)
    centers = jnp.stack(
        [orbit_r * jnp.cos(angles), orbit_r * jnp.sin(angles), jnp.zeros(frames, dtype=jnp.float32)],
        axis=1,
    )[:, None, None, None, :]
    orbit_axis = spherical_to_cartesian(jnp.array(1.0, dtype=jnp.float32), axis_theta, axis_phi)
    rot_axis = jnp.cross(jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32), orbit_axis)
    rot_axis_norm = jnp.linalg.norm(rot_axis)

    # MPS backend note:
    # - Avoid Python `if` on a JAX scalar.
    # - Avoid ops that may lower to `stablehlo.composite` (e.g. `arccos`, fractional `pow`).
    eps = jnp.array(1e-6, dtype=jnp.float32)

    # Angle between +z and orbit_axis: atan2(||cross||, dot) is equivalent to arccos(dot)
    # but tends to compile more robustly across backends.
    dot = orbit_axis[2]
    rot_angle = jnp.arctan2(rot_axis_norm, dot)

    safe_norm = jnp.where(rot_axis_norm >= eps, rot_axis_norm, jnp.array(1.0, dtype=jnp.float32))
    rot_axis_unit = rot_axis / safe_norm

    # Special-case the antiparallel (+z -> -z) case: `rot_axis` is ~0 so the rotation axis
    # is undefined, but we still want the orbit axis to flip to the south pole.
    # Choose a deterministic axis in the original orbit plane (x-axis). This preserves the
    # original orbit plane and yields the expected clockwise direction when orbit_axis=-z.
    fallback_axis = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    use_fallback = (rot_axis_norm < eps) & (dot < 0)
    rot_axis_unit = jnp.where(use_fallback, fallback_axis, rot_axis_unit)

    c = jnp.cos(rot_angle)
    s = jnp.sin(rot_angle)
    centers = (
        c * centers
        + s * jnp.cross(rot_axis_unit, centers)
        + (1 - c) * jnp.sum(rot_axis_unit * centers, axis=-1, keepdims=True) * rot_axis_unit
    )

    gauss = jnp.exp(-jnp.sum((coords - centers) ** 2, axis=-1) / (2 * sigma ** 2))
    norm = (2 * jnp.pi * sigma ** 2)
    # (2*pi*sigma^2)^(3/2) = norm * sqrt(norm); avoids fractional power.
    denom = norm * jnp.sqrt(norm)
    fields = gauss / denom
    return fields


def generate_sequence(initial: np.ndarray, coordinates: np.ndarray, spin: float, times: np.ndarray, fov: float) -> np.ndarray:
    """Exact no-infall backward angular warp, followed by trilinear sampling."""
    x, y, z = coordinates
    r = np.sqrt(x*x + y*y + z*z)
    safe_r = np.maximum(r, np.finfo(float).eps)
    omega = 1 / (safe_r**1.5 + spin)
    # Reproduce the velocity model's NaN-to-zero handling where its circular
    # four-velocity is not timelike. This is NOT an ISCO emission cutoff.
    sin2 = (x*x + y*y) / safe_r**2
    sigma = safe_r**2 + spin**2 * (z / safe_r)**2
    delta = safe_r**2 - 2 * safe_r + spin**2
    gtt = -(1 - 2 * safe_r / sigma)
    gtp = -2 * spin * safe_r * sin2 / sigma
    gpp = ((safe_r**2 + spin**2)**2 - spin**2 * delta * sin2) * sin2 / sigma
    timelike = -(gtt + 2 * omega * gtp + omega**2 * gpp) > 0
    omega = np.where(timelike & (r > 0), omega, 0.0)
    # sequence = np.empty((len(times), *initial.shape), dtype=np.float64)
    sequence = []
    scale = np.asarray(initial.shape) / fov
    for i in range(len(times)):
        angle = omega * times[i]
        cosine, sine = np.cos(angle), np.sin(angle)
        # At time t, trace each output voxel BACK to its initial position.
        back_x = cosine * x + sine * y
        back_y = -sine * x + cosine * y
        image_coordinates = np.stack((
            (back_x + fov / 2) * scale[0],
            (back_y + fov / 2) * scale[1],
            (z + fov / 2) * scale[2],
        ))
        # sequence[i] = map_coordinates(initial, image_coordinates, order=1,
        #                               mode="constant", cval=0.0, prefilter=False)
        sequence.append(map_coordinates(initial, image_coordinates, order=1,
                                        mode="constant", cval=0.0, prefilter=False))
    sequence = np.stack(sequence, axis=0)
    return sequence


def generate_shearing_hs(
    resolution: int, 
    frames: int,
    fov: float,
    spin: float,
    orbit_radius: float,
    sigma: float,
    mass_solar: float,
    duration_seconds: float
) -> np.ndarray:
    if resolution < 2 or frames < 2:
        raise ValueError("Use at least two grid points per axis and two time frames.")
    if any(param <= 0 for param in (fov, sigma, mass_solar, duration_seconds)):
        raise ValueError("Field of view, width, mass, duration, and fps must be positive.")
    if not 0 < spin < 1:
        raise ValueError("This tutorial implements positive spin below 1.")
    # axis = np.linspace(-fov / 2, fov / 2,
    #                 resolution)
    axis = (np.arange(resolution, dtype=np.float32) + 0.5) * (fov / resolution) - fov / 2
    grid = np.meshgrid(axis, axis, axis, indexing="ij")
    _a = spin
    _z1 = 1 + np.cbrt(1 - _a**2) * (np.cbrt(1 + _a) + np.cbrt(1 - _a))
    _z2 = np.sqrt(3 * _a**2 + _z1**2)
    isco_radius = 3 + _z2 - np.sqrt((3 - _z1) * (3 + _z1 + 2 * _z2))
    if orbit_radius < isco_radius:
        raise ValueError("Use a hotspot center outside ISCO.")
    initial_grid = np.meshgrid(np.linspace(-fov / 2, fov / 2, resolution + 1), np.linspace(-fov / 2, fov / 2, resolution + 1), np.linspace(-fov / 2, fov / 2, resolution + 1), indexing="ij")
    initial_emission = np.exp(-0.5 * ((initial_grid[0] - orbit_radius) ** 2 + initial_grid[1] ** 2 + initial_grid[2] ** 2) / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2) ** (3 / 2)
    gravitational_time_seconds = mass_solar * 1.3271244e20 / 299792458.0**3
    time_seconds = np.linspace(0, duration_seconds, frames)
    # time_minutes = time_seconds / 60
    times_M = time_seconds / gravitational_time_seconds
    generated_emission = generate_sequence(
        initial_emission,
        grid,
        spin,
        times_M,
        fov
    )
    return generated_emission
