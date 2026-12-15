import json
from typing import Any
import numpy as np
import jax
import jax.numpy as jnp
from typing import Optional


def read_json(path: str) -> dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def write_json(path: str, data: dict[str, Any]) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=4)


def normalize(method: str, fields: jax.Array, known_norm: Optional[dict[str, float]] = None) -> tuple[jax.Array, dict]:
    eps = 1e-9
    if method == "L1":
        if known_norm is not None:
            norm_l1 = known_norm["norm_l1"]
            norm_l1 = jnp.array(norm_l1, dtype=jnp.float32)
        else:
            norm_l1 = jnp.mean(jnp.abs(fields))
        return fields / (norm_l1 + eps), {"norm_l1": jax.device_get(norm_l1).item()}
    if method == "L2":
        if known_norm is not None:
            norm_l2 = known_norm["norm_l2"]
            norm_l2 = jnp.array(norm_l2, dtype=jnp.float32)
        else:
            norm_l2 = jnp.sqrt(jnp.mean(fields ** 2))
        return fields / (norm_l2 + eps), {"norm_l2": jax.device_get(norm_l2).item()}
    if method == "Max":
        if known_norm is not None:
            norm_max = known_norm["norm_max"]
            norm_max = jnp.array(norm_max, dtype=jnp.float32)
        else:
            norm_max = jnp.max(jnp.abs(fields))
        return fields / (norm_max + eps), {"norm_max": jax.device_get(norm_max).item()}
    if method == "MinMax":
        if known_norm is not None:
            norm_min = known_norm["norm_min"]
            norm_max = known_norm["norm_max"]
            norm_min = jnp.array(norm_min, dtype=jnp.float32)
            norm_max = jnp.array(norm_max, dtype=jnp.float32)
        else:
            norm_min = jnp.min(fields)
            norm_max = jnp.max(fields)
        return (fields - norm_min) / (norm_max - norm_min + eps), {"norm_min": jax.device_get(norm_min).item(), "norm_max": jax.device_get(norm_max).item()}
    return fields, {}


def denormalize(norm_info: dict, fields: jax.Array) -> jax.Array:
    if norm_info["method"] == "L1":
        return fields * norm_info["norm_l1"]
    if norm_info["method"] == "L2":
        return fields * norm_info["norm_l2"]
    if norm_info["method"] == "Max":
        return fields * norm_info["norm_max"]
    if norm_info["method"] == "MinMax":
        return fields * (norm_info["norm_max"] - norm_info["norm_min"]) + norm_info["norm_min"]
    return fields


def spherical_to_cartesian(r: float, theta: float, phi: float) -> jax.Array:
    return r * jnp.array(
        [jnp.sin(theta) * jnp.cos(phi),
         jnp.sin(theta) * jnp.sin(phi),
         jnp.cos(theta)]
    )


def cartesian_to_spherical(*args) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Inverse of `spherical_to_cartesian`.

    Uses the convention:
      x = r sin(theta) cos(phi)
      y = r sin(theta) sin(phi)
      z = r cos(theta)

    Args can be either:
    - `(x, y, z)`
    - a single array `coords` with last dimension 3.

    Returns:
      (r, theta, phi)
    """

    if len(args) == 1:
        coords = jnp.asarray(args[0])
        if coords.shape[-1] != 3:
            raise ValueError(f"Expected coords.shape[-1] == 3, got {coords.shape}.")
        x, y, z = coords[..., 0], coords[..., 1], coords[..., 2]
    elif len(args) == 3:
        x, y, z = (jnp.asarray(args[0]), jnp.asarray(args[1]), jnp.asarray(args[2]))
    else:
        raise TypeError("cartesian_to_spherical expects (coords,) or (x, y, z).")

    r = jnp.sqrt(x * x + y * y + z * z)
    rho = jnp.sqrt(x * x + y * y)

    # Avoid arccos; atan2 is numerically stable and backend-friendly.
    theta = jnp.arctan2(rho, z)
    phi = jnp.arctan2(y, x)
    return r, theta, phi


@jax.jit
def psnr(gt_fields: jax.Array, recon_fields: jax.Array, data_range: float = 1.0):
    mse = jnp.mean((gt_fields - recon_fields) ** 2)
    return 10.0 * jnp.log10(data_range ** 2 / mse)


def deg_to_rad(deg: float) -> float:
    return deg * (np.pi / 180)


def rad_to_deg(rad: float) -> float:
    return rad * (180 / np.pi)


def to_builtin(obj):
    if isinstance(obj, dict):
        return {
            key: to_builtin(value)
            for key, value in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [to_builtin(value) for value in obj]

    return obj
