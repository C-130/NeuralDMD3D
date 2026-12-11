import jax
import jax.numpy as jnp
import numpy as np
from typing import Iterator
import math

class Dataloader:

    def __init__(
        self,
        coords: jax.Array,
        times: jax.Array,
        obs: jax.Array,
        spatial_batch_size: int,
        rand: bool,
        time_fraction: float = 1.0,
        seed: int = 42,
    ):
        """
        coords: (N_pts, 3)
        times: (T,)
        obs: (T, N_pts, 1)
        """
        self.coords = coords
        self.times = times
        self.obs = obs
        self.t = int(times.shape[0] * time_fraction)
        self.spatial_batch_size = spatial_batch_size
        self.num_batches = int(self.coords.shape[0] / spatial_batch_size)
        self.rng = np.random.default_rng(seed)
        self.rand = rand

    def __iter__(self) -> Iterator[tuple[jax.Array, jax.Array, jax.Array]]:
        n = self.coords.shape[0]
        t_total = self.times.shape[0]
        if self.rand:
            # Force int32 indices. Some accelerators/backends are fragile with int64
            # advanced indexing (can error or crash natively).
            coords_idx = jnp.asarray(
                self.rng.choice(
                    n,
                    size=(self.num_batches, self.spatial_batch_size),
                    replace=True,
                ),
                dtype=jnp.int32,
            )
            time_idx = jnp.asarray(
                self.rng.choice(
                    t_total,
                    size=(self.num_batches, self.t),
                    replace=True,
                ),
                dtype=jnp.int32,
            )
        else:
            coords_idx = jnp.arange(self.spatial_batch_size * self.num_batches, dtype=jnp.int32).reshape(self.num_batches, self.spatial_batch_size)
            time_idx = jnp.arange(t_total, dtype=jnp.int32)[None, :].repeat(self.num_batches, axis=0)
        for batch in range(self.num_batches):
            coords_batch = self.coords[coords_idx[batch]]
            times_batch = self.times[time_idx[batch]]
            obs_batch = self.obs[time_idx[batch].reshape(-1, 1), coords_idx[batch]]
            yield coords_batch, times_batch, obs_batch


class EvalLoader:
    def __init__(
            self,
            coords: jax.Array,
            times: jax.Array,
            obs: jax.Array,
            spatial_batch_size: int,
            time_fraction: float = 1.0
        ):
        """
        coords: (N_pts, 3)
        times: (T,)
        obs: (T, N_pts, 1)
        """
        self.coords = coords
        self.times = times
        self.obs = obs
        self.t = int(times.shape[0] * time_fraction)
        assert(self.t > 0)
        self.spatial_batch_size = spatial_batch_size
        self.spatial_batches = math.ceil(len(self.coords.shape[0]) / spatial_batch_size)
        self.temporal_batches = math.ceil(len(self.times) / self.t)


    def __iter__(self) -> Iterator[tuple[jax.Array, jax.Array, jax.Array]]:
        for temporal_idx in range(0, len(self.times), self.t):
            for spatial_idx in range(0, self.coords.shape[0], self.spatial_batch_size):
                coords_batch = self.coords[spatial_idx:spatial_idx + self.spatial_batch_size]
                times_batch = self.times[temporal_idx:temporal_idx + self.t]
                obs_batch = self.obs[temporal_idx:temporal_idx + self.t, spatial_idx:spatial_idx + self.spatial_batch_size]
                yield coords_batch, times_batch, obs_batch
