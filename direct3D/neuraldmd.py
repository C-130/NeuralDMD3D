import numpy as np
import math
import jax
import jax.numpy as jnp
import equinox as eqx
from typing import Optional

class SinusoidalEncoding(eqx.Module):

    frequencies: list[float] = eqx.field(static=True)
    dims: int = eqx.field(static=True)

    def __init__(self, dims: int = 3, num_frequencies: int = 10):
        self.dims = dims
        # Avoid NumPy scalar dtypes (e.g. np.float64) leaking into JIT.
        # Python floats follow JAX's default dtype rules (float32 unless x64 enabled).
        self.frequencies = [float((2 ** i) * math.pi) for i in range(num_frequencies)]

    def __call__(self, input_coords: jax.Array) -> jax.Array:
        enc = []
        for d in range(self.dims):
            enc.append(input_coords[d])
            for f in self.frequencies:
                enc.append(jnp.sin(f * input_coords[d]))
                enc.append(jnp.cos(f * input_coords[d]))
        return jnp.stack(enc)


class Silu(eqx.Module):
    def __call__(self, x, *, key=None):
        return jax.nn.silu(x)


class Tanh(eqx.Module):
    def __call__(self, x, *, key=None):
        return jax.nn.tanh(x)


class ReLU(eqx.Module):
    def __call__(self, x, *, key=None):
        return jax.nn.relu(x)


class TemporalOmegaMLP(eqx.Module):

    latent: jax.Array
    mlp: eqx.nn.Sequential
    r_half: int = eqx.field(static=True)

    def __init__(self,
                 r_half: int,
                 key: jax.Array,
                 latent_dim: int = 16,
                 hidden_size: int = 64,
                 hidden_layers: int = 2):
        self.r_half = r_half
        k = jax.random.split(key, hidden_layers + 2)
        self.latent = jax.random.normal(k[0], (latent_dim,))
        seq = []
        input_dim = latent_dim
        for i in range(hidden_layers):
            seq.append(eqx.nn.Linear(input_dim, hidden_size, key=k[i + 1]))
            seq.append(ReLU())
            input_dim = hidden_size
        seq.append(eqx.nn.Linear(input_dim, 2 * r_half, key = k[-1]))
        self.mlp = eqx.nn.Sequential(seq)

    def __call__(self):
        output = self.mlp(self.latent)
        raw_alphas = output[0:self.r_half]
        raw_thetas = output[self.r_half:2 * self.r_half]
        alphas = -2 * jax.nn.sigmoid(raw_alphas)
        thetas = jax.nn.sigmoid(raw_thetas)
        return alphas, thetas


class TemporalBMLP(eqx.Module):

    latent: jax.Array
    mlp: eqx.nn.Sequential
    r_half: int = eqx.field(static=True)

    def __init__(self,
                 r_half: int,
                 key: int,
                 latent_dim: int = 16,
                 hidden_size: int = 64,
                 hidden_layers: int = 2):
        self.r_half = r_half
        k = jax.random.split(key, hidden_layers + 2)
        self.latent = jax.random.normal(k[0], (latent_dim,))
        seq = []
        input_dim = latent_dim
        for i in range(hidden_layers):
            seq.append(eqx.nn.Linear(input_dim, hidden_size, key=k[i + 1]))
            seq.append(ReLU())
            input_dim = hidden_size
        seq.append(eqx.nn.Linear(input_dim, 1 + 2 * r_half, key=k[-1]))
        self.mlp = eqx.nn.Sequential(seq)

    def __call__(self):
        output = self.mlp(self.latent)
        b0 = output[0:1]
        raw = output[1:].reshape(self.r_half, 2)
        b_half = raw[:, 0] + 1j * raw[:, 1]
        return b0, b_half


class NeuralDMD(eqx.Module):

    mlp: eqx.nn.Sequential
    encoding: eqx.Module = eqx.field(static=True)
    temporal_omega: TemporalOmegaMLP
    temporal_b: Optional[TemporalBMLP]
    scale: jax.Array
    bias: jax.Array
    r_half: int = eqx.field(static=True)
    dims: int = eqx.field(static=True)
    use_b: bool = eqx.field(static=True)

    def __init__(self,
                 r: int,
                 key: jax.Array,
                 dims: int = 3,
                 hidden_size: int = 256,
                 hidden_layers: int = 4,
                 num_frequencies: int = 10,
                 temporal_latent_dim=32,
                 temporal_hidden=64,
                 temporal_hidden_layers=2,
                 use_b: bool = False):
        assert r % 2 == 0
        self.r_half = r // 2
        self.dims = dims
        self.use_b = use_b
        k = jax.random.split(key, hidden_layers + 3)
        self.scale = jnp.array(1.0)
        self.bias = jnp.array(1e-3)
        self.encoding = SinusoidalEncoding(dims=dims, num_frequencies=num_frequencies)
        seq = []
        input_dim = dims * (2 * num_frequencies + 1)
        for i in range(hidden_layers):
            seq.append(eqx.nn.Linear(input_dim, hidden_size, key=k[i]))
            seq.append(Silu())
            input_dim = hidden_size
        seq.append(eqx.nn.Linear(input_dim, 2 * self.r_half + 1, key=k[hidden_layers]))
        self.mlp = eqx.nn.Sequential(seq)
        self.temporal_omega = TemporalOmegaMLP(self.r_half,
                                               k[-2],
                                               latent_dim=temporal_latent_dim,
                                               hidden_size=temporal_hidden,
                                               hidden_layers=temporal_hidden_layers)
        if self.use_b:
            self.temporal_b = TemporalBMLP(self.r_half,
                                           k[-1],
                                           latent_dim=temporal_latent_dim,
                                           hidden_size=temporal_hidden,
                                           hidden_layers=temporal_hidden_layers)
        else:
            self.temporal_b = None

    def spatial_forward(self, input_coords: jax.Array) -> jax.Array:
        enc = self.encoding(input_coords)
        output = self.mlp(enc)
        w0 = output[0:1]
        real, imag = jnp.split(output[1:], 2)
        w_half = real + 1j * imag
        w = jnp.concatenate([w_half, w0, jnp.conj(w_half)])
        return w0, w_half, w

    def __call__(self, input_coords: jax.Array) -> jax.Array:
        w0, w_half, w = jax.vmap(self.spatial_forward)(input_coords)
        alpha, theta = self.temporal_omega()
        omega = alpha + 1j * theta
        if self.use_b:
            b0, b_half = self.temporal_b()
            b = jnp.concatenate([b_half, b0, jnp.conj(b_half)])
            return w0, w_half, w, omega, b
        else:
            return w0, w_half, w, omega
