import ipyvolume as ipv
import ipywidgets as widgets
from IPython.display import Image, display, clear_output
import traceback
import threading
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import jax
import jax.numpy as jnp
import equinox as eqx
import numpy as np
import matplotlib.pyplot as plt
from direct3D.neuraldmd import NeuralDMD
from direct3D.configs import hyperparameters, render_settings, full_case_names, use_wandb, case_names, data_parameters, sparsities
from direct3D.utils import psnr, normalize, deg_to_rad
from direct3D.visualization import NeuralDMDIPVolumeVisualizer
from pathlib import Path


data_dir = "direct3D/data"
training_dir = "direct3D/training_local"
if use_wandb:
    training_dir = "direct3D/training_wandb"
result_dir = "direct3D/results"

# _STATIC_SERVER = None
# _STATIC_SERVER_PORT = None


# def _ensure_static_server(root: Path) -> int:
#     """Serve workspace files over localhost for VS Code notebook iframes.

#     VS Code notebook outputs don't reliably support iframing local filesystem paths,
#     and inlining multi-megabyte HTML via data: URLs is also fragile.
#     """
#     global _STATIC_SERVER, _STATIC_SERVER_PORT
#     if _STATIC_SERVER is not None:
#         return _STATIC_SERVER_PORT

#     handler = lambda *args, **kwargs: SimpleHTTPRequestHandler(*args, directory=str(root), **kwargs)
#     httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
#     port = httpd.server_address[1]

#     t = threading.Thread(target=httpd.serve_forever, daemon=True)
#     t.start()

#     _STATIC_SERVER = httpd
#     _STATIC_SERVER_PORT = port
#     return port


def titled_widget(widget: widgets.Box, title: str):
    heading = widgets.HTML(
        value=f"""
        <div style="
            font-size: 16px;
            font-weight: 600;
            text-align: center;
            margin-bottom: 8px;
        ">
            {title}
        </div>
        """
    )

    return widgets.VBox(
        [heading, widget],
        layout=widgets.Layout(
            align_items="center",
            padding="10px"
        )
    )


# def html_widget(path: str, width: int = 600, height: int = 500):
#     p = Path(path)
#     if p.exists() and p.is_file():
#         # Serve via localhost so VS Code's webview can load it.
#         root = Path(__file__).resolve().parent
#         port = _ensure_static_server(root)
#         rel = p.resolve().relative_to(root)
#         rel_url = urllib.parse.quote(str(rel).replace("\\", "/"))
#         src = f"http://127.0.0.1:{port}/{rel_url}"
#     else:
#         src = path
#     return widgets.HTML(
#         value=f"""
#         <iframe
#             src="{src}"
#             width="{width}px"
#             height="{height}px"
#             frameborder="0"
#             style="border: none;">
#         </iframe>
#         """
#     )


class ResultAnalyzer:

    def __init__(self, case_num: int, sparsity_num: int):
        self.case_num = case_num
        self.sparsity_num = sparsity_num
        self._model = None
        self._omega = None
        self._ipv_visualizer = None
        self._num_significant_modes = 0
        self._mode_significant = None
        self._sorted_mode_idx = None
        self._recon_mse = None
        self._psnr = None

    def _build_model_and_visualizer(self) -> None:
        hyperparameter = hyperparameters[(self.case_num, self.sparsity_num)]
        full_case_name = full_case_names[(self.case_num, self.sparsity_num)]
        render_setting = render_settings[self.case_num]
        self._model = NeuralDMD(
            hyperparameter["rank"],
            jax.random.PRNGKey(hyperparameter["random_seed"]),
            hidden_size=hyperparameter["hidden_size"],
            hidden_layers=hyperparameter["hidden_layers"],
            num_frequencies=hyperparameter["num_frequencies"],
            temporal_latent_dim=hyperparameter["temporal_latent_dim"],
            temporal_hidden=hyperparameter["temporal_hidden"],
            temporal_hidden_layers=hyperparameter["temporal_hidden_layers"],
            use_b=hyperparameter["use_b"]
        )
        self._model = eqx.tree_deserialise_leaves(f"{training_dir}/{full_case_name}/best_model.eqx", self._model)
        alpha, theta = self._model.temporal_omega()
        self._omega = alpha + 1j * theta
        exp_eigen = jnp.exp(self._omega)
        self._mode_significant = jnp.abs(exp_eigen) >= 0.99
        self._sorted_mode_idx = jnp.argsort(theta)
        sorted_significant_mode_idx = self._sorted_mode_idx[self._mode_significant]
        sorted_insignificant_mode_idx = self._sorted_mode_idx[~self._mode_significant]
        self._sorted_mode_idx = jnp.concat([sorted_significant_mode_idx, sorted_insignificant_mode_idx])
        self._sorted_mode_idx = jnp.concat([jnp.array([0], dtype=jnp.int32), self._sorted_mode_idx + 1])
        self._num_significant_modes = int(jax.device_get(jnp.sum(self._mode_significant)))
        self._ipv_visualizer = NeuralDMDIPVolumeVisualizer(
            self._model,
            hyperparameter["time_scale"],
            render_setting["res_ipv"],
            render_setting["color_map_ipv"]
        )
        self._ipv_visualizer.set_rendering_params(
            deg_to_rad(90 - render_setting["view_lat"]),
            deg_to_rad(render_setting["view_long"]),
            render_setting["camera_r_ipv"]
        )

    # def create_widget_real(self, sorted_mode_idx: int, time: float) -> widgets.Box:
    #     if self._model is None:
    #         self._build_model_and_visualizer()
    #     mode_idx = int(jax.device_get(self._sorted_mode_idx[sorted_mode_idx]))
    #     widget = self._ipv_visualizer.create_widget_real(mode_idx, time)
    #     return widget

    # def create_widget_imag(self, sorted_mode_idx: int, time: float) -> widgets.Box:
    #     if self._model is None:
    #         self._build_model_and_visualizer()
    #     mode_idx = int(jax.device_get(self._sorted_mode_idx[sorted_mode_idx]))
    #     widget = self._ipv_visualizer.create_widget_imag(mode_idx, time)
    #     return widget

    def gt_and_recon(self) -> widgets.HBox:
        if self._model is None:
            self._build_model_and_visualizer()
        # ground_truth = widgets.Output()
        # reconstruction = widgets.Output()
        # with ground_truth:
        #     display(Image(f"{data_dir}/{case_names[self._case_num]}/ground_truth.gif", format="gif", width=256))
        # with reconstruction:
        #     display(Image(f"{result_dir}/{full_case_names[(self._case_num, self._sparsity_num)]}/reconstruction.gif", format="gif", width=256))
        ground_truth = widgets.Image(
            value=Path(f"{data_dir}/{case_names[self.case_num]}/ground_truth.gif").read_bytes(),
            format="gif",
            layout=widgets.Layout(width="256px"),
        )
        reconstruction = widgets.Image(
            value=Path(f"{result_dir}/{full_case_names[(self.case_num, self.sparsity_num)]}/reconstruction.gif").read_bytes(),
            format="gif",
            layout=widgets.Layout(width="256px"),
        )
        return widgets.HBox(
            [titled_widget(ground_truth, "ground truth"), titled_widget(reconstruction, "reconstruction")]
        )

    def dynamic_modes(self) -> widgets.Widget:
        if self._model is None:
            self._build_model_and_visualizer()
        if self._num_significant_modes == 0:
            return widgets.HTML("<p>There's no significant dynamic mode</p>")
        else:
            modes_widget = []
            full_case_name = full_case_names[self.case_num, self.sparsity_num]
            for i in range(1, self._num_significant_modes + 1):
                # mode_real = widgets.Output()
                # mode_imag = widgets.Output()
                # with mode_real:
                #     display(Image(f"{result_dir}/{full_case_name}/sorted_mode_{i}_real.gif", format="gif", width=256))
                # with mode_imag:
                #     display(Image(f"{result_dir}/{full_case_name}/sorted_mode_{i}_imag.gif", format="gif", width=256))
                mode_real = widgets.Image(
                    value=Path(f"{result_dir}/{full_case_name}/sorted_mode_{i}_real.gif").read_bytes(),
                    format="gif",
                    layout=widgets.Layout(width="256px"),
                )
                mode_imag = widgets.Image(
                    value=Path(f"{result_dir}/{full_case_name}/sorted_mode_{i}_imag.gif").read_bytes(),
                    format="gif",
                    layout=widgets.Layout(width="256px"),
                )
                modes_widget.append(widgets.HBox(
                    [titled_widget(mode_real, f"sorted mode {i} real part"),
                     titled_widget(mode_imag, f"sorted mode {i} imaginary part")]
                    )
                )
            return widgets.VBox(modes_widget)

    def report_num_significant_modes(self, out="html") -> int | widgets.Widget:
        if self._model is None:
            self._build_model_and_visualizer()
        if out == "html":
            return widgets.HTML(f"<p>Number of significant modes: {self._num_significant_modes}</p>")
        else:
            return self._num_significant_modes

    def ipv_modes(self, idx_start: int, modes: int) -> widgets.Widget:
        if self._model is None:
            self._build_model_and_visualizer()
        if idx_start > self._num_significant_modes:
            return widgets.HTML("<p>There's no more significant dynamic mode</p>")
        else:
            modes_widget = []
            full_case_name = full_case_names[(self.case_num, self.sparsity_num)]
            for i in range(idx_start, min(idx_start + modes, self._num_significant_modes + 1)):
                volume_real_data = np.load(f"{result_dir}/{full_case_name}/sorted_mode_{i}_t_0_real.npy")
                volume_imag_data = np.load(f"{result_dir}/{full_case_name}/sorted_mode_{i}_t_0_imag.npy")
                mode_real = self._ipv_visualizer.create_widget(volume_real_data)
                mode_imag = self._ipv_visualizer.create_widget(volume_imag_data)
                modes_widget.append(titled_widget(mode_real, f"sorted mode {i} real part"))
                modes_widget.append(titled_widget(mode_imag, f"sorted mode {i} imaginary part"))
            return widgets.VBox(modes_widget)

    def create_widgets(self, sorted_mode_idx: int, time: float) -> widgets.HBox:
        volume_widgets = []
        if self._model is None:
            self._build_model_and_visualizer()
        mode_idx = int(jax.device_get(self._sorted_mode_idx[sorted_mode_idx]))
        volume_real = self._ipv_visualizer.create_widget_real(mode_idx, time)
        if sorted_mode_idx == 0:
            volume_widgets.append(titled_widget(volume_real, "DC mode"))
        else:
            volume_widgets.append(titled_widget(volume_real, f"sorted mode {sorted_mode_idx} real part"))
            volume_imag = self._ipv_visualizer.create_widget_imag(mode_idx, time)
            volume_widgets.append(titled_widget(volume_imag, f"sorted mode {sorted_mode_idx} imaginary part"))
        widget = widgets.VBox(volume_widgets)
        return widget

    def report_mse_psnr(self, out="html") -> dict | widgets.Widget:
        if self._model is None:
            self._build_model_and_visualizer()
        if (self._psnr is None) or (self._mse is None):
            hyperparameter = hyperparameters[(self.case_num, self.sparsity_num)]
            data_parameter = data_parameters[self.case_num]
            target = np.load(f"{data_dir}/{case_names[self.case_num]}/emission_data.npy")
            target = jnp.array(target, dtype=jnp.float32)
            target = target.reshape(data_parameter["frames"], -1)
            target, _ = normalize(hyperparameter["norm_method"], target)
            coords_x, coords_y, coords_z = jnp.meshgrid(
                (jnp.arange(data_parameter["resolution"], dtype=jnp.float32) + 0.5) * (2.0 / data_parameter["resolution"]) - 1.0,
                (jnp.arange(data_parameter["resolution"], dtype=jnp.float32) + 0.5) * (2.0 / data_parameter["resolution"]) - 1.0,
                (jnp.arange(data_parameter["resolution"], dtype=jnp.float32) + 0.5) * (2.0 / data_parameter["resolution"]) - 1.0,
                indexing="ij"
            )
            coords = jnp.stack([coords_x, coords_y, coords_z], axis=-1)
            times = jnp.linspace(0, 1, data_parameter["frames"])
            coords = coords.reshape((-1, 3))
            n = data_parameter["resolution"] ** 3
            recon = []
            for idx in range(0, n, 16384):
                batch_w0, batch_w_half, _ = jax.vmap(self._model.spatial_forward)(coords[idx:idx + 16384])
                coefs = jnp.exp(self._omega[:, None] * times * hyperparameter["time_scale"])
                if self._model.use_b:
                    b0, b_half = self._model.temporal_b()
                    batch_recon = b0 * batch_w0 + 2 * jnp.real(jnp.einsum("br, rt, r -> bt", batch_w_half, coefs, b_half))
                else:
                    batch_recon = batch_w0 + 2 * jnp.real(jnp.einsum("br, rt -> bt", batch_w_half, coefs))
                batch_recon = batch_recon.T
                recon.append(batch_recon)
            recon = jnp.concat(recon, axis=1)
            self._mse = jnp.mean((recon - target) ** 2)
            self._psnr = psnr(target, recon)
            self._mse = float(jax.device_get(self._mse))
            self._psnr = float(jax.device_get(self._psnr))
        if out == "html":
            return widgets.HTML(f"<p>MSE: {self._mse:.4e}; PSNR: {self._psnr:.4e}</p>")
        else:
            return { "MSE": self._mse, "PSNR": self._psnr }

    def plots(self) -> widgets.HBox:
        plots_widget = []
        full_case_name = full_case_names[(self.case_num, self.sparsity_num)]
        # training_loss_plot = widgets.Output()
        # with training_loss_plot:
        #     display(Image(f"{result_dir}/{full_case_name}/train_recon_loss.png", format="png", width=300))
        training_loss_plot = widgets.Image(
            value=Path(f"{result_dir}/{full_case_name}/train_recon_loss.png").read_bytes(), 
            format="png",
            layout=widgets.Layout(width="350px"))
        plots_widget.append(training_loss_plot)
        if self.sparsity_num > 0:
            # eval_loss_plot = widgets.Output()
            # with eval_loss_plot:
            #     display(Image(f"{result_dir}/{full_case_name}/eval_recon_loss.png", format="png", width=300))
            eval_loss_plot = widgets.Image(
                value=Path(f"{result_dir}/{full_case_name}/eval_recon_loss.png").read_bytes(), 
                format="png",
                layout=widgets.Layout(width="350px"))
            plots_widget.append(eval_loss_plot)
        # exp_eigen_plot = widgets.Output()
        # with exp_eigen_plot:
        #     display(Image(f"{result_dir}/{full_case_name}/exp_eigen.png", format="png", width=300))
        exp_eigen_plot = widgets.Image(
            value=Path(f"{result_dir}/{full_case_name}/exp_eigen.png").read_bytes(), 
            format="png",
            layout=widgets.Layout(width="350px"))
        plots_widget.append(exp_eigen_plot)
        plots_widget = widgets.HBox(plots_widget)
        return plots_widget


def mode_explorer(result_analyzer: ResultAnalyzer) -> widgets.VBox:
    css = widgets.HTML(
        value="""
        <style>
        /* Make the slider track/handle more visible. */
        .jupyter-widgets .widget-slider .noUi-target {
            background: #e0e0e0;
            height: 10px;
        }
        .jupyter-widgets .widget-slider .noUi-connect {
            background: #1976d2;
        }
        .jupyter-widgets .widget-slider .noUi-handle {
            border: 2px solid #1976d2;
            box-shadow: none;
        }
        </style>
        """
    )
    case_num = result_analyzer.case_num
    sparsity_num = result_analyzer.sparsity_num
    time_slider = widgets.FloatSlider(
        value=0.50,
        min=0.0,
        max=1.0,
        step=0.01,
        description="",
        continuous_update=False,
        readout=True,
        readout_format=".2f",
        style={"handle_color": "#1976d2"},
        layout=widgets.Layout(width="520px")
    )
    num_modes = hyperparameters[(case_num, sparsity_num)]["rank"] // 2
    options = [("DC mode", 0)] + [(f"sorted mode {i}", i) for i in range(1, num_modes + 1)]
    mode_select = widgets.Dropdown(
        options=options,
        value=0,
        description="",
        layout=widgets.Layout(width="360px")
    )
    visualize_button = widgets.Button(
        description="Visualize",
        button_style="primary",
        icon="play"
    )
    output = widgets.Output(
        layout=widgets.Layout(
            width="100%",
            min_height="500px"
        )
    )
    def on_visualize_clicked(button):

        button.disabled = True
        button.description = "Rendering..."

        try:
            # Read the CURRENT widget values
            time = time_slider.value
            sorted_mode_idx = mode_select.value

            # Perform computation
            output_widget = result_analyzer.create_widgets(sorted_mode_idx, time)

            # Replace the previous output
            with output:
                clear_output(wait=True)
                display(output_widget)
        except Exception:
            with output:
                clear_output(wait=True)
                traceback.print_exc()
        finally:
            button.disabled = False
            button.description = "Visualize"
    visualize_button.on_click(on_visualize_clicked)

    time_control = widgets.VBox(
        [widgets.HTML("<b>Time (normalized)</b>"), time_slider],
        layout=widgets.Layout(min_width="540px")
    )
    mode_control = widgets.VBox(
        [widgets.HTML("<b>Select mode</b>"), mode_select],
        layout=widgets.Layout(min_width="380px")
    )

    controls = widgets.HBox(
        [time_control, mode_control, visualize_button],
        layout=widgets.Layout(
            width="100%",
            justify_content="space-between",
            align_items="flex-end",
            flex_flow="row wrap",
            gap="24px",
        ),
    )
    ui = widgets.VBox([css, controls, output])
    return ui


def plot_mse_psnr_trends(result_analyzers: list[ResultAnalyzer]) -> widgets.HBox:
    case_name = case_names[result_analyzers[0].case_num]
    sparsity_values = []
    psnr_values = []
    mse_values = []
    for result_analyzer in result_analyzers:
        sparsity_num = result_analyzer.sparsity_num
        sparsity_values.append(sparsities[sparsity_num] ** 2)
        mse_psnr_data = result_analyzer.report_mse_psnr(out="dict")
        psnr_values.append(mse_psnr_data["PSNR"])
        mse_values.append(mse_psnr_data["MSE"])

    # VS Code notebooks can sometimes show a stray inline matplotlib output even when we're
    # just trying to build an `ipywidgets.Image`. Avoid that by generating figures with
    # interactive mode disabled and serializing directly to PNG bytes.
    with plt.ioff():
        fig_psnr, ax_psnr = plt.subplots(figsize=(5, 4))
        ax_psnr.plot(sparsity_values, psnr_values)
        ax_psnr.set_xlabel("sparsity")
        ax_psnr.set_ylabel("PSNR")
        ax_psnr.set_title("PSNR over sparsity")
        buf_psnr = io.BytesIO()
        fig_psnr.savefig(buf_psnr, format="png", bbox_inches="tight")
        plt.close(fig_psnr)

        fig_mse, ax_mse = plt.subplots(figsize=(5, 4))
        ax_mse.plot(sparsity_values, mse_values)
        ax_mse.set_xlabel("sparsity")
        ax_mse.set_ylabel("MSE")
        ax_mse.set_title("reconstruction MSE over sparsity")
        buf_mse = io.BytesIO()
        fig_mse.savefig(buf_mse, format="png", bbox_inches="tight")
        plt.close(fig_mse)

    mse_widget = widgets.Image(
        value=buf_mse.getvalue(),
        format="png",
        layout=widgets.Layout(width="420px"),
    )
    psnr_widget = widgets.Image(
        value=buf_psnr.getvalue(),
        format="png",
        layout=widgets.Layout(width="420px"),
    )
    return widgets.HBox([mse_widget, psnr_widget])


# parameter_a = widgets.FloatSlider(
#     value=0.75,
#     min=0.0,
#     max=1.0,
#     step=0.05,
#     description="Parameter A:",
#     continuous_update=False,
#     style={"description_width": "initial"},
#     layout=widgets.Layout(width="350px")
# )

# parameter_b = widgets.Dropdown(
#     options=[
#         ("Model A", "model_a"),
#         ("Model B", "model_b"),
#         ("Model C", "model_c"),
#     ],
#     value="model_a",
#     description="Model:",
#     style={"description_width": "initial"},
#     layout=widgets.Layout(width="250px")
# )

# visualize_button = widgets.Button(
#     description="Visualize",
#     button_style="primary",
#     icon="play"
# )

# # ==========================================
# # 2. Define the output region
# # ==========================================

# output = widgets.Output(
#     layout=widgets.Layout(
#         width="100%",
#         min_height="500px"
#     )
# )

# # ==========================================
# # 3. Define your visualization functionality
# # ==========================================

# def generate_visualization(a, model):
#     """
#     Replace this with your actual computation.

#     Should return an ipyvolume Figure widget.
#     """

#     # Your computation here
#     # volume = compute_volume(a, model)

#     fig = ipv.figure(
#         width=800,
#         height=500
#     )

#     # Example:
#     # ipv.volshow(volume)

#     return fig


# # ==========================================
# # 4. Define the button callback
# # ==========================================

# def on_visualize_clicked(button):

#     button.disabled = True
#     button.description = "Rendering..."

#     try:
#         # Read the CURRENT widget values
#         a = parameter_a.value
#         model = parameter_b.value

#         # Perform computation
#         fig = generate_visualization(a, model)

#         # Replace the previous output
#         with output:
#             clear_output(wait=True)
#             display(fig)

#     except Exception:
#         with output:
#             clear_output(wait=True)
#             traceback.print_exc()

#     finally:
#         button.disabled = False
#         button.description = "Visualize"


# visualize_button.on_click(on_visualize_clicked)


# # ==========================================
# # 5. Assemble the UI
# # ==========================================

# controls = widgets.HBox([
#     parameter_a,
#     parameter_b,
#     visualize_button
# ])

# ui = widgets.VBox([
#     controls,
#     output
# ])

# display(ui)
