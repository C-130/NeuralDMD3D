This project implements NeuralDMD in 3 dimensions for modeling the structure of plasma emissions around distant black holes.

### Setting up the Environment and Dependencies
 - Clone the repo to the local machine
 - Create a conda environment with Python version 3.13, `conda create -n neuraldmd_env python=3.13`
 - Activate conda environment `conda activate neuraldmd_env`
 - Install dependencies using pip or conda, e.g. `pip install -r requirements.txt`
 - On macOS laptops with Apple Silicon hardware, it might be helpful to install and use `jax-mps` to accelerate JAX computation
 - The interactive notebooks rely on resources. To run interactive notebooks, download `data.zip` from [this Google Drive sharing link] (https://drive.google.com/file/d/13tq7gLyCPpcj-tYETL62B5mWlYUBOFAF/view?usp=drive_link), download `training_local.zip` from [this Google Drive sharing link] (https://drive.google.com/file/d/1onmElCowYECVcNaJZ5WjvnbF2nL6Y0xI/view?usp=drive_link), and download `results.zip` from [this Google Drive sharing link] (https://drive.google.com/file/d/1jN-fu-xumfUAbyU5gJ75X9QepGVX8405/view?usp=drive_link). Unzip each of them, and move the unzipped directories to `direct3D/data`, `direct3D/training_loca`, and `direct3D/results`, respectively.

### Project Structure
The project structure has data generation, training, and visualization scripts in the `direct3D` directory. The `tomography` directory is still empty now. The `config.py` file determines all relevant settings, including data generation settings, hyperparameters, rendering settings, and which cases to run and which operations should be performed for each case. The 3 Jupyter notebooks in the root directory are interactive reports of experiment results. These notebooks rely on precomputed data, pretrained models, and existing graphics.
