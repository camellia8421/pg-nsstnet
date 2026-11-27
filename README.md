# PG-NSSTNet

**Polarization-Guided Multiscale Subband Learning for P- and S-Wavefield Separation in Multicomponent VSP Data**

This repository contains the implementation of **PG-NSSTNet**, a polarization-guided framework for P- and S-wavefield separation in multicomponent vertical seismic profiling (VSP) data.

PG-NSSTNet combines covariance-derived local particle-motion attributes with multiscale directional representations obtained using the nonsubsampled shearlet transform (NSST). The polarization-related attributes guide feature modulation and spatial direction attention, while three independent scale-specific residual dilated convolutional neural network (CNN) branches learn scale- and direction-dependent subband features. The predicted P- and S-wavefield coefficients are reconstructed using NSST synthesis.

## 1. Repository Structure

```text
PG-NSSTNet/
├── baselines/
│   ├── fcn/
│   │   ├── train.py
│   │   ├── test_field.py
│   │   └── test_synthetic_noise_robustness.py
│   ├── local_polarization/
│   │   ├── test_field.py
│   │   └── test_synthetic_noise_robustness.py
│   └── unet/
│       ├── train.py
│       ├── test_field.py
│       └── test_synthetic_noise_robustness.py
├── data_utils/
│   ├── field_data_process_2.py
│   ├── field_data_process_shift_1.py
│   ├── precompute_cpp_nsst.py
│   └── synthetic_data_process.py
├── proposed_method/
│   ├── train.py
│   ├── test_field.py
│   └── test_synthetic_noise_robustness.py
└── README.md
```

### Main Directories and Scripts

- `proposed_method/`: Training and evaluation scripts for the proposed PG-NSSTNet.
- `baselines/fcn/`: Training and evaluation scripts for the fully convolutional network (FCN) baseline.
- `baselines/unet/`: Training and evaluation scripts for the U-Net baseline.
- `baselines/local_polarization/`: Field-data and synthetic-noise evaluation scripts for the local-polarization baseline.

**Data preprocessing scripts:**

- `data_utils/synthetic_data_process.py`: First step of synthetic VSP data preprocessing, including time-depth alignment and data preparation.
- `data_utils/precompute_cpp_nsst.py`: Second step of synthetic VSP data preprocessing, performing C++ NSST decomposition and generating subband coefficient caches.
- `data_utils/field_data_process_shift_1.py`: First step of field VSP data preprocessing, extracting and aligning data from SEG-Y files.
- `data_utils/field_data_process_2.py`: Second step of field VSP data preprocessing, generating the final preprocessed field data.

The `data/`, `cache/`, and `runs/` directories are created locally to store datasets, precomputed coefficients, and experimental results. They are not included in this repository.

## 2. Prerequisite: Build the C++ NSST Implementation

This project relies on the external C++ implementation of the Non-Subsampled Shearlet Transform (NSST):

- [Non-Subsampled Shearlet Transform (NSST)](https://github.com/fbasatemur/Non-Subsampled_Shearlet_Transform)

Clone the repository alongside PG-NSSTNet and follow the build instructions provided in its README to compile the NSST implementation for your operating system (Linux or Windows).

The recommended workspace layout is:

```text
workspace/
├── PG-NSSTNet/
└── Non-Subsampled_Shearlet_Transform/
```

The forward-transform executable (`NSST`) is required for NSST coefficient precomputation and model inference. The inverse-transform executable (`NSST_SparseInverse`) is required to reconstruct predicted subband coefficients into time-depth domain wavefields.

After compilation, configure the paths to the generated executables in the corresponding scripts or provide them through command-line arguments. For the directory layout above, the Linux executable paths, relative to the PG-NSSTNet project root, are typically:

```text
../Non-Subsampled_Shearlet_Transform/build/NSST
../Non-Subsampled_Shearlet_Transform/build/NSST_SparseInverse
```

The actual executable paths may vary depending on the operating system and CMake build configuration.

## 3. Python Environment

Create and activate a Python environment suitable for your system, then install the dependencies required by the training, evaluation, and preprocessing scripts.

The required packages include NumPy, PyTorch, Matplotlib, OpenCV, SciPy, tqdm, and segyio, depending on the scripts being executed.

Select a PyTorch build compatible with your CPU/GPU configuration and CUDA environment.

For reproducibility, record the Python, PyTorch, CUDA, and other package versions used for the reported experiments.

## 4. Data Preparation

The datasets are not included in this repository. Please download the synthetic and field VSP datasets from their respective sources before running the preprocessing scripts.

### 4.1. Synthetic VSP Dataset

The synthetic VSP datasets are available from the project webpage:

- **Download source:** [Wei et al. – Synthetic VSP Dataset](https://weiyw16.github.io/en/)

Download the required synthetic datasets and organize the raw data according to the directory structure expected by the preprocessing scripts.

**Synthetic data preprocessing (execute in the following order):**

```bash
# Step 1: Preprocess the raw synthetic VSP data
python data_utils/synthetic_data_process.py

# Step 2: Compute and cache NSST subband coefficients
python data_utils/precompute_cpp_nsst.py \
    --root ./data/train_model_432_preprocessed_512x64 \
    --cache-dir ./cache/cache_432 \
    --nsst-exe ../Non-Subsampled_Shearlet_Transform/build/NSST
```

The second command illustrates the preprocessing configuration for Model 432. Adjust the input and output paths according to the dataset being processed and the actual output directory generated in Step 1.

### 4.2. Field VSP Dataset

The field VSP data are publicly available through the U.S. Department of Energy's Energy Data eXchange (EDX):

- **Dataset:** [Illinois State Geological Survey (ISGS) – CarbonSAFE Illinois, Macon County Seismic Data (2D)](https://edx.netl.doe.gov/dataset/illinois-state-geological-survey-isgs-carbonsafe-illinois-macon-county-seismic-data-2d)

Download the required field seismic data and organize the files according to the directory structure expected by the preprocessing scripts.

**Field data preprocessing (execute in the following order):**

```bash
# Step 1: Extract and align field VSP data from SEG-Y files
python data_utils/field_data_process_shift_1.py

# Step 2: Preprocess the extracted field VSP data
python data_utils/field_data_process_2.py
```

### 4.3. Configuration Notes

Before running the preprocessing scripts, configure the input data paths and output directories according to your local dataset organization. Also ensure that the C++ NSST executable path is correctly specified where required.

Execute the two steps within each preprocessing workflow in the specified order. The resulting preprocessed data and NSST coefficient caches are used for subsequent model training, evaluation, and field-data inference.

The commands above assume that they are executed from the PG-NSSTNet project root directory. Relative paths should be adjusted accordingly if a different working directory is used.

**Note:** The datasets are not distributed with this repository. Users must obtain them from the original sources and prepare the data locally before running the experiments.

## 5. Training and Evaluation

The following scripts are the main entry points for model training and evaluation. Before running them, configure the required data paths, output directories, and experimental settings. Depending on the script, these parameters can be specified through default configurations or command-line arguments.

### 5.1. PG-NSSTNet

```bash
# Training
python proposed_method/train.py

# Synthetic noise-robustness evaluation
python proposed_method/test_synthetic_noise_robustness.py

# Field-data evaluation
python proposed_method/test_field.py
```

### 5.2. FCN Baseline

```bash
# Training
python baselines/fcn/train.py

# Synthetic noise-robustness evaluation
python baselines/fcn/test_synthetic_noise_robustness.py

# Field-data evaluation
python baselines/fcn/test_field.py
```

### 5.3. U-Net Baseline

```bash
# Training
python baselines/unet/train.py

# Synthetic noise-robustness evaluation
python baselines/unet/test_synthetic_noise_robustness.py

# Field-data evaluation
python baselines/unet/test_field.py
```

### 5.4. Local-Polarization Baseline

```bash
# Synthetic noise-robustness evaluation
python baselines/local_polarization/test_synthetic_noise_robustness.py

# Field-data evaluation
python baselines/local_polarization/test_field.py
```

## 6. Reproducibility Notes

- Use consistent data splits and preprocessing settings when comparing PG-NSSTNet with the baseline methods.
- Use identical noise-generation settings and random seeds when reproducing the synthetic noise-robustness experiments.
- Record the NSST source revision, compiler, CMake version, Python/PyTorch versions, and CUDA version used for each experiment.
- Avoid committing raw seismic datasets, large intermediate coefficient arrays, model checkpoints, or machine-specific absolute paths unless redistribution is permitted and these files are required for the release.

## 7. Third-Party Software

This project uses the external C++ NSST implementation maintained by [fbasatemur](https://github.com/fbasatemur/Non-Subsampled_Shearlet_Transform). The upstream repository is distributed under the MIT License.

If source files from the upstream NSST implementation are copied or redistributed with this project, retain the original copyright and license notices and comply with the applicable license terms.