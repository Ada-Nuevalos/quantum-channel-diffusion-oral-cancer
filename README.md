# A diffusion model based on quantum-channel corruption: Application to oral cancer images

Research code for **“A diffusion model based on quantum-channel corruption: Application to oral cancer images”** by Ada Nuévalos-Gadea, Yolanda Vives-Gilabert, José V. Bagán, and José D. Martín-Guerrero.

Whereas standard diffusion models typically rely on additive Gaussian noise for mathematical convenience, this work investigates whether quantum noise can serve as a physically motivated corruption mechanism for generative synthesis. A depolarizing quantum channel is used to corrupt image data: pixel intensities are encoded as quantum states, and stochastic channel measurements produce corrupted samples that a U-Net learns to reconstruct. The approach is applied to oral-cancer image generation through pretraining on general intraoral images and fine-tuning on clinical images, and is compared with a classical denoising diffusion probabilistic model (DDPM) using FID, KID, and CMMD.

## Repository structure

- [`classical_model/`](./classical_model/): scripts for the classical Gaussian-noise diffusion baseline.
  - [`pretraining/`](./classical_model/pretraining/): pretraining, sample generation, and evaluation on general intraoral images.
    - [`01_train_pretraining.py`](./classical_model/pretraining/01_train_pretraining.py)
    - [`02_generate_samples.ipynb`](./classical_model/pretraining/02_generate_samples.ipynb)
    - [`03_evaluate.py`](./classical_model/pretraining/03_evaluate.py)
  - [`fine_tuning/`](./classical_model/fine_tuning/): fine-tuning, sample generation, and evaluation on the oral-cancer dataset.
    - [`01_train_finetuning.py`](./classical_model/fine_tuning/01_train_finetuning.py)
    - [`02_generate_samples.ipynb`](./classical_model/fine_tuning/02_generate_samples.ipynb)
    - [`03_evaluate.py`](./classical_model/fine_tuning/03_evaluate.py)
- [`quantum_inspired_model/`](./quantum_inspired_model/): scripts for the diffusion model using depolarizing-channel corruption.
  - [`pretraining/`](./quantum_inspired_model/pretraining/): pretraining, sample generation, and evaluation on general intraoral images.
    - [`01_train_pretraining.py`](./quantum_inspired_model/pretraining/01_train_pretraining.py)
    - [`02_generate_samples.ipynb`](./quantum_inspired_model/pretraining/02_generate_samples.ipynb)
    - [`03_evaluate.py`](./quantum_inspired_model/pretraining/03_evaluate.py)
  - [`fine_tuning/`](./quantum_inspired_model/fine_tuning/): fine-tuning, sample generation, and evaluation on the oral-cancer dataset.
    - [`01_train_finetuning.py`](./quantum_inspired_model/fine_tuning/01_train_finetuning.py)
    - [`02_generate_samples.ipynb`](./quantum_inspired_model/fine_tuning/02_generate_samples.ipynb)
    - [`03_evaluate.py`](./quantum_inspired_model/fine_tuning/03_evaluate.py)
- [`src/`](./src/): shared implementations for diffusion processes, image generation, data handling, and evaluation metrics.
  - [`depolarizing_diffusion.py`](./src/depolarizing_diffusion.py)
  - [`diffusion_utils.py`](./src/diffusion_utils.py)
  - [`classical_generation.py`](./src/classical_generation.py)
  - [`quantum_generation.py`](./src/quantum_generation.py)
  - [`metrics.py`](./src/metrics.py)
- [`figures/`](./figures/): scripts for plotting training losses and evaluation metrics.
  - [`plot_training_losses.py`](./figures/plot_training_losses.py)
  - [`plot_evaluation_metrics.py`](./figures/plot_evaluation_metrics.py)

## Data

Datasets and trained checkpoints are not included. Place the general intraoral dataset under `data/intraoral_general_dataset/`, with `train/images/`, `valid/images/` and `test/images/`. Place the clinical data under `data/oral_cancer_splits/` and provide the required split paths to each fine-tuning or evaluation script. See the script's `--help` option for details.

The paper describes the clinical dataset, patient-level partitions, and experimental settings. 

## Installation

Create and activate a virtual environment, then install the packages in [`requirements.txt`](./requirements.txt):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Running experiments

Run scripts from their experiment directories. For example:

```powershell
cd classical_model/pretraining
python 01_train_pretraining.py --help
```

The workflow is pretraining, fine-tuning from a pretrained checkpoint, then image generation and evaluation. Configure dataset, checkpoint, and output paths with the options provided by each script before running an experiment.

