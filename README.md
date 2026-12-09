# ECE1512 Project B — Image Restoration and Learned Image Compression

**Project:** ECE1512 Digital Image Processing and Applications — Project B  
**Repository:** (https://github.com/Kawakon/ECE1512-Project-B)

This repository contains two Jupyter-notebook experiments:

1. **JPEG image restoration:** train a residual CNN to reduce JPEG compression artifacts in decoded images.
2. **Learned image compression:** train a compact differentiable vector-quantization (VQ) autoencoder, encode latent vectors as discrete codebook indices, and evaluate reconstruction quality and actual compressed-file size.

The notebooks are intended to be run independently. The Python modules beside each notebook provide the data pipeline, model, training/evaluation functions, metrics, and codec implementation.

> **Implementation note:** The learned-compression notebook is an assignment-scale implementation inspired by RDVQ. It is not a full reproduction of every component of the CVPR 2026 RDVQ paper. In particular, this implementation uses a single-scale autoencoder, a small learned codebook, a learned categorical prior, and an MSE-based distortion objective.

---

## 1. Repository structure

```text
ECE1512_Student_Project/
├── README.md
├── requirements.txt
├── data_1um_bicubic/                 # Dataset directory (obtain separately; see Section 2)
│   ├── train/
│   ├── val/
│   └── test/
│
├── jpeg_restoration_notebook/
│   ├── JPEG_Restoration_Student.ipynb
│   ├── dataset.py                    # Image loading, crops, JPEG degradation
│   ├── model.py                      # Residual restoration CNN
│   ├── losses.py                     # Spatial/frequency loss
│   ├── metrics.py                    # PSNR and SSIM
│   ├── train.py                      # Training loop and checkpoint saving
│   ├── evaluate.py                   # Test-set evaluation
│   ├── visualize.py                  # Qualitative comparisons and plots
│   ├── checks.py                     # Correctness checks
│   ├── notebook_utils.py             # Notebook support utilities
│   ├── measure_bpp.py                # JPEG bitrate measurement
│   ├── rerun_evaluation.py           # Re-run evaluation from saved checkpoints
│   ├── build_results_notebook.py     # Build a results-focused notebook
│   ├── run_experiments.sh            # Scripted experiment helper
│   ├── requirements.txt
│   └── runs/                         # Checkpoints, metrics, and generated figures
│
└── dnn_compression_notebook/
    ├── DNN_Compression_Student.ipynb
    ├── model.py                      # Encoder, decoder, codebook, soft/hard VQ
    ├── data.py                       # Dataset splits, crops, loaders, seeding
    ├── warm_start.py                 # Codebook initialization
    ├── engine.py                     # Training, validation, checkpoint selection
    ├── metrics.py                    # PSNR and SSIM
    ├── codec.py                      # Discrete index encoding/decoding
    ├── arithmetic.py                 # Arithmetic coding implementation
    ├── entropy_context.py             # Context-model support
    ├── comparison.py                 # JPEG and learned-codec comparisons
    ├── checks.py                     # Quantization and codec checks
    ├── requirements.txt
    ├── runs/                         # Training runs and evaluation outputs
    └── ablation_runs/                # Ablation experiment outputs, if generated
```

The archive supplied for this README contains the notebooks, helper modules, and saved experiment artifacts. The image dataset is not included as individual image files in the archive and must be downloaded separately.

### Important file roles

| File | Purpose |
|---|---|
| `JPEG_Restoration_Student.ipynb` | Main workflow for training and evaluating the JPEG restoration CNN |
| `DNN_Compression_Student.ipynb` | Main workflow for soft quantization, learned compression, and codec evaluation |
| `model.py` in each module | Defines the corresponding neural network |
| `dataset.py` / `data.py` | Loads images, creates crops, and builds data loaders |
| `train.py` / `engine.py` | Runs model optimization and validation |
| `metrics.py` | Implements image-quality metrics |
| `codec.py` | Compresses and decompresses learned-codec index streams |
| `checks.py` | Runs correctness tests before the main experiment |

---

## 2. Dataset

Both experiments use the **ADP Patches** image dataset:

- Dataset page: https://huggingface.co/datasets/LeonYe/ADPPatches
- Expected local directory: `data_1um_bicubic/`
- Expected split directories: `train/`, `val/`, and `test/`

Download and extract the dataset so that the directory layout is:

```text
ECE1512_Student_Project/
└── data_1um_bicubic/
    ├── train/
    │   └── *.png
    ├── val/
    │   └── *.png
    └── test/
        └── *.png
```

If the extracted dataset has an additional nested `data_1um_bicubic/` directory, point the notebook's dataset-root variable to the directory that directly contains `train`, `val`, and `test`.

### Split and sample protocols

The notebooks use the provided train/validation/test directories. They do not randomly repartition the same image collection during each run.

- **Restoration:** the notebook checks for overlap between the split directories. Its configured training uses the full available training and validation directories.
- **Compression:** the notebook records the split file list in `dnn_compression_notebook/runs/shared_data_splits.json`. Its configured training/validation sample limits and held-out test subset are set in the notebook. The default configuration uses 1,024 training images, 128 validation images, and a fixed 256-image test subset. The test subset is selected from the test paths after the first 128 entries.

The split manifest contains local paths from the machine on which it was generated. If you move the repository to another computer, the data root must be set correctly; the manifest's relative file lists should still correspond to the same split contents.

---

## 3. Environment setup

Python 3.10 or later is recommended. A CUDA-enabled GPU is recommended for faster training, but the notebooks select CPU automatically when CUDA is unavailable. Training on CPU may take considerably longer.

From the repository root:

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install the shared dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Launch Jupyter:

```bash
jupyter lab
```

Open the notebook from its corresponding module folder. Each notebook adds its module directory to the Python path and uses paths relative to the project structure. If the notebook is opened from a different working directory, update its `PROJECT_DIR` and/or dataset-root variable in the setup cell.

The two module-specific `requirements.txt` files are also provided if you prefer to install dependencies separately:

```bash
python -m pip install -r jpeg_restoration_notebook/requirements.txt
python -m pip install -r dnn_compression_notebook/requirements.txt
```

---

## 4. Experiment 1 — JPEG image restoration

### Objective

The restoration model receives a JPEG-decoded image and predicts a residual correction:

\[
\hat{x}=y+f_\theta(y),
\]

where \(y\) is the JPEG-degraded image, \(f_\theta\) is the residual CNN, and \(\hat{x}\) is the restored image. The model improves the decoded image; it does not change the JPEG file or its original compressed bitrate.

### Default experiment configuration

The default notebook configuration is:

| Setting | Value |
|---|---:|
| Random seed | 42 |
| Training epochs | 3 |
| Batch size | 16 |
| Training/evaluation crop size | 256 × 256 |
| CNN width (`channels`) | 32 |
| CNN depth | 5 |
| Optimizer | AdamW |
| Learning rate | \(2 \times 10^{-4}\) |
| Weight decay | \(10^{-4}\) |
| Training JPEG qualities | 10, 30, 50 |
| Test JPEG qualities | 10, 15, 20, 25, 30, 40 |
| JPEG chroma subsampling | 4:4:4 (`subsampling=0`) |
| Loss used for the reported spatial-only run | Mean absolute error (L1); frequency-loss weight = 0 |

Training samples use random crops, horizontal/vertical flips, and a randomly selected training JPEG quality. Validation and test samples use center crops and deterministic quality assignment. If an image is smaller than the requested crop size, it is resized before cropping.

### Run the experiment

1. Confirm the dataset is available at `../data_1um_bicubic` relative to the restoration notebook folder.
2. Open `jpeg_restoration_notebook/JPEG_Restoration_Student.ipynb`.
3. Run the notebook cells in order, beginning with setup and dependency installation.
4. Confirm the split-overlap check passes and inspect the displayed clean/JPEG-degraded sample.
5. Run the correctness checks before training.
6. Keep the default configuration for the reported spatial-only experiment and run the training cell.
7. Load the best checkpoint and run the evaluation cells.
8. Run the quantitative and qualitative comparison cells to generate tables, curves, and reconstruction examples.

The notebook's default configuration sets `TRAIN_MODELS = True`. The training function saves the best checkpoint based on restored validation PSNR and also saves the last-epoch checkpoint.

### Evaluation and outputs

The notebook evaluates JPEG and restored images against the clean reference images using:

- **PSNR** (dB)
- **SSIM**
- PSNR/SSIM improvement over the JPEG input
- Qualitative reconstruction comparisons at selected JPEG qualities

The configured test qualities are Q = 10, 15, 20, 25, 30, and 40. The qualitative examples use Q = 10, 20, 30, and 40 by default.

Results are written under:

```text
jpeg_restoration_notebook/runs/
├── spatial_only/
│   ├── best.pt
│   ├── last.pt
│   ├── config.json
│   └── history.json
└── results/
    ├── metrics_long.csv
    ├── metrics_table.csv
    ├── gains_over_jpeg.csv
    ├── quality_curves.png
    └── qualitative comparison images
```

Exact output filenames may depend on the notebook cells and run configuration. The `best.pt` checkpoint is the validation-selected model used for test evaluation.

---

## 5. Experiment 2 — learned image compression

### Objective

The learned codec compresses an image by encoding it into latent vectors, quantizing each latent vector to a codebook entry, and storing the resulting discrete indices. A decoder maps those indices back to a reconstructed image.

The assignment implementation uses differentiable soft vector quantization during training so that rate-related gradients can reach the encoder. During evaluation and actual compression, it uses hard nearest-neighbour codebook assignment and stores integer indices.

### Default model and data configuration

The default notebook configuration is:

| Setting | Value |
|---|---:|
| Random seed | 1512 |
| Input crop | 64 × 64 RGB |
| Batch size | 32 |
| Training sample limit | 1,024 |
| Validation sample limit | 128 |
| Fixed test subset | 256 |
| Encoder/decoder width | 64 |
| Latent dimension | 16 |
| Number of VQ levels | 1 |
| Codebook size | 256 |
| Straight-through option | Enabled in the default configuration |
| Training epochs | 40 |
| Optimizer | Adam |
| Learning rate | \(2 \times 10^{-4}\) |
| Baseline rate weight | \(10^{-4}\) |
| Temperature schedule | Geometric, warm-start-derived start to 20% of start |

The notebook first performs codebook warm-start initialization using encoded training latents and k-means, then jointly trains the model components. The exact warm-start temperature is saved in each run's configuration/metadata.

### Run the experiment

1. Confirm the dataset is available at `../data_1um_bicubic` relative to the compression notebook folder.
2. Open `dnn_compression_notebook/DNN_Compression_Student.ipynb`.
3. Run the setup and data-loading cells.
4. Run the soft-quantization implementation cell. The implementation calculates squared distances between each latent vector and each codebook vector, applies a temperature-scaled softmax over codewords, and returns the weighted codebook vectors and assignment probabilities.
5. Run the quantization and end-to-end pipeline correctness checks. These check values, probability normalization, temperature behavior, gradients, and the hard-quantized encode/decode pipeline.
6. Run the model setup and warm-start/training cells in order.
7. Review validation metrics and select the checkpoint using validation results only.
8. Run the held-out test evaluation.
9. Run the compression/JPEG comparison cells to create actual compressed files, decode them, measure file sizes, and generate reconstruction comparisons.

Do not evaluate the test set repeatedly to select hyperparameters. Use validation results for model/configuration selection and reserve the fixed test subset for final evaluation.

### Training objective and validation selection

The training objective combines reconstruction distortion and an estimated rate term:

\[
L = \operatorname{MSE}(x,\hat{x})+\lambda R_{\mathrm{soft}}.
\]

The soft rate estimate is based on the assignment probabilities and learned categorical prior. During validation, the model uses hard codebook assignments and computes a hard-index rate estimate. The best checkpoint is selected using the validation objective:

\[
\operatorname{MSE}+\lambda \times \text{estimated bpp}.
\]

The estimated rate is a training/validation quantity. It is **not** the same as the measured bitrate of a saved compressed file.

### Ablation studies

Two controlled ablations were run to investigate how the rate–distortion objective and the quantization strategy affect the learned codec's reconstruction quality and compressed size. The baseline uses a rate weight of \(\lambda=10^{-4}\) and `straight_through=True`.

The ablation runs use the same overall experiment protocol: 40 training epochs, 1,024 training images, 128 validation images, and the fixed 256-image test subset. The model, crop size, optimizer, learning rate, and data split are otherwise kept at their baseline settings. Each run is evaluated after encoding and decoding the held-out test images.

#### 1. Rate-weight sweep

The first ablation changes only the rate weight \(\lambda\) in the objective:

\[
L = \operatorname{MSE}(x,\hat{x})+\lambda R_{\mathrm{soft}}.
\]

The tested values are \(0\), \(10^{-4}\) (baseline), \(10^{-3}\), and \(10^{-2}\). Increasing \(\lambda\) places more emphasis on reducing the rate, encouraging more compact latent representations at the potential cost of reconstruction fidelity.

| Rate weight (\(\lambda\)) | Mean PSNR (dB) | Mean RGB SSIM | Actual latent-payload bpp |
|---:|---:|---:|---:|
| 0 | 31.5433 | 0.9117 | 1.2833 |
| \(10^{-4}\) (baseline) | 31.6093 | 0.9110 | 1.2763 |
| \(10^{-3}\) | 31.4179 | 0.9082 | 1.1842 |
| \(10^{-2}\) | 30.8166 | 0.9019 | 0.9113 |

**Observed result:** Increasing the rate weight reduced the actual latent-payload bitrate. The largest rate penalty, \(\lambda=10^{-2}\), produced the smallest payload (0.9113 bpp), but also the lowest PSNR and SSIM among these runs. The baseline achieved the highest PSNR (31.6093 dB), while the \(\lambda=0\) run produced a slightly larger payload and a marginally lower PSNR (31.5433 dB). This small difference means that removing the rate penalty did not improve reconstruction quality in this run; the report attributes the result as potentially arising from variation in neural-network calculations.

#### 2. Straight-through quantization ablation

The second ablation changes `straight_through` from `True` to `False`, while retaining the baseline rate weight \(\lambda=10^{-4}\).

- **`straight_through=True` (baseline):** The decoder receives the hard nearest-codeword value in the forward pass, while the backward pass uses the soft path as an approximate gradient (straight-through estimator).
- **`straight_through=False`:** The decoder is trained on the soft weighted mixture of codewords. Validation and testing still use hard nearest-codeword assignments.

| Quantization strategy | Mean PSNR (dB) | Mean RGB SSIM | Actual latent-payload bpp |
|---|---:|---:|---:|
| Straight-through enabled | 31.6093 | 0.9110 | 1.2763 |
| Straight-through disabled | 31.0236 | 0.9015 | 1.1333 |

**Observed result:** Disabling the straight-through estimator reduced the mean PSNR by approximately 0.59 dB and mean RGB SSIM by approximately 0.0095, while also reducing the actual latent-payload bitrate. The report's qualitative examples show softer, hazier reconstructions with less distinct fine textures and edges when straight-through is disabled. This is consistent with a training–evaluation mismatch: the decoder learns from soft mixtures during training but receives hard codewords during validation and testing.

#### Reproducing the ablations

Starting from the default configuration in `DNN_Compression_Student.ipynb`:

1. Run the baseline with `rate_weight=1e-4` and `straight_through=True`.
2. Repeat training with `rate_weight=0`, `rate_weight=1e-3`, and `rate_weight=1e-2`, leaving the other settings unchanged.
3. Repeat the baseline configuration with `straight_through=False`.
4. For each run, evaluate the same 256-image test subset and run the compression/JPEG comparison cells to produce decoded reconstructions and rate–distortion summaries.
5. Compare mean PSNR and RGB SSIM against the actual latent-payload bpp. Keep estimated bpp and actual bpp distinct: the table above reports actual compressed latent-payload bytes divided by the number of input pixels. The shared model checkpoint is excluded from this latent-payload rate.

The saved run folders use descriptive suffixes such as `baseline`, `rw_0`, `rw_0001`, `rw_001`, and `straight_false`. Each run stores its configuration, checkpoints, test metrics, reconstruction images, and JPEG-comparison outputs. Exact timestamps in the folder names will differ when the experiments are rerun.

These are the completed ablations reported for this project. Other settings mentioned elsewhere in the notebook (such as codebook size, model width, latent dimension, VQ levels, or temperature schedule) are configurable, but are not presented here as completed ablation results.

### Actual compression and rate accounting

The compression notebook also saves a compressed `.ecvq` file and decodes it using the matching model checkpoint. The codec stores image/latent dimensions and model-identification information in a container header. It converts hard codebook indices into a packed representation and compresses the payload. When trained context-coder parameters are available, the encoder evaluates zlib and supported arithmetic-coded payload options and selects the smallest payload.

The decoder checks that the checkpoint matches the encoded stream and validates dimensions and index values. The codec also checks payload integrity for the newer stream format.

When reporting bitrate, distinguish among:

- **Estimated bpp:** differentiable or hard-prior rate estimate used during model optimization and validation.
- **Actual payload bpp:** compressed latent payload bytes relative to the number of input pixels.
- **Actual file/container bpp:** complete saved stream size, including its header, relative to the number of input pixels.

The shared model checkpoint is required by the decoder but is not included in the latent-only payload bitrate. State which convention is used whenever reporting BPP. For fair comparisons, compare the actual saved stream size using the same input image dimensions.

### Evaluation and outputs

The learned codec is evaluated using:

- PSNR (dB)
- RGB SSIM
- Estimated rate during validation
- Actual compressed-file size and BPP
- Rate–distortion and rate–SSIM curves
- Reconstruction examples and codebook-use visualizations
- JPEG comparisons at selected quality factors

The compression notebook writes run-specific outputs under:

```text
dnn_compression_notebook/runs/
├── shared_data_splits.json
└── <run_name>/
    ├── best.pt
    ├── last.pt
    ├── config.json
    ├── data_protocol.json
    ├── history.csv
    ├── test_metrics.json
    ├── learning_curves.png
    ├── validation_ssim.png
    ├── bincount.png
    └── jpeg_comparison/
        ├── *.ecvq
        ├── *_decoded.png
        ├── *_original.png
        ├── *_jpeg_q*.jpg
        ├── per_image.csv
        ├── summary.json
        └── rate-distortion figures
```

The exact set of files depends on which optional evaluation cells are run.

---

## 6. Reproducing the reported results

For the closest reproduction of the experiments documented in the report:

1. Use the same ADP Patches dataset and the same train/validation/test directory contents.
2. Run the restoration notebook with seed 42 and its documented spatial-only configuration.
3. Run the compression notebook with seed 1512 and the documented baseline configuration.
4. Keep the crop sizes, JPEG settings, sample limits, and test subset fixed.
5. Use validation data for checkpoint and hyperparameter selection.
6. Run the final test evaluation only after selecting the model.
7. Preserve the generated `config.json`, `data_protocol.json`, `history.csv`, checkpoint, metrics, and compressed-file outputs for each run.
8. When comparing learned compression with JPEG, use the same source test images and report the BPP accounting convention alongside PSNR and SSIM.

Because GPU kernels, library versions, and hardware can affect floating-point training, exact bit-for-bit checkpoint reproduction is not guaranteed across machines. The recorded seeds and configuration files document the intended experiment settings.

---

## 7. Troubleshooting

**Notebook cannot find a Python helper module**

Open the notebook from its own module folder, or update the notebook's `PROJECT_DIR` setup cell so it points to the directory containing the corresponding `.py` files.

**Dataset directory is empty or not found**

Check that the extracted dataset root directly contains `train/`, `val/`, and `test/`. Update `DATA_ROOT` in the compression notebook or `DATA_ROOT`/`CFG` paths in the restoration notebook if the dataset is stored elsewhere.

**CUDA is unavailable**

The notebooks automatically select CPU when CUDA is unavailable. Training will run more slowly. Confirm that the installed PyTorch build supports the CUDA version and GPU driver on your system if GPU execution is expected.

**Compression decoder reports a model/checkpoint mismatch**

Use the same trained checkpoint that was used to create the `.ecvq` file. The stream includes a model identifier, and decoding with a different model is intentionally rejected.

**A training run already exists at the output path**

The compression training engine creates a new run directory and refuses to silently overwrite an existing run. Choose a new output directory/run name before starting another configuration.

---

## 8. References

- Jiang, S., Long, W., Han, M., Chen, Z., Zhu, C., and Gu, S., “Differentiable Vector Quantization for Rate-Distortion Optimization of Generative Image Compression,” CVPR, 2026.
- ADP Patches dataset: https://huggingface.co/datasets/LeonYe/ADPPatches

See the final project report for the broader literature review and additional references used to motivate the restoration and learned-compression experiments.
