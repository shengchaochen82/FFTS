[![FFTS · AAAI 2025](docs/ffts.svg)](https://ojs.aaai.org/index.php/AAAI/article/view/33739)

<p align="center">
  <strong>Federated Foundation Models on Heterogeneous Time Series</strong><br>
  Shengchao&nbsp;Chen, Guodong&nbsp;Long, Jing&nbsp;Jiang, and Chengqi&nbsp;Zhang
</p>

<p align="center">
  <a href="https://ojs.aaai.org/index.php/AAAI/article/download/33739/35894"><strong>Paper</strong></a> ·
  <a href="https://arxiv.org/abs/2412.08906">arXiv</a> ·
  <a href="assest/Appendix%20-%20AAAI%2725.pdf">Appendix</a> ·
  <a href="#results">Results</a> ·
  <a href="#citation">Cite</a> ·
  <a href="LICENSE">MIT</a>
</p>

This is the official implementation of **FFTS**, a federated method for training a shared time series model across datasets with different sampling rates. Each data owner trains locally and shares model updates with the server. The original observations stay on the client.

[Method](#method) · [Installation](#installation) · [Quick start](#quick-start) · [Data](#data) · [Pretraining](#federated-pretraining) · [Downstream tasks](#downstream-tasks) · [Files](#repository-structure)

## Method

A 24-point window covers one day of hourly electricity readings or two years of monthly economic indicators. FFTS learns which patterns transfer across these time scales while each client adapts to its own dataset.

![The paper compares concatenating series, stacking channels and training one client per data source.](assest/difference.png)

| Component | Role in FFTS |
| :--- | :--- |
| [Patch embedding](flcore/layers/Embed.py) | Group each normalized series into overlapping patches and encode each patch as a token. |
| [Adaptive trend module (ATM)](models/ffts_model.py#L58-L110) | Combine experts for different time scales. A [gating network](flcore/layers/Transformer_EncDec.py#L135-L190) scores experts using trend and seasonal components. |
| [Masked reconstruction](flcore/clients/clientffts.py#L72-L89) | Learn from unlabeled sequences by predicting hidden values. |
| [Knowledge alignment](flcore/servers/serverffts.py#L144-L190) | Regularize each client's trend module against the global reference and update that reference on the server. |

## Code

### Installation

We tested the model examples on CPU with **Python 3.10** and **PyTorch 2.2.2**. Start in a fresh environment.

```bash
git clone https://github.com/shengchaochen82/FFTS.git
cd FFTS
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.2.2 "numpy<2" einops reformer-pytorch
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` before installing the packages.

<details>
<summary>Additional dependencies for data preparation and the federated code</summary>

| Workflow | Additional packages |
| :--- | :--- |
| [Preprocessing notebook](preprocessing.ipynb) | `pandas`, `notebook` |
| [Monash data readers](data_provider/) | `pandas`, `scipy`, `scikit-learn`, `matplotlib` |
| [Server and training utilities](flcore/) | `h5py`, `calmsize`, `POT` (imported as `ot`), `geomloss` |

The [training entry point](main.py#L170-L183) accepts `--device cpu` or `--device cuda`. For GPU use, select a compatible [PyTorch build](https://pytorch.org/get-started/locally/). See the [runner notes](#runner-status) before setting up a full experiment.

</details>

### Quick start

Run the following Python code from the repository root. It uses two synthetic series and a small, randomly initialized encoder. No dataset or checkpoint is required.

```python
import torch
from models.ffts_model import FFTSModel

torch.manual_seed(42)
model = FFTSModel(
    feat_dim=1, max_len=192, d_model=64, n_heads=4, num_layers=1
).eval()
x = torch.randn(2, 192, 1)
with torch.no_grad():
    y, features = model(x, return_features=True)
    z = features["encoder_output"]

print(y.shape)  # torch.Size([2, 192, 1])
print(z.shape)  # torch.Size([2, 1, 64, 24])
```

The [reconstruction head](models/ffts_model.py#L231-L275) returns one value per input step. The encoder represents each variable with **24 patches** of width 64. Keep `model`, `x`, `y` and `z` in the same Python session for the examples below.

<details>
<summary>Input dimensions, patch settings and feature extraction</summary>

- Pass a floating-point tensor shaped `(batch, time, variables)`. Match the time axis to `max_len`.
- With a patch length of 16, a stride of 8 and one stride of end padding, a 192-step series yields 24 patches.
- `features["encoder_output"]` has shape `(batch, variables, width, patches)`. The default attention layers return `None` for each entry in `features["attention_weights"]`.

</details>

## Data

We pretrained FFTS on **18 clients across six domains** using the [Monash Time Series Forecasting Repository](https://forecastingdata.org/). Each client held one dataset. We reserved separate datasets for downstream evaluation.

<details>
<summary>Pretraining datasets, channel counts, frequencies and sequence lengths</summary>

![Pretraining datasets from economics, transport, health, energy, nature and web traffic.](assest/pretrain_data.png)

[Appendix B, Table 3](assest/Appendix%20-%20AAAI%2725.pdf) lists the data sources. Electricity and traffic appear at both hourly and weekly resolutions.

</details>

### Map datasets to clients

1. Download and extract the TSF files. For this two-client example, put them in `dataset/monash/`.
2. Create `dataset/monash.json` with the exact local filenames. The [server](flcore/servers/serverbase.py#L68-L83) numbers clients from **1**.
3. Use `--dataset monash` and `--num_clients 2` for this mapping. The [loader](data_provider/load_utils.py#L21-L38) uses the same name for the directory and the JSON file.

```text
dataset/
├── monash.json
└── monash/
    ├── weather_dataset.tsf
    └── traffic_hourly_dataset.tsf
```

```json
{
  "1": "weather_dataset.tsf",
  "2": "traffic_hourly_dataset.tsf"
}
```

<details>
<summary>Check the client IDs and files before training</summary>

```python
import json
from pathlib import Path

root = Path("dataset/monash")
files = json.loads(root.with_suffix(".json").read_text())
assert set(files) == {str(i) for i in range(1, len(files) + 1)}
for client_id, filename in files.items():
    path = root / filename
    assert path.is_file(), path
    print(client_id, path)
```

The [reader](data_provider/pre_loader.py#L125-L165) also accepts trusted `.npy` dictionaries keyed by series ID. Include a frequency such as `hourly` or `daily` in the filename. The reader uses NumPy's pickle support for this format.

</details>

<details>
<summary>Optional notebook workflow for converting TSF files to NPZ</summary>

```bash
python -m pip install pandas notebook
jupyter notebook preprocessing.ipynb
```

In the [notebook](preprocessing.ipynb), review the `files` dictionary, replace the source and target paths, and create the output directory. The conversion standardizes each series and stores it under its series name. In the last cell, set `file_path` to an exported archive and call `load_npz(file_path)`.

The notebook's file list differs from Appendix Table 3. For the paper's dataset selection, use the appendix. For the federated loader, keep the original TSF files. It does not consume the notebook's NPZ output.

</details>

## Federated pretraining

FFTS aligns the trend modules on both sides of the federation. Clients can fit patterns specific to their own data while a penalty keeps their ATM parameters close to the shared model. The server blends the new client average with the previous global ATM so that patterns learned in earlier rounds still influence the next update.

### One communication round

1. **Distribute the model.** The [server](flcore/servers/serverffts.py#L51-L97) samples clients and sends them the current model and global ATM parameters.
2. **Learn from masked windows.** Each [client](flcore/clients/clientffts.py#L23-L53) estimates the hidden values. Its loss combines masked mean squared error with a penalty for moving too far from the global ATM.
3. **Aggregate and align.** The server [combines client models](flcore/servers/serverbase.py) and [updates the global ATM](flcore/servers/serverffts.py#L144-L190) using weighted client parameters and the previous global reference. The next round starts from this shared state.

<details>
<summary>Trace the messages exchanged in each round</summary>

```mermaid
sequenceDiagram
    participant S as Server
    participant C as Selected clients
    S->>C: Model and global ATM parameters
    C->>C: Mask windows and reconstruct hidden values
    C->>C: Align local ATM with global reference
    C-->>S: Local model and ATM parameters
    S->>S: Aggregate models and update the global ATM
```

</details>

<details>
<summary>Run two local optimization steps on the quick-start batch</summary>

This example hides the same 16 time steps in both series to make the loss easy to inspect. A local copy learns while the original model stays fixed. The first alignment penalty is zero because both copies start with identical weights.

```python
from copy import deepcopy

client = deepcopy(model).train()
optimizer = torch.optim.Adam(client.parameters(), lr=1e-3)
reference = [p.detach().clone() for p in model.get_atm_parameters()]
mask = torch.zeros_like(x, dtype=torch.bool)
mask[:, 64:80] = True

for _ in range(2):
    optimizer.zero_grad()
    estimate = client(x.masked_fill(mask, 0))
    reconstruction = (estimate[mask] - x[mask]).square().mean()
    alignment = client.compute_atm_alignment_loss(
        client.get_atm_parameters(), reference
    )
    loss = reconstruction + 0.01 * alignment
    loss.backward()
    optimizer.step()
    print(reconstruction.item(), alignment.item())
```

The [model](models/ffts_model.py#L277-L294) scales its alignment loss internally. The extra factor of 0.01 follows the [client trainer's default](flcore/clients/clientffts.py#L14-L17). This example exercises a single client without starting the server.

</details>

### Configuration

The [paper appendix](assest/Appendix%20-%20AAAI%2725.pdf) reports results averaged over five seeds. Tables 1 and 2 describe the architecture and training schedule. These settings differ from the defaults in [`main.py`](main.py#L73-L183). The quick start above uses a smaller model for CPU testing.

| Setting | Paper | CLI default |
| :--- | ---: | ---: |
| Clients | 18 | 20 |
| Global rounds | 50 | 100 |
| Local epochs | 20 | 5 |
| Batch size | 256 | 16 |
| Masked fraction | 0.35 | 0.15 |
| Mean mask length | 16 | 6 |
| Top-k experts | 3 | 1 |
| Encoder layers | 12 | 2 |
| Model width | 1024 | 512 |
| Attention heads | 8 | 8 |
| Patch length | 16 | 16 |

<details>
<summary>Argument reference, learning rates and data splits</summary>

| Arguments | Meaning |
| :--- | :--- |
| `--task`, `--task_note`, `--is_training`, `--algorithm` | Required by the parser. Use `pretrain` and `FFTS` for the federated FFTS path. |
| `--dataset`, `--num_clients` | Mapping name and client count. The default dataset name is `weather`. |
| `--global_rounds`, `--local_epochs`, `--join_ratio` | Communication rounds, local passes and the participating fraction per round. The fraction defaults to 0.5. |
| `--batch_size`, `--learning_rate` | The default learning rate is 0.05. Appendix Table 2 lists 0.001, 0.0005 and 0.0001. |
| `--seq_len`, `--max_seq_len` | The loader defaults to 48 steps. The encoder and batch padding default to 192. The paper uses 512 input steps. |
| `--patch_len`, `--stride` | Patch size and spacing. The default stride is 8. |
| `--d_model`, `--e_layers`, `--n_heads` | Encoder width, layer count and attention heads. |
| `--num_experts`, `--topk_value` | The runner passes four experts and top-k of 1 by default. The Python model constructor defaults to top-k of 2. |
| `--masking_ratio`, `--mean_mask_length` | Fraction of values to mask and average length of a masked run. |
| `--mask_mode`, `--mask_distribution` | The defaults are separate masks per variable and geometrically distributed spans. |

Appendix Table 2 gives an alignment weight of 0.1. The public runner has no command-line flag for this weight. See the local example above for the two scaling factors in the current implementation.

Appendix B describes a 70/30 training and test split. The [pretraining loader](data_provider/load_utils.py#L46-L73) sets 60/10/30 for training, validation and testing, and requests validation data for its evaluation branch.

</details>

### Runner status

> [!IMPORTANT]
> The model examples run independently. Full training through [`main.py`](main.py) currently requires fixes to the data and client interfaces. The configuration below documents the arguments for the two-client example.

<details>
<summary>Two-client configuration and integration checklist</summary>

This example uses ten rounds with both clients participating. It illustrates the command-line options for the [Monash mapping](#map-datasets-to-clients).

```text
python main.py \
  --task pretrain --task_note monash_pair --is_training 1 \
  --algorithm FFTS --dataset monash --num_clients 2 \
  --global_rounds 10 --join_ratio 1.0 --local_epochs 5 \
  --seq_len 192 --max_seq_len 192 --batch_size 16 \
  --learning_rate 0.001 --masking_ratio 0.35 --topk_value 3
```

The current checkout has these known integration gaps.

- [Data imports](data_provider/load_utils.py#L12) require a missing `pre_loader_m4` module, including when running the Monash path.
- [Server initialization](flcore/servers/serverbase.py#L17) reads `num_classes`, which the argument parser does not define.
- [The FFTS client](flcore/clients/clientffts.py#L115-L124) passes `task` to [`load_data`](flcore/clients/clientbase.py#L52), which accepts only an optional batch size.
- The [collation function](utils/sup_tools.py#L125-L163) returns inputs, targets, target masks and padding masks. The [training loop](flcore/clients/clientffts.py#L23-L43) currently unpacks two values.

</details>

## Downstream tasks

The paper adapts the pretrained encoder to three tasks using a shared head design. The examples below reuse the [quick-start tensors](#quick-start) to show the input and output shapes. They use random weights. The [results](#results) come from the trained models in the paper.

<p align="center">
  <img src="assest/adaption.png" width="680" alt="The three adaptation paths predict a future patch, fill missing points or score unusual regions.">
</p>

The parser recognizes the task names below. The [federated loader](data_provider/load_utils.py) and [FFTS client](flcore/clients/clientffts.py#L115-L124) currently provide training paths for pretraining only.

<details>
<summary><strong>Forecasting</strong> · Predict the next 96 steps</summary>

For `long_term_forecast`, the forecast horizon is `--pred_len`. The reconstruction head returns the input length. To predict a different horizon, flatten each variable's patch features and fit a new head on future targets.

```python
head = torch.nn.Sequential(
    torch.nn.LayerNorm(model.head_nf),
    torch.nn.Linear(model.head_nf, 96),
)
forecast = head(z.flatten(2)).transpose(1, 2)
print(forecast.shape)  # torch.Size([2, 96, 1])
```

The paper evaluates ETTh1, ETTh2, ETTm1, ETTm2 and Weather at horizons of 96, 192, 336 and 720 steps. ILI uses 24, 36, 48 and 60 steps.

</details>

<details>
<summary><strong>Imputation</strong> · Fill gaps while preserving observed values</summary>

For `imputation`, hide a subset of observations, reconstruct the series and replace only the missing entries. Compute the error on the hidden entries.

```python
missing = torch.rand_like(x) < 0.25
with torch.no_grad():
    estimate = model(x.masked_fill(missing, 0))
filled = torch.where(missing, estimate, x)
assert torch.equal(filled[~missing], x[~missing])
```

</details>

<details>
<summary><strong>Anomaly detection</strong> · Score each time step</summary>

For `anomaly_detection`, average the squared reconstruction error across variables. Higher scores indicate larger deviations. Select a threshold on validation data before evaluating detections.

```python
scores = (y - x).square().mean(dim=-1)
print(scores.shape)  # torch.Size([2, 192])
```

</details>

## Results

The [AAAI 2025 paper](https://ojs.aaai.org/index.php/AAAI/article/view/33739) reports the following averages on downstream datasets held out of pretraining. **FFTS-Cen** uses centralized training.

| Task | FFTS | FFTS-Cen |
| :--- | ---: | ---: |
| [Forecasting](https://ojs.aaai.org/index.php/AAAI/article/download/33739/35894#page=6) · MSE ↓ | **0.473** | 0.475 |
| [Imputation](https://ojs.aaai.org/index.php/AAAI/article/download/33739/35894#page=7) · MSE ↓ | **0.034** | 0.035 |
| [Anomaly detection](https://ojs.aaai.org/index.php/AAAI/article/download/33739/35894#page=7) · F1 ↑ | **88.10** | 87.69 |

<details>
<summary>Evaluation settings and FedAvg scores</summary>

- **Table 3** averages forecasts across six datasets and four horizons per dataset. FedAvg scored 0.489 MSE.
- **Table 6** averages imputation errors on five datasets with 12.5%, 25%, 37.5% and 50% of time points masked. FedAvg scored 0.038 MSE.
- **Table 7** reports F1 scores on SMD, MSL, SMAP, SWaT and PSM. FedAvg averaged 87.59.

</details>

## Repository structure

| Where to look | What you will find |
| :--- | :--- |
| [`main.py`](main.py) | Argument parsing, model construction and server selection. |
| [`models/`](models/) | [FFTSModel](models/ffts_model.py#L171), the [timescale experts](models/ffts_model.py#L20) and the reconstruction head. |
| [`data_provider/`](data_provider/) | [TSF parsing](data_provider/monash_data.py), [dataset windows](data_provider/pre_loader.py) and [client mapping](data_provider/load_utils.py). |
| [`flcore/clients/`](flcore/clients/) | Local updates for [FFTS](flcore/clients/clientffts.py) and [FedAvg](flcore/clients/clientavg.py). |
| [`flcore/servers/`](flcore/servers/) | Round coordination for [FFTS](flcore/servers/serverffts.py) and [FedAvg](flcore/servers/serveravg.py). |
| [`flcore/layers/`](flcore/layers/) | [Embeddings](flcore/layers/Embed.py), [self-attention](flcore/layers/SelfAttention_Family.py) and [expert routing](flcore/layers/Transformer_EncDec.py). |
| [`flcore/trainers/`](flcore/trainers/) | Supervised and unsupervised training loops, with separate [losses](flcore/losses/) and [optimizers](flcore/optimizers/). |
| [`utils/`](utils/) | [Batch preparation](utils/sup_tools.py), [metrics](utils/metrics.py) and [time features](utils/timefeatures.py). |
| [`assest/`](assest/) | Original paper figures and the [technical appendix](assest/Appendix%20-%20AAAI%2725.pdf). |

## Citation

[AAAI 2025 · Vol. 39, No. 15 · pp. 15839–15847](https://doi.org/10.1609/aaai.v39i15.33739)

<details>
<summary>Copy BibTeX</summary>

```bibtex
@inproceedings{chen2025federated,
  title     = {Federated Foundation Models on Heterogeneous Time Series},
  author    = {Chen, Shengchao and Long, Guodong and Jiang, Jing
               and Zhang, Chengqi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {39},
  number    = {15},
  pages     = {15839--15847},
  year      = {2025},
  doi       = {10.1609/aaai.v39i15.33739}
}
```

</details>

## Acknowledgments

FFTS builds on [Time-Series-Library](https://github.com/thuml/Time-Series-Library) for time series modeling and [PFLlib](https://github.com/TsingZ0/PFLlib) for personalized federated learning. The [Monash repository](https://forecastingdata.org/) provides the pretraining datasets. See also [FederatedScope](https://github.com/alibaba/FederatedScope).

## License

Released under the [MIT License](LICENSE).

[Report an issue](https://github.com/shengchaochen82/FFTS/issues) · [Pull requests](https://github.com/shengchaochen82/FFTS/pulls) · [Back to quick start](#quick-start)
