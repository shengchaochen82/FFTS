[![FFTS · AAAI 2025](docs/ffts.svg)](https://ojs.aaai.org/index.php/AAAI/article/view/33739)

<p align="center">
  <strong>Federated Foundation Models on Heterogeneous Time Series</strong><br>
  Shengchao&nbsp;Chen, Guodong&nbsp;Long, Jing&nbsp;Jiang, and Chengqi&nbsp;Zhang
</p>

<p align="center">
  <a href="https://ojs.aaai.org/index.php/AAAI/article/download/33739/35894"><strong>Paper</strong></a> ·
  <a href="https://arxiv.org/abs/2412.08906">arXiv</a> ·
  <a href="assest/Appendix%20-%20AAAI%2725.pdf">Appendix</a> ·
  <a href="#code">Try FFTS</a> ·
  <a href="#results">Results</a> ·
  <a href="#data">Data</a> ·
  <a href="#citation">Cite</a>
</p>

**FFTS** trains a shared time series model across datasets with different sampling rates and temporal patterns. Each client trains on one dataset. An adaptive trend module (ATM) combines experts at different timescales, and the client and server align the module's parameters across rounds.

<details>
<summary>How federated pretraining and downstream adaptation work</summary>

![Comparison of pooled pretraining and federated learning across time series datasets.](assest/difference.png)

![Adapting the pretrained encoder to forecasting, imputation and anomaly detection.](assest/adaption.png)

</details>

## Code

Run a **CPU forward pass** from the repository root. This example uses a randomly initialized encoder and two synthetic series. It requires no datasets or checkpoints.

```bash
python -m pip install torch numpy einops reformer-pytorch
```

```python
import torch
from models.ffts_model import FFTSModel

torch.manual_seed(42)
model = FFTSModel(
    feat_dim=1, max_len=192, d_model=64, n_heads=4, num_layers=1
).eval()
with torch.no_grad():
    x = torch.randn(2, 192, 1)
    y = model(x)
print(y.shape)  # torch.Size([2, 192, 1])
```

Each output reconstructs its 192 input steps. Pass `return_features=True` to inspect the encoder output and attention weights alongside the reconstruction.

<details>
<summary>Follow the code from a local series to the server</summary>

1. [Patch embedding and reconstruction](models/ffts_model.py#L231-L275) normalize each series, encode overlapping patches and restore the original scale.
2. [Timescale experts](models/ffts_model.py#L20-L110) transform the patches. The [gating network](flcore/layers/Transformer_EncDec.py#L135-L190) computes weights from the trend and seasonal components.
3. [Client training](flcore/clients/clientffts.py#L23-L53) combines masked reconstruction with ATM alignment. The [server](flcore/servers/serverffts.py) coordinates clients and aggregates their updates.

</details>

> [!NOTE]
> The example above runs the model directly. The full [federated runner](main.py) still needs the `pre_loader_m4` module imported by the [data loader](data_provider/load_utils.py#L12), a [`num_classes` setting](flcore/servers/serverbase.py#L17) and a matching [client loader call](flcore/clients/clientffts.py#L119).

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

## Data

The paper uses **18 pretraining datasets**, one per client. See the [dataset overview](assest/pretrain_data.png), [appendix](assest/Appendix%20-%20AAAI%2725.pdf) and [Monash Time Series Forecasting Repository](https://forecastingdata.org/).

The [pretraining loader](data_provider/load_utils.py#L21-L38) reads a JSON mapping from one-based client IDs to filenames. For example, with `--dataset monash` and two clients, put the files under `dataset/monash/` and save the following mapping as `dataset/monash.json`.

```json
{
  "1": "weather_dataset.tsf",
  "2": "traffic_hourly_dataset.tsf"
}
```

Use the filenames of your local downloads. The [reader](data_provider/pre_loader.py#L125-L165) accepts TSF files and selected NumPy arrays. The [preprocessing notebook](preprocessing.ipynb) illustrates a separate NPZ conversion workflow.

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

FFTS builds on [Time-Series-Library](https://github.com/thuml/Time-Series-Library) and [PFLlib](https://github.com/TsingZ0/PFLlib). See also [FederatedScope](https://github.com/alibaba/FederatedScope).

[MIT license](LICENSE) · [Report an issue](https://github.com/shengchaochen82/FFTS/issues) · [Back to code](#code)
