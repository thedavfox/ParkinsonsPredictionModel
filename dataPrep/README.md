# Data preparation

`01_data_processing.ipynb` turns the TaoWu and Neurocon Parkinson's datasets into PyTorch Geometric graphs, one per subject. It also builds the fixed train/validation/test splits that every model uses.

## Outputs

The processed data is in two places with the same contents: this folder (`dataPrep/`) and the shared Google Drive folder **`CS224W_project/data`**. In Colab, loading from Drive is easiest, because this repo is private.

| File | What it is |
| --- | --- |
| `pd_graphs_schaefer100_d10.pt` | All 81 graphs, the splits, and the settings used (9.4 MB). This is the file models load. |
| `splits_schaefer100_d10.json` | The same splits as readable text, with subject IDs. |

File names record the settings: `schaefer100` is the brain atlas (100 regions) and `d10` is the edge density (strongest 10% of connections).

## Loading the data

One-time setup: open the shared Drive folder, then right-click → **Organize → Add shortcut → My Drive**. Then, in Colab:

```python
from google.colab import drive; drive.mount('/content/drive')
import torch
from torch_geometric.loader import DataLoader

blob = torch.load('/content/drive/MyDrive/CS224W_project/data/pd_graphs_schaefer100_d10.pt',
                  weights_only=False)  # required: the file holds PyG objects
graphs, folds, cross_cohort, config = blob['graphs'], blob['folds'], blob['cross_cohort'], blob['config']

f = folds[0]
train_loader = DataLoader([graphs[i] for i in f['train']], batch_size=8, shuffle=True)
val_loader   = DataLoader([graphs[i] for i in f['val']],   batch_size=32)
test_loader  = DataLoader([graphs[i] for i in f['test']],  batch_size=32)
```

Working locally from a clone of this repo instead: `blob = torch.load('dataPrep/pd_graphs_schaefer100_d10.pt', weights_only=False)`.

## What is in each graph

| Field | Shape | Meaning |
| --- | --- | --- |
| `x` | (100, 137) | Each region's BOLD signal, z-scored. Input to the encoder, `h(0) = MLP(x)`. |
| `x_corr` | (100, 100) | Each region's full row of correlations. Alternative node features for GCN/GAT baselines. |
| `edge_index`, `edge_attr` | (2, 990), (990, 1) | The 495 strongest positive correlations, stored in both directions, weighted by correlation. |
| `y` | (1,) | 1 = Parkinson's, 0 = control. |
| `cohort` | (1,) | 0 = TaoWu, 1 = Neurocon. |
| `sid` | string | Subject ID, e.g. `sub-patient032043`. |

When batched, `batch.x` is (100 × batch size, 137), so the MLP encoder takes `in_len=137`.

## Rules for using it

- **Use the saved splits for every model.** `folds[k]['train' | 'val' | 'test']` for k = 0–4 gives about 52 / 13 / 16 subjects. Every subject is tested exactly once.
- **Report mean ± std over all 5 folds.** With 81 subjects, one split is too noisy to mean much.
- **Cross-site test:** `cross_cohort['train_taowu_test_neurocon']` and `cross_cohort['train_neurocon_test_taowu']`.
- **Isolated nodes:** about 2 regions per graph (at most 8) have no edges. `GCNConv` and `GATConv` add self-loops by default. Custom message passing, such as the GNDE vector field, has to handle these nodes itself.

## Source data

The source is the brain-network release of [Xu et al., NeurIPS 2023](https://arxiv.org/abs/2211.12421), downloaded from [figshare](https://auckland.figshare.com/articles/dataset/NeurIPS_2022_Datasets/21397377) (`taowu.zip`, `neurocon.zip`). The authors already ran fMRIPrep and extracted each region's BOLD signal. The notebook downloads both zips itself and checks them against their published checksums.

| Cohort | Subjects (PD / control) | Time points | TR |
| --- | --- | --- | --- |
| TaoWu | 40 (20 / 20) | 239 | 2 s |
| Neurocon | 41 (26 / 15) | 137 | 3.48 s |

Both scans last about 8 minutes.

## What the notebook does

1. **Checks the data.** It verifies the subject counts and looks for missing values, flat regions, and invalid correlation matrices. All checks pass.
2. **Matches lengths.** It resamples TaoWu from 239 to 137 time points with an anti-aliased filter, so both cohorts share one time grid. Connectivity from the resampled signals matches the original at r = 0.96.
3. **Standardizes.** Each region's signal is z-scored within each subject.
4. **Builds the graphs.** Nodes are the 100 Schaefer regions; edges are the strongest 10% of positive correlations (495 of 4,950).
5. **Makes the splits.** 5-fold CV stratified by diagnosis × cohort, with 20% of each training fold held out for validation (seed 42), plus the two cross-site splits.

## Regenerating or making new versions

1. Open the notebook in Colab.
2. Set `ATLAS` and `DENSITY` in the config cell. For the sparsity ablation, use `DENSITY = 0.05` or `0.20`.
3. Set `USE_DRIVE = True` and choose Runtime → Run all (about 3 minutes).

New files are saved to the Drive folder under their own names, such as `pd_graphs_schaefer100_d20.pt`. If you regenerate an existing file, update the copy in this folder too, so the two never disagree.
