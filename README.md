# Traffic Model

PyTorch project for traffic forecasting experiments on datasets such as METRLA, PEMS03, PEMS04, PEMS07, PEMS08, and SD.

## Project Layout

- `model/`: model definition, training script, and dataset-specific YAML configuration.
- `lib/`: data loading, graph utilities, metrics, scaling, and loss helpers.
- `data/`: local datasets. This directory is ignored by Git.
- `logs/`: training logs. This directory is ignored by Git.
- `saved_models/`: trained checkpoints. This directory is ignored by Git.

## Main Files

- `model/train.py`: training and testing entry point.
- `model/TrafficModel.py`: main traffic forecasting model.
- `model/TrafficModel.yaml`: hyperparameters for each dataset.
- `lib/data_prepare.py`: dataloader construction from `data.npz` and `index.npz`.
- `lib/metrics.py`: MAE, MAPE, and RMSE metrics.

## Usage

Install the required Python packages first:

```powershell
pip install pandas torchinfo matplotlib timm positional-encodings[pytorch]
```

Run from the `model` directory:

```powershell
python train.py -d PEMS08 -g 0 -m train
python train.py -d PEMS08 -g 0 -m test
```

The expected dataset layout is:

```text
data/
  PEMS08/
    data.npz
    index.npz
```

Large datasets, logs, figures, and trained checkpoints are intentionally excluded from Git. Store them separately or use Git LFS/release assets if they need to be shared.

