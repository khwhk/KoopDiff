
# KoopDiff

## 1. Installation
This project requires Python 3.8+.

Once you have your Python environment ready, install the necessary dependencies by running:
```bash
pip install -r requirements.txt
```

## 2. Dataset
Unzip the dataset, run:

```Bash
unzip dataset.zip
```


## 3. Execute

You can train and test the model using the provided shell scripts. The training process consists of two phases. For the KoopDiff model on the ETTh1 dataset, execute the following commands:

**Step 1: Pre-training**

```bash
bash ./scripts/long_term_forecast/ETT_script/pretrain_ETTh1.sh
```

*Note:* After pre-training finishes, it will generate a specific setting name (e.g., `long_term_forecast_ETTh1_168_192_Phase1_KoopDiff...`).

**Step 2: Complete Training**
Open the complete training script (`./scripts/long_term_forecast/ETT_script/etth1.sh`), manually fill the generated setting name into the `--koopdiff_setting` argument, and then run:

```bash
bash ./scripts/long_term_forecast/ETT_script/etth1.sh
```

