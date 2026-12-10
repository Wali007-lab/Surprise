# Lab 9 (R1a) Data-Splitting Sensitivity Report (MovieLens 100K)

## Environment and Provenance
- **Git commit SHA:** `c81e1353204bab268659c84018b21b7d1232eb52`
- **Python:** `3.12.16` (`Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`)
- **Surprise:** `1.1.5` (`/home/runner/work/Surprise/Surprise/surprise/__init__.py`)
- **Loaded from repo checkout:** `True`
- **Dependencies:** `numpy==2.5.5`, `scipy==1.18.1`, `joblib==1.6.0`

## Dataset and Fixed Settings
- **Dataset:** `ml-100k` (`test_ratio=0.2`, `seed=42`)
- **SVD settings:** `{"biased": true, "init_mean": 0, "init_std_dev": 0.1, "lr_all": 0.005, "n_epochs": 20, "n_factors": 100, "random_state": 42, "reg_all": 0.02}`
- **KNNBasic settings:** `{"k": 40, "min_k": 1, "sim_options": {"min_support": 1, "name": "msd", "user_based": true}, "verbose": false}`

## Split Coverage and Unseen Entities

| Split | Train Ratings | Test Ratings | Warm | Unseen User Only | Unseen Item Only | Both Unseen | Unseen Users | Unseen Items |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 80000 | 20000 | 19966 | 0 | 34 | 0 | 0 | 34 |
| chronological | 80000 | 20000 | 2863 | 16935 | 89 | 113 | 192 | 66 |

## Full-Test and Shared Warm-Subset Metrics

| Split | Subset | Algorithm | Cases | RMSE | Rank | MAE | Rank | Impossible (Unknown / Neighbors) | Fit (s) | Test (s) |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| random | full | SVD | 20000 | 0.9468 | 1 | 0.7450 | 1 | 0 (0 / 0) | 0.51 | 0.11 |
| random | full | KNNBasic | 20000 | 0.9896 | 2 | 0.7801 | 2 | 34 (34 / 0) | 0.15 | 1.63 |
| random | warm | SVD | 19966 | 0.9470 | 1 | 0.7451 | 1 | 0 (0 / 0) | 0.51 | 0.11 |
| random | warm | KNNBasic | 19966 | 0.9888 | 2 | 0.7795 | 2 | 0 (0 / 0) | 0.15 | 1.63 |
| chronological | full | SVD | 20000 | 1.0293 | 1 | 0.8210 | 1 | 0 (0 / 0) | 0.43 | 0.09 |
| chronological | full | KNNBasic | 20000 | 1.1012 | 2 | 0.9245 | 2 | 17138 (17137 / 1) | 0.14 | 0.26 |
| chronological | warm | SVD | 2863 | 0.9968 | 1 | 0.7881 | 1 | 0 (0 / 0) | 0.43 | 0.09 |
| chronological | warm | KNNBasic | 2863 | 1.0039 | 2 | 0.7968 | 2 | 1 (0 / 1) | 0.14 | 0.26 |
