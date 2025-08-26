import pandas as pd
import numpy as np
from pathlib import Path

from preprocess.preprocess import split_and_norm

from data_wrappers.build import build_data_wrapper
from models.build import build_model
from trainers.build import build_trainer


# 0. Creating relevant objects
preprocess_cfg = {}
ml_cfg = {}

data_wrapper = build_data_wrapper(ml_cfg['wrapper'])
model = build_model(ml_cfg['model'])
trainer = build_trainer(ml_cfg['train'])

# 1. Loading Data
X_path = Path('data/raw/X.parquet')
y_path = Path('data/raw/y.npy')
X = pd.read_parquet(X_path)
y = np.load(y_path)

# 2. Preprocessing
d = split_and_norm(X, y, preprocess_cfg)
folds = d['train']

X_train, y_train = d['train'][0]
X_valid, y_valid = d['test']

# 3. Wrapping data
train_data = data_wrapper(X_train, y_train)
valid_data = data_wrapper(X_valid, y_valid)

# 4. Training
trainer(model, train_data, valid_data)
