 
import numpy as np
import pandas as pd
from pathlib import Path

from base.preprocess.normalise import Normaliser


def generate_fake_data():
    N = 10000
    L = 6
    save_path = Path('data/tests') 
    
    data= np.random.normal(10 ,1, (N, L)) 
    X = pd.DataFrame(data, columns= [f'col{i}' for i in range(1, L+1)])
    y = np.random.normal(0, 1, (N,))
    
    X.to_parquet(save_path / 'fake_data.parquet')
    np.save(save_path / 'fake_labels.npy', y)
    
def load_test():
    generate_fake_data()
    save_path = Path('data/tests')
    X = pd.read_parquet(save_path / 'fake_data.parquet')
    y = np.load(save_path / 'fake_labels.npy')

    d= {}
    for i, col in enumerate(X.columns):
        if i == 0:
            d[col] = 'remove'
        elif i == 1:
            d[col+'10'] = 'standard'
        elif i == 2:
            d[col] = 'log_standard'
        else:
            d[col] = 'none'
    
    print(f'Before:\n {X.iloc[0:3]}')
    normaliser = Normaliser(d)
    X = normaliser.transform(X, d)
    print(f'After:\n {X.iloc[0:3]}')
    
    
load_test()
