
from .torch_wrapper import TorchDataWrapper

def build_data_wrapper(cfg):
    wrapper_type = cfg['wrapper']['type'].lower()
    wrapper_cfg = cfg['wrapper']

    if wrapper_type == 'torch':
        return TorchDataWrapper(
            shuffle=wrapper_cfg['shuffle'],
            batch_size=wrapper_cfg['batch_size'],
        )

    else:
        raise ValueError(f'Unknown model type {wrapper_type}')