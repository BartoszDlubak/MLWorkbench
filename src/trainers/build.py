from .torch_trainer import TorchTrainer


def build_trainer(cfg):
    train_type = cfg['train']['type'].lower()
    train_cfg = cfg['train']

    if train_type == 'torch':
        return TorchTrainer(
            lr=train_cfg['lr'],
            weight_decay=train_cfg['weight_decay'],
            device=train_cfg['device'],
            epochs=train_cfg['epochs'],
            save_path=train_cfg['save_path'],
            save_freq=train_cfg['save_freq']
        )

    else:
        raise ValueError(f'Unknown model type {train_type}')