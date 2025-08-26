from .mlp import MLP
# add more as needed

def build_model(cfg):
    model_type = cfg['model']['type'].lower()
    model_cfg = cfg['model']

    if model_type == 'mlp':
        return MLP(
            input_dim=model_cfg['input_dim'],
            hidden_dim=model_cfg['hidden_dim'],
            output_dim=model_cfg['output_dim'],
            num_layers=model_cfg.get('num_layers', 2),
            dropout=model_cfg.get('dropout', 0.0),
        )

    else:
        raise ValueError(f'Unknown model type {model_type}')