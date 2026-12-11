"""Construct implemented models without changing the historical CNN layout."""
from src.models.cnn import CNN1D
from src.models.cnn_gru import CNNGRUClassifier
from src.models.gru import GRUClassifier


def build_model(config, input_channels):
    name = config['experiment']['model']
    if name == 'cnn1d':
        if config.get('data', {}).get('source') == 'native_rate':
            from src.models.native_cnn import NativeCNN1D

            if input_channels != 14:
                raise ValueError('Native-rate CNN-1D requires the 14 audited channels.')
            return NativeCNN1D(**config.get('model', {}))
        return CNN1D(input_channels, **config.get('model', {}))
    if name == 'gru':
        return GRUClassifier(input_channels, **config.get('model', {}))
    if name == 'cnn_gru':
        if config.get('data', {}).get('source') == 'native_rate':
            from src.models.native_cnn_gru import NativeCNNGRU

            if input_channels != 14:
                raise ValueError('Native-rate CNN-GRU requires the 14 audited channels.')
            return NativeCNNGRU(**config.get('model', {}))
        if config.get('preprocessing', {}).get('mode') == 'window_zscore':
            from src.models.cnn_gru_two_block import CNNGRUClassifier as TwoBlockCNNGRU

            return TwoBlockCNNGRU(input_channels, **config.get('model', {}))
        return CNNGRUClassifier(input_channels, **config.get('model', {}))
    raise ValueError(f'Unsupported model: {name}')
