"""E3: CNN feature sequence followed by a unidirectional GRU."""
from torch import nn


class CNNGRUClassifier(nn.Module):
    def __init__(self, input_channels=14, num_classes=3, hidden_size=64, dropout=0.3):
        super().__init__()
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError('CNN-GRU hidden_size must be a positive integer.')
        if not 0 <= dropout < 1:
            raise ValueError('CNN-GRU dropout must be in [0, 1).')
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(input_channels, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.gru = nn.GRU(128, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, num_classes)
        )

    def forward(self, x):
        features = self.feature_extractor(x).transpose(1, 2).contiguous()
        _, hidden = self.gru(features)
        return self.classifier(hidden[-1])
