"""E3 temporal CNN encoder followed by a one-layer GRU."""
from torch import nn


class CNNGRUClassifier(nn.Module):
    def __init__(self, input_channels=14, hidden_size=64, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_channels, 32, 7, padding=3), nn.BatchNorm1d(32),
            nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64),
            nn.ReLU(), nn.MaxPool1d(2),
        )
        self.gru = nn.GRU(64, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(64, 3))

    def forward(self, x):
        sequence = self.features(x).transpose(1, 2).contiguous()
        _, hidden = self.gru(sequence)
        return self.classifier(hidden[-1])
