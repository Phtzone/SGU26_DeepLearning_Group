"""Multi-branch native-rate CNN-1D feature extractor followed by a unidirectional GRU."""
from torch import cat, nn

from src.data.multirate import BRANCHES


# (output_channels, temporal_kernels, first_stride, final_avg_pool)
# All four native-rate clocks align cleanly to 30 temporal steps (1.0 s/step)
# using exact integer strides and deterministic AvgPool1d layers:
#   chest      (700 Hz, 21000) -> s=25 -> 840 -> /2 -> 420 -> /2 -> 210 -> avg(7)  -> 30
#   wrist_acc  ( 32 Hz,   960) -> s=1  -> 960 -> /2 -> 480 -> /2 -> 240 -> avg(8)  -> 30
#   wrist_bvp  ( 64 Hz,  1920) -> s=1  ->1920 -> /2 -> 960 -> /2 -> 480 -> avg(16) -> 30
#   wrist_slow (  4 Hz,   120) -> s=1  -> 120 -> /2 ->  60 -> /2 ->  30 -> avg(1)  -> 30
BRANCH_LAYOUT = {
    'chest': ((28, 56, 80), (35, 5, 3), 25, 7),
    'wrist_acc': ((16, 24, 16), (3, 3, 3), 1, 8),
    'wrist_bvp': ((16, 24, 24), (7, 5, 3), 1, 16),
    'wrist_slow': ((8, 12, 8), (3, 3, 3), 1, 1),
}


def branch_sequence_network(inputs, widths, kernels, first_stride, align_pool):
    layers = []
    for block, (outputs, kernel) in enumerate(zip(widths, kernels, strict=True)):
        stride = first_stride if block == 0 else 1
        layers.extend((
            nn.Conv1d(inputs, outputs, kernel, stride=stride, padding=kernel // 2),
            nn.BatchNorm1d(outputs),
            nn.ReLU(),
        ))
        if block < 2:
            layers.append(nn.MaxPool1d(2))
        inputs = outputs
    if align_pool > 1:
        layers.append(nn.AvgPool1d(kernel_size=align_pool, stride=align_pool))
    return nn.Sequential(*layers)


class NativeCNNGRU(nn.Module):
    """Synchronized four-branch native-rate CNN-1D encoder followed by a 1-layer GRU."""

    def __init__(self, hidden_size=64, dropout=0.3):
        super().__init__()
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError('Native CNN-GRU hidden_size must be a positive integer.')
        if not 0 <= dropout < 1:
            raise ValueError('Native CNN-GRU dropout must be in [0, 1).')
        self.branches = nn.ModuleDict({
            name: branch_sequence_network(len(spec['channels']), *BRANCH_LAYOUT[name])
            for name, spec in BRANCHES.items()
        })
        features = sum(widths[-1] for widths, _, _, _ in BRANCH_LAYOUT.values())
        self.gru = nn.GRU(features, hidden_size, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )

    def forward(self, inputs):
        if inputs.keys() != self.branches.keys():
            raise ValueError('Expected one native tensor for each configured branch.')
        sequences = [branch(inputs[name]) for name, branch in self.branches.items()]
        lengths = {seq.shape[-1] for seq in sequences}
        if len(lengths) != 1:
            raise ValueError(f'Aligned native branch sequence lengths must match, got {sorted(lengths)}.')
        fused = cat(sequences, dim=1).transpose(1, 2).contiguous()
        _, hidden = self.gru(fused)
        return self.classifier(hidden[-1])
