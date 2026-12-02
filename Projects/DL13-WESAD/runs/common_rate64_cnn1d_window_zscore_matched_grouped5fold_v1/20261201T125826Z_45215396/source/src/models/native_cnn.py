"""CNN-1D feature fusion over synchronized windows at their original rates."""
from torch import cat, nn

from src.data.multirate import BRANCHES


# Output channels, temporal kernels, and the first convolution stride.
BRANCH_LAYOUT = {
    'chest': ((28, 56, 80), (35, 5, 3), 16),
    'wrist_acc': ((16, 24, 16), (3, 3, 3), 1),
    'wrist_bvp': ((16, 24, 24), (7, 5, 3), 1),
    'wrist_slow': ((8, 12, 8), (3, 3, 3), 1),
}


def branch_network(inputs, widths, kernels, first_stride):
    layers = []
    for block, (outputs, kernel) in enumerate(zip(widths, kernels, strict=True)):
        stride = first_stride if block == 0 else 1
        layers.extend((nn.Conv1d(inputs, outputs, kernel, stride=stride, padding=kernel // 2),
                       nn.BatchNorm1d(outputs), nn.ReLU()))
        if block < 2:
            layers.append(nn.MaxPool1d(2))
        inputs = outputs
    return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten())


class NativeCNN1D(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.branches = nn.ModuleDict({
            name: branch_network(len(spec['channels']), *BRANCH_LAYOUT[name])
            for name, spec in BRANCHES.items()
        })
        features = sum(widths[-1] for widths, _, _ in BRANCH_LAYOUT.values())
        self.classifier = nn.Sequential(nn.Linear(features, 64), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(64, 3))

    def forward(self, inputs):
        if inputs.keys() != self.branches.keys():
            raise ValueError('Expected one native tensor for each configured branch.')
        features = cat([branch(inputs[name]) for name, branch in self.branches.items()], dim=1)
        return self.classifier(features)
