import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
import torch.nn.functional as F

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\nUsing device: {device}")

class DepthwiseSeparableConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size,
                                   stride, padding, groups=in_channels)
        self.pointwise = nn.Conv1d(in_channels, out_channels, 1)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return x


class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x).squeeze(-1))
        max_out = self.fc(self.max_pool(x).squeeze(-1))
        out = avg_out + max_out
        out = self.sigmoid(out).unsqueeze(-1)
        return x * out


class Autoencoder(nn.Module):
    def __init__(self, in_channels, hidden_size):
        super().__init__()
        self.encoder = nn.Sequential(
            DepthwiseSeparableConv1D(in_channels, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.1),
            DepthwiseSeparableConv1D(hidden_size, hidden_size // 2, kernel_size=3, padding=1),
            nn.ReLU(),
            DepthwiseSeparableConv1D(hidden_size // 2, hidden_size // 4, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            DepthwiseSeparableConv1D(hidden_size // 4, hidden_size // 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.1),
            DepthwiseSeparableConv1D(hidden_size // 2, hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            DepthwiseSeparableConv1D(hidden_size, in_channels, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class MultiExpertModel(nn.Module):
    def __init__(self, input_channels=3, output_channels=1, kernel_size=3,
                 hidden_size=64, output_steps=1, num_experts=3):
        super().__init__()
        self.num_experts = num_experts
        self.output_steps = output_steps

        self.conv1 = DepthwiseSeparableConv1D(input_channels, hidden_size, kernel_size, padding=kernel_size // 2)
        self.conv2 = DepthwiseSeparableConv1D(hidden_size, hidden_size, kernel_size, padding=kernel_size // 2)
        self.ca = ChannelAttention(hidden_size)
        self.dropout = nn.Dropout(0.2)

        self.experts = nn.ModuleList([
            nn.Sequential(
                DepthwiseSeparableConv1D(hidden_size, hidden_size, kernel_size, padding=kernel_size // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                DepthwiseSeparableConv1D(hidden_size, hidden_size, kernel_size, padding=kernel_size // 2)
            ) for _ in range(num_experts)
        ])

        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_size, num_experts),
            nn.Softmax(dim=1)
        )

        self.autoencoder = Autoencoder(hidden_size, hidden_size)
        self.projection = nn.Conv1d(hidden_size, input_channels, kernel_size=1)
        self.conv3 = DepthwiseSeparableConv1D(hidden_size * 2, hidden_size, kernel_size, padding=kernel_size // 2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_channels * output_steps))

        self.kmeans = KMeans(n_clusters=num_experts)
        self.cluster_centers_ = None

    def cluster_data(self, train_loader, test_loader):
        features = []
        model_device = next(self.parameters()).device

        original_mode = self.training
        self.eval()
        with torch.no_grad():

            for x, _ in train_loader:
                x = x.to(model_device)
                x = x.transpose(1, 2)
                x = self.conv1(x)
                x = torch.relu(x)
                x = self.conv2(x)
                x = torch.relu(x)
                x = self.ca(x)
                x = x.mean(dim=2).cpu().numpy()
                features.append(x)

            for battery_id in test_loader:
                for x, _ in test_loader[battery_id]:
                    x = x.to(model_device)
                    x = x.transpose(1, 2)
                    x = self.conv1(x)
                    x = torch.relu(x)
                    x = self.conv2(x)
                    x = torch.relu(x)
                    x = self.ca(x)
                    x = x.mean(dim=2).cpu().numpy()
                    features.append(x)

        self.train(original_mode)

        features = np.concatenate(features, axis=0)
        self.kmeans.fit(features)
        self.cluster_centers_ = torch.FloatTensor(self.kmeans.cluster_centers_).to(model_device)  # 求聚类中心

    def get_expert_weights(self, x):
        if self.cluster_centers_ is None:
            raise RuntimeError("请先调用cluster_data方法进行聚类")

        x_mean = x.mean(dim=2)
        if self.cluster_centers_.device != x_mean.device:
            self.cluster_centers_ = self.cluster_centers_.to(x_mean.device)

        distances = torch.cdist(x_mean.unsqueeze(0), self.cluster_centers_.unsqueeze(0)).squeeze(0)
        weights = 1.0 / (distances + 1e-6)
        return F.softmax(weights, dim=1)

    def forward(self, x, mode='prediction'):
        x = x.transpose(1, 2)
        x = self.conv1(x)
        x = torch.relu(x)
        x = self.conv2(x)
        x = torch.relu(x)
        x = self.ca(x)
        x = self.dropout(x)

        if mode == 'autoencoder':
            weights = self.get_expert_weights(x)
            expert_outs = []
            for expert in self.experts:
                expert_outs.append(expert(x))
            expert_outs = torch.stack(expert_outs, dim=1)
            weights = weights.view(-1, self.num_experts, 1, 1)
            x = (expert_outs * weights).sum(dim=1)

            pre_encoder = x.clone()
            encoded = self.autoencoder.encoder(x)
            decoded = self.autoencoder.decoder(encoded)
            decoded = self.projection(decoded)

            return pre_encoder.transpose(1, 2), encoded.transpose(1, 2), decoded.transpose(1, 2)

        elif mode == 'prediction':
            weights = self.gate(x)
            expert_outs = []
            for expert in self.experts:
                expert_outs.append(expert(x))
            expert_outs = torch.stack(expert_outs, dim=1)
            weights = weights.view(-1, self.num_experts, 1, 1)
            x = (expert_outs * weights).sum(dim=1)

            recon = self.autoencoder(x)
            x = torch.cat([x, recon], dim=1)
            x = self.conv3(x)
            x = torch.relu(x)
            x = self.ca(x)
            x = x.mean(dim=2)
            x = self.fc(x)
            x = x.view(-1, self.output_steps, 1)
            return x


model = MultiExpertModel(
    input_channels=3,
    output_channels=1,
    hidden_size=32,
    output_steps=1,
    num_experts=3
).to(device)