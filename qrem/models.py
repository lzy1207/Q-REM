from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as functional
from torch import nn

from .quantum import ClassicalConditioner, QuantumConditioner


def _groups(channels: int) -> int:
    for groups in (8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ResidualBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(input_channels), input_channels)
        self.conv1 = nn.Conv2d(input_channels, output_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(output_channels), output_channels)
        self.conv2 = nn.Conv2d(output_channels, output_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv2d(input_channels, output_channels, 1)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(functional.silu(self.norm1(inputs)))
        hidden = self.conv2(functional.silu(self.norm2(hidden)))
        return hidden + self.skip(inputs)


class ResidualAutoencoder(nn.Module):
    def __init__(self, channels: list[int], latent_channels: int) -> None:
        super().__init__()
        self.input = nn.Conv2d(1, channels[0], 3, padding=1)
        self.encoder_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for index, channel in enumerate(channels):
            self.encoder_blocks.append(ResidualBlock(channel, channel))
            if index < len(channels) - 1:
                self.downsamples.append(nn.Conv2d(channel, channels[index + 1], 4, 2, 1))
        self.to_latent = nn.Conv2d(channels[-1], latent_channels, 3, padding=1)
        self.from_latent = nn.Conv2d(latent_channels, channels[-1], 3, padding=1)
        self.decoder_blocks = nn.ModuleList(
            [ResidualBlock(channels[index], channels[index]) for index in reversed(range(len(channels)))]
        )
        self.upsamples = nn.ModuleList(
            [
                nn.ConvTranspose2d(channels[index], channels[index - 1], 4, 2, 1)
                for index in reversed(range(1, len(channels)))
            ]
        )
        self.output = nn.Sequential(
            nn.GroupNorm(_groups(channels[0]), channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], 1, 3, padding=1),
        )

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = self.input(inputs)
        for index, block in enumerate(self.encoder_blocks):
            hidden = block(hidden)
            if index < len(self.downsamples):
                hidden = self.downsamples[index](hidden)
        return self.to_latent(hidden)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        hidden = self.from_latent(latent)
        upsample_index = 0
        for index, block in enumerate(self.decoder_blocks):
            hidden = block(hidden)
            if index < len(self.decoder_blocks) - 1:
                hidden = self.upsamples[upsample_index](hidden)
                upsample_index += 1
        return self.output(hidden)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(inputs))


class SceneEncoder(nn.Module):
    def __init__(
        self, input_channels: int, channels: list[int], scene_dim: int, spatial_dim: int
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = input_channels
        for channel in channels:
            layers.extend(
                [nn.Conv2d(previous, channel, 4, 2, 1), nn.GroupNorm(_groups(channel), channel), nn.SiLU()]
            )
            previous = channel
        self.network = nn.Sequential(*layers)
        self.spatial_projection = nn.Conv2d(channels[-1], spatial_dim, 1)
        self.descriptor = nn.Linear(channels[-1], scene_dim)

    def forward(self, scene: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.network(scene)
        spatial = self.spatial_projection(features)
        descriptor = self.descriptor(features.mean(dim=(-2, -1)))
        return spatial, descriptor


def normalized_fourier_features(tx_xy: torch.Tensor, height: int, width: int, bands: int) -> torch.Tensor:
    scale = tx_xy.new_tensor([max(width - 1, 1), max(height - 1, 1)])
    normalized = 2.0 * tx_xy / scale - 1.0
    features = [normalized]
    for band in range(bands):
        angle = (2**band) * math.pi * normalized
        features.extend([torch.sin(angle), torch.cos(angle)])
    return torch.cat(features, dim=1)


def transmitter_heatmap(
    tx_xy: torch.Tensor,
    source_height: int,
    source_width: int,
    target_height: int,
    target_width: int,
    sigma_px: float,
) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.linspace(0, source_height - 1, target_height, device=tx_xy.device, dtype=tx_xy.dtype),
        torch.linspace(0, source_width - 1, target_width, device=tx_xy.device, dtype=tx_xy.dtype),
        indexing="ij",
    )
    distance_sq = (xx[None] - tx_xy[:, 0, None, None]).square() + (
        yy[None] - tx_xy[:, 1, None, None]
    ).square()
    return torch.exp(-distance_sq / (2.0 * sigma_px**2)).unsqueeze(1)


class ConditionEncoder(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        data = config["data"]
        model = config["model"]
        scene_config = model["scene_encoder"]
        condition_config = model["conditioning"]
        self.fourier_bands = int(condition_config["fourier_bands"])
        self.sigma_px = float(data["tx_heatmap_sigma_px"])
        self.scene_encoder = SceneEncoder(
            int(data["scene_channels"]),
            list(scene_config["channels"]),
            int(scene_config["scene_dim"]),
            int(scene_config["spatial_dim"]),
        )
        coordinate_dim = 2 + 4 * self.fourier_bands
        vector_dim = coordinate_dim + int(scene_config["scene_dim"])
        output_dim = int(condition_config["film_dim"])
        if condition_config["type"] == "quantum":
            q = condition_config["quantum"]
            self.conditioner = QuantumConditioner(
                vector_dim,
                output_dim,
                qubits=int(q["qubits"]),
                layers=int(q["reupload_layers"]),
                hidden_dim=int(q["hidden_dim"]),
                output_hidden_dim=int(q["output_hidden_dim"]),
                shots=q.get("shots"),
                depolarizing_probability=float(q.get("depolarizing_probability", 0.0)),
            )
        elif condition_config["type"] == "classical":
            self.conditioner = ClassicalConditioner(
                vector_dim,
                output_dim,
                hidden_dim=int(condition_config["classical"]["hidden_dim"]),
            )
        else:
            raise ValueError(f"Unknown conditioner type: {condition_config['type']}")

    def forward(
        self, scene: torch.Tensor, tx_xy: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        spatial, descriptor = self.scene_encoder(scene)
        height, width = scene.shape[-2:]
        coordinate = normalized_fourier_features(tx_xy, height, width, self.fourier_bands)
        vector_condition = torch.cat([coordinate, descriptor], dim=1)
        global_condition = self.conditioner(vector_condition)
        heatmap = transmitter_heatmap(
            tx_xy,
            height,
            width,
            spatial.shape[-2],
            spatial.shape[-1],
            self.sigma_px,
        )
        return torch.cat([spatial, heatmap], dim=1), coordinate, global_condition


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.dimension = dimension
        self.projection = nn.Sequential(
            nn.Linear(dimension, dimension * 2), nn.SiLU(), nn.Linear(dimension * 2, dimension)
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        frequency = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        phase = timesteps.float()[:, None] * frequency[None]
        embedding = torch.cat([torch.sin(phase), torch.cos(phase)], dim=1)
        if embedding.shape[1] < self.dimension:
            embedding = functional.pad(embedding, (0, 1))
        return self.projection(embedding)


class ConditionalResidualBlock(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, condition_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(input_channels), input_channels)
        self.conv1 = nn.Conv2d(input_channels, output_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(output_channels), output_channels)
        self.film = nn.Linear(condition_dim, 2 * output_channels)
        self.conv2 = nn.Conv2d(output_channels, output_channels, 3, padding=1)
        self.skip = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv2d(input_channels, output_channels, 1)
        )

    def forward(self, inputs: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(functional.silu(self.norm1(inputs)))
        scale, shift = self.film(condition).chunk(2, dim=1)
        hidden = self.norm2(hidden) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        hidden = self.conv2(functional.silu(hidden))
        return hidden + self.skip(inputs)


class SelfAttention2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.output = nn.Conv2d(channels, channels, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = inputs.shape
        q, k, v = self.qkv(self.norm(inputs)).chunk(3, dim=1)
        q = q.flatten(2).transpose(1, 2)
        k = k.flatten(2)
        v = v.flatten(2).transpose(1, 2)
        attention = torch.softmax(torch.bmm(q, k) / math.sqrt(channels), dim=-1)
        hidden = torch.bmm(attention, v).transpose(1, 2).reshape(batch, channels, height, width)
        return inputs + self.output(hidden)


class LatentUNet(nn.Module):
    def __init__(
        self,
        latent_channels: int,
        spatial_channels: int,
        base_channels: int,
        channel_mult: list[int],
        num_res_blocks: int,
        attention_resolutions: list[int],
        latent_resolution: int,
        time_dim: int,
        coordinate_dim: int,
        global_condition_dim: int,
    ) -> None:
        super().__init__()
        widths = [base_channels * multiplier for multiplier in channel_mult]
        condition_dim = time_dim + coordinate_dim + global_condition_dim
        self.time_embedding = SinusoidalTimeEmbedding(time_dim)
        self.input = nn.Conv2d(latent_channels + spatial_channels, widths[0], 3, padding=1)
        self.spatial_projections = nn.ModuleList(
            [nn.Conv2d(spatial_channels, width, 1) for width in widths]
        )
        self.down_blocks = nn.ModuleList()
        self.down_attentions = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for level, width in enumerate(widths):
            blocks = nn.ModuleList(
                [ConditionalResidualBlock(width, width, condition_dim) for _ in range(num_res_blocks)]
            )
            resolution = latent_resolution // (2**level)
            attentions = nn.ModuleList(
                [
                    SelfAttention2d(width)
                    if resolution in attention_resolutions
                    else nn.Identity()
                    for _ in range(num_res_blocks)
                ]
            )
            self.down_blocks.append(blocks)
            self.down_attentions.append(attentions)
            if level < len(widths) - 1:
                self.downsamples.append(nn.Conv2d(width, widths[level + 1], 4, 2, 1))

        self.middle1 = ConditionalResidualBlock(widths[-1], widths[-1], condition_dim)
        self.middle_attention = SelfAttention2d(widths[-1])
        self.middle2 = ConditionalResidualBlock(widths[-1], widths[-1], condition_dim)

        self.up_blocks = nn.ModuleList()
        self.up_attentions = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for reverse_index, level in enumerate(reversed(range(len(widths)))):
            width = widths[level]
            blocks = nn.ModuleList()
            attentions = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ConditionalResidualBlock(width + width, width, condition_dim))
                resolution = latent_resolution // (2**level)
                attentions.append(
                    SelfAttention2d(width) if resolution in attention_resolutions else nn.Identity()
                )
            self.up_blocks.append(blocks)
            self.up_attentions.append(attentions)
            if level > 0:
                self.upsamples.append(nn.ConvTranspose2d(width, widths[level - 1], 4, 2, 1))
        self.output = nn.Sequential(
            nn.GroupNorm(_groups(widths[0]), widths[0]),
            nn.SiLU(),
            nn.Conv2d(widths[0], latent_channels, 3, padding=1),
        )

    def forward(
        self,
        latent: torch.Tensor,
        timesteps: torch.Tensor,
        spatial_condition: torch.Tensor,
        coordinate_condition: torch.Tensor,
        global_condition: torch.Tensor,
    ) -> torch.Tensor:
        time = self.time_embedding(timesteps)
        condition = torch.cat([time, coordinate_condition, global_condition], dim=1)
        hidden = self.input(torch.cat([latent, spatial_condition], dim=1))
        skips = []
        for level, (blocks, attentions) in enumerate(zip(self.down_blocks, self.down_attentions)):
            spatial = functional.interpolate(
                spatial_condition, size=hidden.shape[-2:], mode="bilinear", align_corners=False
            )
            hidden = hidden + self.spatial_projections[level](spatial)
            for block, attention in zip(blocks, attentions):
                hidden = block(hidden, condition)
                hidden = attention(hidden)
                skips.append(hidden)
            if level < len(self.downsamples):
                hidden = self.downsamples[level](hidden)

        hidden = self.middle1(hidden, condition)
        hidden = self.middle_attention(hidden)
        hidden = self.middle2(hidden, condition)

        upsample_index = 0
        for reverse_index, (blocks, attentions) in enumerate(zip(self.up_blocks, self.up_attentions)):
            for block, attention in zip(blocks, attentions):
                skip = skips.pop()
                hidden = block(torch.cat([hidden, skip], dim=1), condition)
                hidden = attention(hidden)
            if reverse_index < len(self.upsamples):
                hidden = self.upsamples[upsample_index](hidden)
                upsample_index += 1
        return self.output(hidden)
