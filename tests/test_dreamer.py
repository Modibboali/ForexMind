"""Focused DreamerV3 integration contracts for ForexMind."""

from __future__ import annotations

import numpy as np
import torch

from forexmind.dreamer.config import DreamerConfig
from forexmind.dreamer.networks import ForexObservationDecoder, ForexObservationEncoder
from forexmind.dreamer.replay import DreamerEpisode, EpisodeReplayBuffer
from forexmind.dreamer.trainer import DreamerTrainer
from forexmind.dreamer.world_model import DreamerWorldModel
from forexmind.environment.actions import ACTION_NAMES, exposure_from_index


def small_config() -> DreamerConfig:
    return DreamerConfig(
        feature_dim=32,
        rssm_hidden_dim=32,
        stochastic_groups=2,
        stochastic_classes=4,
        model_hidden_dim=32,
        market_hidden_dim=16,
        account_hidden_dim=8,
        time_hidden_dim=8,
        instrument_embedding_dim=4,
        reward_bins=11,
        imagination_horizon=3,
        batch_size=2,
        sequence_length=4,
    )


def test_structured_encoder_decoder_shapes() -> None:
    config = small_config()
    encoder = ForexObservationEncoder(config)
    decoder = ForexObservationDecoder(config)
    observations = torch.randn(2, 3, config.observation_dim)
    features = encoder(observations)
    assert features.shape == (2, 3, config.feature_dim)
    output = decoder(torch.randn(2, 3, config.latent_dim))
    assert output.market.shape == (2, 3, 64, 5)
    assert output.account.shape == (2, 3, 10)
    assert output.time.shape == (2, 3, 14)
    assert output.instrument.shape == (2, 3, 7)


def test_world_model_temporal_alignment_and_action_contract() -> None:
    config = small_config()
    world_model = DreamerWorldModel(config)
    observations = torch.randn(2, 5, config.observation_dim)
    actions = torch.randint(0, 10, (2, 4))
    result = world_model.observe(observations, actions)
    assert result["features"].shape == (2, 5, config.latent_dim)
    loss, _metrics, result = world_model.loss(
        observations,
        actions,
        torch.randn(2, 4),
        torch.zeros(2, 4, dtype=torch.bool),
    )
    assert torch.isfinite(loss)
    assert result["reward_logits"].shape == (2, 4, config.reward_bins)
    assert result["continuation_logits"].shape == (2, 4)


def test_actor_critic_update_and_checkpoint(tmp_path) -> None:
    config = small_config()
    episode = DreamerEpisode(
        observations=np.random.default_rng(1).normal(size=(6, config.observation_dim)).astype(np.float32),
        actions=np.arange(5, dtype=np.int64) % 10,
        rewards=np.zeros(5, dtype=np.float32),
        terminated=np.array([False, False, False, False, True]),
        truncated=np.zeros(5, dtype=bool),
    )
    replay = EpisodeReplayBuffer(sequence_length=4, seed=1)
    replay.add(episode)
    trainer = DreamerTrainer(config)
    metrics = trainer.update(replay.sample(2))
    assert np.isfinite(list(metrics.values())).all()
    checkpoint = tmp_path / "dreamer.pt"
    trainer.save(checkpoint)
    restored = DreamerTrainer(config)
    restored.load(checkpoint)
    assert restored.updates == 1
    with torch.no_grad():
        actions, _, _ = restored.actor.sample(torch.randn(32, config.latent_dim))
    assert int(actions.min()) >= 0 and int(actions.max()) <= 9


def test_episode_replay_never_crosses_boundaries() -> None:
    dim = DreamerConfig().observation_dim
    replay = EpisodeReplayBuffer(sequence_length=3, seed=4)
    for marker in (1.0, 2.0):
        replay.add(
            DreamerEpisode(
                np.full((5, dim), marker, dtype=np.float32),
                np.zeros(4, dtype=np.int64),
                np.zeros(4, dtype=np.float32),
                np.array([False, False, False, True]),
                np.zeros(4, dtype=bool),
            )
        )
    for _ in range(20):
        batch = replay.sample(8)
        for sequence in batch.observations:
            assert len(np.unique(sequence[:, 0])) == 1


def test_forexmind_action_order_is_unchanged() -> None:
    assert len(ACTION_NAMES) == 10
    assert ACTION_NAMES == (
        "HOLD", "FLAT", "SHORT_100", "SHORT_75", "SHORT_50", "SHORT_25",
        "LONG_25", "LONG_50", "LONG_75", "LONG_100",
    )
    assert exposure_from_index(0) is None
    assert exposure_from_index(9) == 1.0
