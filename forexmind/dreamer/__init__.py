"""DreamerV3 for the structured ForexMind trading environment.

The implementation keeps the Tesla-AGI reference algorithmic contracts while
using a causal temporal encoder for ForexMind's ``64 x 5`` market window.
"""

from forexmind.dreamer.config import DreamerConfig
from forexmind.dreamer.networks import (
    ForexObservationDecoder,
    ForexObservationEncoder,
    ObservationParts,
)
from forexmind.dreamer.replay import DreamerBatch, DreamerEpisode, EpisodeReplayBuffer
from forexmind.dreamer.rssm import RSSMState, CategoricalRSSM
from forexmind.dreamer.world_model import DreamerWorldModel
from forexmind.dreamer.actor import DreamerActor
from forexmind.dreamer.critic import DreamerCritic
from forexmind.dreamer.trainer import DreamerTrainer
from forexmind.dreamer.policy import DreamerAgent
from forexmind.dreamer.collector import ForexMindDreamerCollector, ParallelDreamerCollector

__all__ = [
    "CategoricalRSSM",
    "DreamerActor",
    "DreamerConfig",
    "DreamerCritic",
    "DreamerAgent",
    "DreamerBatch",
    "DreamerEpisode",
    "DreamerTrainer",
    "DreamerWorldModel",
    "EpisodeReplayBuffer",
    "ForexMindDreamerCollector",
    "ParallelDreamerCollector",
    "ForexObservationDecoder",
    "ForexObservationEncoder",
    "ObservationParts",
    "RSSMState",
]
