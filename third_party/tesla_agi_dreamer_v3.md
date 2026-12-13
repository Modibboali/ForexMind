# Tesla-AGI DreamerV3 attribution

ForexMind's Dreamer integration follows the component contracts and
algorithmic structure of the public Tesla-AGI reference implementation:

<https://github.com/tesla-agi/Dreamer-v3>

The upstream repository is a compact PyTorch implementation organized around
the categorical RSSM, unimix and straight-through sampling, symlog/two-hot
heads, imagination, actor-critic losses, and episode replay. Its encoder and
decoder are image-specific for Crafter, so ForexMind implements new structured
market/account/time/instrument networks in `forexmind/dreamer/` rather than
copying those image layers. The ForexMind modules are original adaptations and
retain the upstream attribution here.

The upstream GitHub page did not expose a separate license file during the
integration audit. Verify the repository's current licensing terms before
redistributing copied upstream source; this repository does not vendor a
verbatim copy of the upstream files.
