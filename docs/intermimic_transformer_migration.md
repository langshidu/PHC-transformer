# InterMimic-style Transformer Actor

This branch adds an optional actor-side Transformer encoder for PHC imitation policies. The design follows the InterMimic student policy idea: build a short reference-motion sequence, encode it with a Transformer, and use the encoded token to predict the continuous action mean.

## What changed

- `phc.learning.amp_network_transformer_builder.AMPTransformerBuilder` adds an `amp_transformer` network.
- `phc.env.tasks.humanoid_im.HumanoidIm` accepts `env.transformerRefOffsets`, a list of frame offsets used for non-uniform reference sampling.
- `phc/run_hydra.py` and `phc/run.py` register the new network builder.
- `phc/data/cfg/env/env_im_transformer.yaml` and `phc/data/cfg/learning/im_transformer.yaml` provide a ready Hydra setup.

## Observation layout

With `transformerRefOffsets: [0, 1, 4, 16]`, PHC samples four reference states at the current frame, one frame ahead, four frames ahead, and sixteen frames ahead. The task observation is reshaped into four reference tokens. The current humanoid self observation is repeated and concatenated to each token:

```text
token_i = concat(self_obs, ref_obs_at_offset_i)
```

The token sequence is embedded to `d_model`, receives sinusoidal positional encoding, and passes through a 3-layer Transformer encoder. By default, the policy reads token index 1, matching the short-horizon control target while still attending to the current and farther-future references.

## Hydra usage

```bash
python phc/run_hydra.py \
  learning=im_transformer \
  env=env_im_transformer \
  robot=smpl_humanoid \
  env.motion_file=sample_data/amass_isaac_standing_upright_slim.pkl \
  exp_name=phc_transformer
```

Useful overrides:

```bash
env.transformerRefOffsets=[0,1,4,16]
learning.params.network.transformer.token_index=1
learning.params.network.transformer.pooling=mean
learning.params.network.transformer.d_model=512
```

## Notes

The Transformer only replaces the actor feature extractor. The critic, AMP discriminator, PPO/AMP losses, reward function, and reset logic remain PHC-native. Existing `amp`, `amp_pnn`, and `amp_mcp` configs are unchanged.
