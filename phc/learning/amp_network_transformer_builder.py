from learning.amp_network_builder import AMPBuilder
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=32):
        super().__init__()

        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, :x.shape[1], :]


class AMPTransformerBuilder(AMPBuilder):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        return

    def build(self, name, **kwargs):
        net = AMPTransformerBuilder.Network(self.params, **kwargs)
        return net

    class Network(AMPBuilder.Network):
        def __init__(self, params, **kwargs):
            self.self_obs_size = kwargs.get("self_obs_size", 0)
            self.task_obs_size = kwargs.get("task_obs_size", 0)
            self.task_obs_size_detail = kwargs.get("task_obs_size_detail", {})

            transformer_cfg = params.get("transformer", {})
            self.num_traj_samples = int(self.task_obs_size_detail.get("num_traj_samples", transformer_cfg.get("seq_len", 4)))
            kwargs["input_shape"] = (self.self_obs_size + self.task_obs_size,) if self.task_obs_size > 0 else kwargs["input_shape"]
            input_shape = kwargs["input_shape"][0]

            super().__init__(params, **kwargs)

            if self.has_rnn:
                raise ValueError("amp_transformer is an actor-side Transformer encoder and does not support PHC RNN configs.")

            self.seq_len = int(transformer_cfg.get("seq_len", self.num_traj_samples))
            if self.seq_len <= 0:
                raise ValueError("Transformer sequence length must be positive.")

            if self.self_obs_size > 0 and self.task_obs_size > 0:
                if self.task_obs_size % self.seq_len != 0:
                    raise ValueError(f"Task observation size {self.task_obs_size} is not divisible by Transformer seq_len {self.seq_len}.")
                self.task_token_size = self.task_obs_size // self.seq_len
                token_input_size = self.self_obs_size + self.task_token_size
            else:
                if input_shape % self.seq_len != 0:
                    raise ValueError(f"Observation size {input_shape} is not divisible by Transformer seq_len {self.seq_len}.")
                self.task_token_size = input_shape // self.seq_len
                token_input_size = self.task_token_size

            d_model = int(transformer_cfg.get("d_model", self.units[-1]))
            nhead = int(transformer_cfg.get("nhead", 4))
            dim_feedforward = int(transformer_cfg.get("dim_feedforward", 512))
            num_layers = int(transformer_cfg.get("num_layers", 3))
            dropout = float(transformer_cfg.get("dropout", 0.0))
            activation = transformer_cfg.get("activation", "gelu")
            self.pooling = transformer_cfg.get("pooling", "token")
            self.token_index = int(transformer_cfg.get("token_index", 1 if self.seq_len > 1 else 0))
            self.token_index = min(max(self.token_index, 0), self.seq_len - 1)

            self.actor_mlp = nn.Identity()
            self.token_embedding = nn.Linear(token_input_size, d_model)
            self.positional_encoding = SinusoidalPositionalEncoding(d_model=d_model, max_len=max(self.seq_len, 32))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
                batch_first=True,
            )
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

            if d_model != self.units[-1]:
                self.actor_out = nn.Linear(d_model, self.units[-1])
            else:
                self.actor_out = nn.Identity()

        def _build_actor_tokens(self, obs):
            if self.self_obs_size > 0 and self.task_obs_size > 0:
                self_obs = obs[:, :self.self_obs_size]
                task_obs = obs[:, self.self_obs_size:self.self_obs_size + self.task_obs_size]
                task_tokens = task_obs.reshape(obs.shape[0], self.seq_len, self.task_token_size)
                self_tokens = self_obs.unsqueeze(1).expand(-1, self.seq_len, -1)
                return torch.cat([self_tokens, task_tokens], dim=-1)

            return obs.reshape(obs.shape[0], self.seq_len, self.task_token_size)

        def eval_actor(self, obs_dict):
            obs = obs_dict["obs"]
            tokens = self._build_actor_tokens(obs)
            a_out = self.token_embedding(tokens)
            a_out = self.positional_encoding(a_out)
            a_out = self.transformer_encoder(a_out)

            if self.pooling == "mean":
                a_out = a_out.mean(dim=1)
            else:
                a_out = a_out[:, self.token_index]
            a_out = self.actor_out(a_out)

            if self.is_discrete:
                logits = self.logits(a_out)
                return logits

            if self.is_multi_discrete:
                logits = [logit(a_out) for logit in self.logits]
                return logits

            if self.is_continuous:
                mu = self.mu_act(self.mu(a_out))
                if self.space_config["fixed_sigma"]:
                    sigma = mu * 0.0 + self.sigma_act(self.sigma)
                else:
                    sigma = self.sigma_act(self.sigma(a_out))
                return mu, sigma
            return

        def get_actor_paramters(self):
            return (
                list(self.token_embedding.parameters())
                + list(self.transformer_encoder.parameters())
                + list(self.actor_out.parameters())
                + list(self.mu.parameters())
            )
