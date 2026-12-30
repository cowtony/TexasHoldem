"""Production DeepFM + Actor-Critic neural network for Heads-Up NLHE.

See `docs/index.html` for interactive model architecture diagrams and exact tensor shapes.
"""

from pathlib import Path
import torch
from torch import nn

from poker_ai.engine.holdem import NUM_ACTIONS
from poker_ai.features.state_encoder import (
    DENSE_DIM,
    DENSE_FEATURE_NAMES,
    SLOT_NAMES,
    SLOT_SPEC,
    TOTAL_SPARSE_VOCAB,
)


NUM_SLOTS = len(SLOT_NAMES)
MASK_FILL_VALUE = -1e9


def current_feature_schema():
    """Schema fingerprint stored in checkpoints to block silent train/serving skew."""
    return {
        "slot_spec": [list(item) for item in SLOT_SPEC],
        "dense_features": list(DENSE_FEATURE_NAMES),
        "num_actions": NUM_ACTIONS,
    }


def batch_encoded_observations(encoded_list, device="cpu"):
    """Pack a non-empty sequence of EncodedObservation into batched PyTorch tensors."""
    if not encoded_list:
        raise ValueError("encoded_list must be non-empty")
    fids = torch.tensor([e.global_fids for e in encoded_list], dtype=torch.long, device=device)
    dense = torch.tensor([e.dense for e in encoded_list], dtype=torch.float32, device=device)
    mask = torch.tensor([e.legal_mask for e in encoded_list], dtype=torch.bool, device=device)
    return fids, dense, mask


class PokerNet(nn.Module):
    """Unified Sparse Embedding + FM Bi-Interaction + MLP + Policy/Value heads."""

    def __init__(self, emb_dim=16, hidden_dim=64):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.hidden_dim = int(hidden_dim)
        mlp_in_dim = (NUM_SLOTS + 1) * self.emb_dim + DENSE_DIM

        self.sparse_emb = nn.Embedding(TOTAL_SPARSE_VOCAB, self.emb_dim)
        nn.init.normal_(self.sparse_emb.weight, std=0.05)
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(self.hidden_dim, NUM_ACTIONS)
        self.value_head = nn.Linear(self.hidden_dim, 1)

    @property
    def device(self):
        return self.sparse_emb.weight.device

    def forward(self, global_fids, dense, legal_mask):
        """Return `(masked_logits [B, 6], value [B])`."""
        if global_fids.ndim != 2 or global_fids.size(1) != NUM_SLOTS:
            raise ValueError(f"Expected global_fids shape [B, {NUM_SLOTS}], got {tuple(global_fids.shape)}")
        if dense.ndim != 2 or dense.size(1) != DENSE_DIM:
            raise ValueError(f"Expected dense shape [B, {DENSE_DIM}], got {tuple(dense.shape)}")
        if legal_mask.ndim != 2 or legal_mask.size(1) != NUM_ACTIONS:
            raise ValueError(f"Expected legal_mask shape [B, {NUM_ACTIONS}], got {tuple(legal_mask.shape)}")
        if not legal_mask.any(dim=1).all().item():
            raise ValueError("Every sample in legal_mask must have at least one legal action")

        embs = self.sparse_emb(global_fids)
        fm_vec = 0.5 * (embs.sum(dim=1).pow(2) - embs.pow(2).sum(dim=1))
        flat_embs = embs.reshape(embs.size(0), -1)
        x = torch.cat([flat_embs, fm_vec, dense], dim=1)

        h = self.mlp(x)
        logits = self.policy_head(h)
        masked_logits = logits.masked_fill(~legal_mask, MASK_FILL_VALUE)
        value = self.value_head(h).squeeze(1)
        return masked_logits, value

    def select_action(self, encoded_obs, deterministic=False, temperature=1.0):
        """Single-observation inference on the model's current device."""
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        with torch.no_grad():
            fids, dense, mask = batch_encoded_observations([encoded_obs], device=self.device)
            masked_logits, value = self(fids, dense, mask)
            scaled_logits = masked_logits / float(temperature)
            # Re-apply mask fill after temperature scaling so illegal entries stay strictly suppressed.
            scaled_logits = scaled_logits.masked_fill(~mask, MASK_FILL_VALUE)
            probs = torch.softmax(scaled_logits, dim=-1)[0]
            if deterministic:
                action_id = int(probs.argmax().item())
            else:
                action_id = int(torch.distributions.Categorical(probs=probs).sample().item())
            return action_id, probs.tolist(), float(value[0].item())

    def save_checkpoint(self, path, metadata=None):
        """Atomically persist weights, architecture config, and feature schema."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_config": {
                "emb_dim": self.emb_dim,
                "hidden_dim": self.hidden_dim,
            },
            "feature_schema": current_feature_schema(),
            "state_dict": self.state_dict(),
            "metadata": dict(metadata or {}),
        }
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(dest)

    @classmethod
    def load_checkpoint(cls, path, map_location="cpu"):
        """Load a version-checked checkpoint and return `(model, metadata)`."""
        payload = torch.load(Path(path), map_location=map_location, weights_only=True)
        expected = current_feature_schema()
        if payload.get("feature_schema") != expected:
            raise ValueError(
                "Checkpoint feature_schema mismatch: refusing to load incompatible weights"
            )
        cfg = payload["model_config"]
        model = cls(emb_dim=cfg["emb_dim"], hidden_dim=cfg["hidden_dim"])
        model.load_state_dict(payload["state_dict"])
        model.to(map_location)
        return model, dict(payload.get("metadata") or {})
