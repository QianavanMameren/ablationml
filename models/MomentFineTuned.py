"""Fine-tuned MOMENT: partial fine-tuning of the pretrained MOMENT encoder on STD vs NO-STD.

The last `n_unfrozen_blocks` transformer blocks of the encoder (plus its final layer
norm) are trained together with a small classification head; the rest stays frozen.
After training, the head is dropped and the (now adapted) MOMENT embedding is used
as the feature vector, exactly like the frozen MomentModel.

Default is MOMENT-1-small (35M parameters, 8 blocks, 512 features) so it can be
trained on a laptop CPU; MOMENT-1-large is possible on a GPU.
"""

import torch
from torch import nn

from models.MomentModel import MomentModel
from models.training import train_binary


class _MomentClassifier(nn.Module):
    def __init__(self, moment, d_model, dropout=0.1):
        super().__init__()
        self.moment = moment
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x):    # x: (B, 512) -> (B,) logits
        emb = self.moment(x_enc=x.unsqueeze(1), input_mask=torch.ones_like(x)).embeddings
        return self.head(emb).squeeze(-1)


class MomentFineTuned(MomentModel):
    name = "MomentFineTuned"
    trainable = True

    def __init__(self, model_name="AutonLab/MOMENT-1-small", n_unfrozen_blocks=2, epochs=5,
                 batch_size=32, lr_encoder=1e-5, lr_head=1e-3, device=None, seed=0):
        # The pretrained model is (re)loaded in fit(), so every fold starts from the same weights
        self.model_name = model_name
        self.n_unfrozen_blocks = n_unfrozen_blocks
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr_encoder = lr_encoder
        self.lr_head = lr_head
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed

    def fit(self, egm, y, meta, val=None):
        """val = (egm_val, y_val, meta_val): the validation fold, used for early stopping."""
        torch.manual_seed(self.seed)
        self.model = self._load_pretrained()

        # Gradient checkpointing (on by default in momentfm) blocks gradients into the
        # unfrozen blocks when the frozen layers below them do not require gradients
        self.model.encoder.gradient_checkpointing = False

        # Unfreeze the last n blocks of the encoder
        encoder_params = []
        for module in list(self.model.encoder.block[-self.n_unfrozen_blocks:]) + [self.model.encoder.final_layer_norm]:
            for p in module.parameters():
                p.requires_grad = True
                encoder_params.append(p)

        net = _MomentClassifier(self.model, self.model.config.d_model)
        param_groups = [{"params": encoder_params, "lr": self.lr_encoder},
                        {"params": net.head.parameters(), "lr": self.lr_head}]
        x_val, y_val = (val[0].astype("float32"), val[1]) if val is not None else (None, None)
        train_binary(net, egm.astype("float32"), y, param_groups=param_groups, epochs=self.epochs,
                     batch_size=self.batch_size, patience=2, device=self.device, seed=self.seed,
                     x_val=x_val, y_val=y_val)
        return self
