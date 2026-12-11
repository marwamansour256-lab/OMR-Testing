from typing import Any

import torch
from torch import nn

from homr.transformer.configs import Config
from homr.transformer.vocabulary import EncodedSymbol
from training.architecture.transformer.decoder import get_decoder
from training.architecture.transformer.encoder import get_encoder


class TrOMR(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.encoder = get_encoder(config)
        self.decoder = get_decoder(config)
        self.config = config

    def eval_mode(self) -> None:
        self.decoder.eval()
        self.encoder.eval()

    def forward(
        self,
        inputs: torch.Tensor,
        rhythms: torch.Tensor,
        pitchs: torch.Tensor,
        lifts: torch.Tensor,
        articulations: torch.Tensor,
        slurs: torch.Tensor,
        positions: torch.Tensor,
        mask: torch.Tensor,
        sampling_prob: float = 1.0,
        **kwargs: Any,
    ) -> Any:
        context = self.encoder(inputs)
        loss = self.decoder(
            rhythms=rhythms,
            pitchs=pitchs,
            lifts=lifts,
            articulations=articulations,
            slurs=slurs,
            positions=positions,
            context=context,
            mask=mask,
            sampling_prob=sampling_prob,
            **kwargs,
        )
        return loss

    @torch.no_grad()
    def generate(self, x: torch.Tensor) -> list[EncodedSymbol]:
        start_token = torch.tensor([[1]], dtype=torch.long, device=x.device)
        nonote_token = torch.tensor([[0]], dtype=torch.long, device=x.device)

        context = self.encoder(x)
        out = self.decoder.generate(start_token, nonote_token, context=context)

        return out

    def freeze_decoder(self) -> None:
        """Freeze all decoder parameters to prevent updates during training."""
        for param in self.decoder.parameters():
            param.requires_grad = False

    def freeze_encoder(self) -> None:
        """Freeze all encoder parameters to prevent updates during training."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def freeze_backbone(self) -> None:
        """Freeze only the encoder backbone."""
        if hasattr(self.encoder, "freeze_backbone"):
            self.encoder.freeze_backbone()

    def unfreeze_backbone(self) -> None:
        """Unfreeze the encoder backbone."""
        if hasattr(self.encoder, "unfreeze_backbone"):
            self.encoder.unfreeze_backbone()

    def unfreeze_lift_decoder(self) -> None:
        for param in self.decoder.net.lift_emb.parameters():
            param.requires_grad = True
        for param in self.decoder.net.to_logits_lift.parameters():
            param.requires_grad = True

    def unfreeze_key_decoder(self) -> None:
        for layer in (self.decoder.net.rhythm_emb, self.decoder.net.to_logits_rhythm):
            for param in layer.parameters():
                param.requires_grad = True


# Accidental (lift) layers that grow when tokens are added to the END of the lift vocabulary.
LIFT_LAYERS = (
    "decoder.net.lift_emb.emb.weight",
    "decoder.net.to_logits_lift.weight",
    "decoder.net.to_logits_lift.bias",
)
# Each new lift token starts as a copy of the most similar old one: half-flat <- flat, half-sharp <- sharp.
NEW_LIFT_STARTS_FROM = {"hb": "b", "h#": "#"}
# New output rows start this much below their source row, so before training the model still
# prefers the old token (its predictions are unchanged) until it learns the new symbol.
NEW_LIFT_BIAS_OFFSET = -2.0


def expand_lift_layers(
    checkpoint: dict[str, torch.Tensor], model: nn.Module, lift_vocab: dict[str, int]
) -> list[str]:
    """Resize the old accidental layers to the new vocabulary size: old rows are copied unchanged,
    only the rows of new tokens are initialised. Returns the names of the layers that were expanded.
    load_state_dict(strict=False) cannot do this: it still fails on a size mismatch."""
    target = model.state_dict()
    expanded = []
    for name in LIFT_LAYERS:
        old = checkpoint[name]
        new_shape = target[name].shape
        if old.shape == new_shape:
            continue
        if old.shape[1:] != new_shape[1:] or old.shape[0] > new_shape[0]:
            raise ValueError(f"{name}: cannot grow {tuple(old.shape)} into {tuple(new_shape)}")
        grown = torch.empty(new_shape, dtype=old.dtype, device=old.device)
        grown[: old.shape[0]] = old  # every existing token keeps its exact weights
        for token, source in NEW_LIFT_STARTS_FROM.items():
            row = lift_vocab[token]
            if row < old.shape[0]:
                raise ValueError(f"New token {token} has id {row}, inside the old vocabulary")
            grown[row] = old[lift_vocab[source]]
            if name.endswith("to_logits_lift.bias"):
                grown[row] += NEW_LIFT_BIAS_OFFSET
        checkpoint[name] = grown
        expanded.append(name)
    return expanded


RHYTHM_LAYERS = ('decoder.net.rhythm_emb.emb.weight',
                 'decoder.net.to_logits_rhythm.weight', 'decoder.net.to_logits_rhythm.bias')


def expand_key_layers(checkpoint, model, rhythm_vocab):
    from homr.microtonal_keys import key_entries
    from homr.transformer.vocabulary import MICROTONAL_KEY_SIGNATURES
    target = model.state_dict()
    expanded = []
    for name in RHYTHM_LAYERS:
        old = checkpoint[name]
        shape = target[name].shape
        if old.shape == shape:
            continue
        if old.shape[1:] != shape[1:] or old.shape[0] > shape[0]:
            raise ValueError(f'Cannot expand key layer {name}: {old.shape} -> {shape}')
        grown = old.new_empty(shape)
        grown[:old.shape[0]] = old
        covered = set(range(old.shape[0]))
        for token in MICROTONAL_KEY_SIGNATURES:
            if token not in rhythm_vocab or rhythm_vocab[token] < old.shape[0]:
                continue
            entries = key_entries(token)
            fifths = -len(entries) if all(v < 0 for _, v, _ in entries) else len(entries)
            source = rhythm_vocab[f'keySignature_{fifths}']
            row = rhythm_vocab[token]
            grown[row] = old[source]
            if name.endswith('.bias'):
                grown[row] -= 2.0
            covered.add(row)
        if len(covered) != shape[0]:
            raise ValueError('Some new rhythm tokens have no initialization rule')
        checkpoint[name] = grown
        expanded.append(name)
    # Key tokens are non-note symbols in the decoder's consistency mask.
    name = 'decoder.note_mask'
    if name in checkpoint and checkpoint[name].shape != target[name].shape:
        old = checkpoint[name]
        if old.ndim != 1 or old.shape[0] > target[name].shape[0]:
            raise ValueError('Cannot resize the decoder note mask')
        grown = old.new_zeros(target[name].shape)
        grown[:old.shape[0]] = old
        checkpoint[name] = grown
        expanded.append(name)
    return expanded


def load_model(config: Config) -> TrOMR:
    """Load model from checkpoint."""
    model = TrOMR(config)
    checkpoint_path = config.filepaths.checkpoint
    if checkpoint_path.endswith(".safetensors"):
        import safetensors  # noqa: PLC0415

        tensors = {}
        with safetensors.safe_open(checkpoint_path, framework="pt", device=0) as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tensors = torch.load(checkpoint_path, map_location=device, weights_only=True)
    expanded = expand_lift_layers(tensors, model, config.lift_vocab)
    if expanded:
        print("Expanded accidental layers for new tokens:", expanded)
    expanded_keys = expand_key_layers(tensors, model, config.vocab.rhythm)
    if expanded_keys:
        print('Expanded key-signature layers:', expanded_keys)
    result = model.load_state_dict(tensors, strict=False)
    if result.missing_keys or result.unexpected_keys:
        # strict=False would otherwise hide weights that were not loaded
        raise ValueError(
            f"Checkpoint mismatch: missing {result.missing_keys}, unexpected {result.unexpected_keys}"
        )
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return model
