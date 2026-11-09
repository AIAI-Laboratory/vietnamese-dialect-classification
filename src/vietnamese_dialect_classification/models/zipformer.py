"""VietASR / Icefall Zipformer encoder wrapper and audio classification model."""

import inspect
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchaudio
from huggingface_hub import hf_hub_download
from torch import Tensor
from transformers import BatchFeature
from transformers.feature_extraction_utils import FeatureExtractionMixin
from transformers.modeling_outputs import SequenceClassifierOutput

from vietnamese_dialect_classification.utils.env import get_hf_token

logger = logging.getLogger(__name__)


def make_pad_mask(lengths: Tensor, max_len: int | None = None) -> Tensor:
    """Create a boolean padding mask where True indicates padded positions.

    Args:
        lengths: 1D tensor of valid sequence lengths of shape (batch_size,).
        max_len: Optional explicit maximum sequence length.

    Returns:
        Boolean tensor of shape (batch_size, max_len) where True marks padding.
    """
    total_len = int(max_len) if max_len is not None else int(lengths.max().item())
    seq_range = torch.arange(total_len, device=lengths.device).unsqueeze(0)
    return seq_range >= lengths.unsqueeze(1)


def masked_mean_pooling(hidden_states: Tensor, lengths: Tensor) -> Tensor:
    """Compute mask-aware mean pooling over temporal frames.

    Args:
        hidden_states: Encoder frame representations of shape (batch_size, time_steps, dim).
        lengths: Valid frame counts per sample of shape (batch_size,).

    Returns:
        Pooled utterance embeddings of shape (batch_size, dim).
    """
    max_len = hidden_states.size(1)
    valid_mask = ~make_pad_mask(lengths.to(hidden_states.device), max_len=max_len)
    mask_float = valid_mask.unsqueeze(-1).to(hidden_states.dtype)
    summed = (hidden_states * mask_float).sum(dim=1)
    denom = lengths.to(hidden_states.device, dtype=hidden_states.dtype).clamp(min=1.0).unsqueeze(-1)
    return summed / denom


class ZipformerFeatureExtractor(FeatureExtractionMixin):
    """Kaldi-compatible 80-dim log-Mel filterbank extractor for Zipformer models.

    Attributes:
        sampling_rate: Target audio sampling rate in Hz (default 16000).
        num_mel_bins: Number of triangular Mel frequency bins (default 80).
        frame_length_ms: Frame length in milliseconds (default 25.0).
        frame_shift_ms: Frame shift in milliseconds (default 10.0).
        dither: Dithering constant (0.0 for deterministic extraction).
        snip_edges: Whether to snip end-of-utterance edges.
    """

    model_input_names = ["input_values", "feature_lengths"]

    def __init__(
        self,
        sampling_rate: int = 16000,
        num_mel_bins: int = 80,
        frame_length_ms: float = 25.0,
        frame_shift_ms: float = 10.0,
        dither: float = 0.0,
        snip_edges: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the Zipformer fbank feature extractor.

        Args:
            sampling_rate: Audio sampling rate in Hz.
            num_mel_bins: Number of Mel filterbank bins.
            frame_length_ms: Window length in milliseconds.
            frame_shift_ms: Hop length in milliseconds.
            dither: Amount of dithering applied to waveform.
            snip_edges: Kaldi snip_edges flag.
            **kwargs: Additional keyword arguments passed to FeatureExtractionMixin.
        """
        super().__init__(**kwargs)
        self.sampling_rate = sampling_rate
        self.num_mel_bins = num_mel_bins
        self.frame_length_ms = frame_length_ms
        self.frame_shift_ms = frame_shift_ms
        self.dither = dither
        self.snip_edges = snip_edges

    def _extract_single_fbank(self, waveform: np.ndarray | Tensor) -> Tensor:
        """Compute 80-dim Kaldi fbank features for a single 1D waveform.

        Args:
            waveform: 1D audio waveform array or tensor.

        Returns:
            2D float32 tensor of shape (num_frames, num_mel_bins).
        """
        if isinstance(waveform, np.ndarray):
            wav_tensor = torch.from_numpy(waveform).to(torch.float32)
        else:
            wav_tensor = waveform.detach().cpu().to(torch.float32)

        if wav_tensor.ndim == 1:
            wav_tensor = wav_tensor.unsqueeze(0)

        # Ensure minimum length of 1 frame (25ms = 400 samples at 16kHz)
        min_samples = int(self.sampling_rate * (self.frame_length_ms / 1000.0))
        if wav_tensor.size(-1) < min_samples:
            pad_amount = min_samples - wav_tensor.size(-1)
            wav_tensor = torch.nn.functional.pad(wav_tensor, (0, pad_amount))

        fbank = torchaudio.compliance.kaldi.fbank(
            wav_tensor,
            num_mel_bins=self.num_mel_bins,
            sample_frequency=float(self.sampling_rate),
            frame_length=self.frame_length_ms,
            frame_shift=self.frame_shift_ms,
            dither=self.dither,
            snip_edges=self.snip_edges,
            energy_floor=1e-10,
        )
        return fbank

    def __call__(
        self,
        raw_speech: np.ndarray | list[np.ndarray] | list[Tensor],
        sampling_rate: int | None = None,
        padding: bool | str = "longest",
        max_length: int | None = None,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> BatchFeature:
        """Extract and pad Fbank features for a batch of raw waveforms.

        Args:
            raw_speech: Single waveform or list of 1D waveforms.
            sampling_rate: Sampling rate of input waveforms.
            padding: Padding strategy ('longest', 'max_length', or True).
            max_length: Optional maximum number of frames after padding/truncation.
            return_tensors: Tensor format ('pt' for PyTorch tensors).
            **kwargs: Additional keyword arguments for compatibility.

        Returns:
            BatchFeature containing 'input_values' of shape (B, T, F) and
            'feature_lengths' of shape (B,).
        """
        if isinstance(raw_speech, (np.ndarray, Tensor)) and raw_speech.ndim == 1:
            speech_list: list[np.ndarray | Tensor] = [raw_speech]
        else:
            speech_list = list(raw_speech)

        fbanks: list[Tensor] = []
        lengths: list[int] = []

        for wav in speech_list:
            feat = self._extract_single_fbank(wav)
            if max_length is not None and feat.size(0) > max_length:
                feat = feat[:max_length]
            fbanks.append(feat)
            lengths.append(int(feat.size(0)))

        target_len = max(lengths) if lengths else 0
        if padding == "max_length" and max_length is not None:
            target_len = max_length

        batch_size = len(fbanks)
        padded = torch.zeros(
            (batch_size, target_len, self.num_mel_bins),
            dtype=torch.float32,
        )
        for idx, feat in enumerate(fbanks):
            padded[idx, : feat.size(0), :] = feat

        feature_lengths = torch.tensor(lengths, dtype=torch.long)

        data: dict[str, Any] = {
            "input_values": padded,
            "feature_lengths": feature_lengths,
        }
        return BatchFeature(data=data, tensor_type=return_tensors)

    def to_dict(self) -> dict[str, Any]:
        """Serialize extractor configuration to a dictionary."""
        return {
            "feature_extractor_type": "ZipformerFeatureExtractor",
            "sampling_rate": self.sampling_rate,
            "num_mel_bins": self.num_mel_bins,
            "frame_length_ms": self.frame_length_ms,
            "frame_shift_ms": self.frame_shift_ms,
            "dither": self.dither,
            "snip_edges": self.snip_edges,
        }

    def save_pretrained(self, save_directory: str | Path, **kwargs: Any) -> list[str]:
        """Save feature extractor configuration to directory.

        Args:
            save_directory: Directory where preprocessor_config.json will be written.
            **kwargs: Unused extra arguments for HF Trainer compatibility.

        Returns:
            List containing the path to the saved config file.
        """
        save_dir = Path(save_directory)
        save_dir.mkdir(parents=True, exist_ok=True)
        config_path = save_dir / "preprocessor_config.json"
        with open(config_path, "w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=2)
        return [str(config_path)]

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        **kwargs: Any,
    ) -> "ZipformerFeatureExtractor":
        """Instantiate feature extractor from a directory or defaults.

        Args:
            pretrained_model_name_or_path: Local directory path or HF repo ID.
            **kwargs: Optional override parameters.

        Returns:
            Configured ZipformerFeatureExtractor instance.
        """
        path = Path(pretrained_model_name_or_path)
        config_file = path / "preprocessor_config.json"
        if config_file.exists():
            with open(config_file, encoding="utf-8") as file:
                data = json.load(file)
            data.pop("feature_extractor_type", None)
            data.update(kwargs)
            return cls(**data)
        return cls(**kwargs)


class ZipformerEncoderWrapper(nn.Module):
    """Wrapper normalizing Icefall / VietASR Zipformer encoder interfaces.

    Supports both:
    1. Exported TorchScript `EncoderModel` (`encoder(x, x_lens) -> (out, out_lens)`).
    2. Separate `encoder_embed` + `encoder(x, x_lens, src_key_padding_mask)` modules.
    """

    def __init__(
        self,
        encoder: nn.Module,
        encoder_embed: nn.Module | None = None,
    ) -> None:
        """Initialize the encoder wrapper.

        Args:
            encoder: Zipformer encoder module or TorchScript EncoderModel.
            encoder_embed: Optional Conv2dSubsampling frontend if not bundled in encoder.
        """
        super().__init__()
        self.encoder = encoder
        self.encoder_embed = encoder_embed

    def forward(self, features: Tensor, feature_lengths: Tensor) -> tuple[Tensor, Tensor]:
        """Run acoustic features through the Zipformer encoder.

        Args:
            features: Padded Fbank tensor of shape (batch_size, num_frames, num_mel_bins).
            feature_lengths: Valid frame lengths of shape (batch_size,).

        Returns:
            Tuple of (encoder_out, encoder_out_lens) where encoder_out has shape
            (batch_size, encoded_frames, encoder_dim).
        """
        if self.encoder_embed is not None:
            x, x_lens = self.encoder_embed(features, feature_lengths)
            src_key_padding_mask = make_pad_mask(x_lens)
            x = x.permute(1, 0, 2)
            encoder_out, encoder_out_lens = self.encoder(x, x_lens, src_key_padding_mask)
            encoder_out = encoder_out.permute(1, 0, 2)
            return encoder_out, encoder_out_lens

        out = self.encoder(features, feature_lengths)
        if isinstance(out, tuple) and len(out) >= 2:
            return out[0], out[1]
        raise RuntimeError(
            "Unexpected output format from Zipformer encoder; "
            "expected (encoder_out, encoder_out_lens)."
        )


class ZipformerForAudioClassification(nn.Module):
    """Audio classification model built on top of a pretrained VietASR / Zipformer encoder.

    Attributes:
        encoder: Wrapped Zipformer encoder module.
        encoder_dim: Output feature dimension of the Zipformer encoder.
        num_labels: Number of target dialect classes.
        label2id: Mapping from class name to integer index.
        id2label: Mapping from integer index to class name.
        pooling_mode: Temporal pooling mode ('mean' or 'mean_std').
    """

    def __init__(
        self,
        encoder: nn.Module,
        num_labels: int = 3,
        encoder_dim: int | None = None,
        num_mel_bins: int = 80,
        classifier_dropout: float = 0.1,
        pooling_mode: str = "mean",
        label2id: dict[str, int] | None = None,
        id2label: dict[int, str] | None = None,
    ) -> None:
        """Initialize the Zipformer audio classification model.

        Args:
            encoder: ZipformerEncoderWrapper or compatible encoder module.
            num_labels: Number of output classes.
            encoder_dim: Hidden dimension of encoder outputs. Auto-detected if None.
            num_mel_bins: Number of input Mel filterbank bins used for auto-probing.
            classifier_dropout: Dropout probability before the classification head.
            pooling_mode: Temporal pooling strategy ('mean' or 'mean_std').
            label2id: Optional label-to-ID dictionary.
            id2label: Optional ID-to-label dictionary.
        """
        super().__init__()
        self.encoder = encoder
        self.num_labels = num_labels
        self.num_mel_bins = num_mel_bins
        self.pooling_mode = pooling_mode
        self.label2id = label2id or {"North": 0, "Central": 1, "South": 2}
        self.id2label = id2label or {0: "North", 1: "Central", 2: "South"}

        if encoder_dim is None:
            encoder_dim = self._probe_encoder_dim(num_mel_bins=num_mel_bins)
        self.encoder_dim = encoder_dim

        pooled_dim = encoder_dim * 2 if pooling_mode == "mean_std" else encoder_dim
        self.layer_norm = nn.LayerNorm(pooled_dim)
        self.dropout = nn.Dropout(classifier_dropout)
        self.projector = nn.Linear(pooled_dim, encoder_dim)
        self.activation = nn.SiLU()
        self.classifier = nn.Linear(encoder_dim, num_labels)

    def _probe_encoder_dim(self, num_mel_bins: int = 80) -> int:
        """Determine the output dimension of the encoder with a dummy forward pass.

        Args:
            num_mel_bins: Number of Mel filterbank channels expected by the encoder.

        Returns:
            Detected hidden dimension size.
        """
        was_training = self.encoder.training
        prev_threads = torch.get_num_threads()
        self.encoder.eval()
        try:
            param = next(self.encoder.parameters(), None)
            device = param.device if param is not None else torch.device("cpu")
            if device.type == "cpu" and prev_threads > 8:
                torch.set_num_threads(4)
            dummy_feats = torch.zeros((1, 100, num_mel_bins), dtype=torch.float32, device=device)
            dummy_lens = torch.tensor([100], dtype=torch.long, device=device)
            with torch.no_grad():
                enc_out, _ = self.encoder(dummy_feats, dummy_lens)
            return int(enc_out.size(-1))
        finally:
            if prev_threads > 8:
                torch.set_num_threads(prev_threads)
            self.encoder.train(was_training)

    def freeze_feature_encoder(self) -> None:
        """Freeze all parameters in the pretrained Zipformer encoder."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def unfreeze_feature_encoder(self, freeze_structural_scales: bool = True) -> None:
        """Unfreeze pretrained Zipformer encoder parameters for fine-tuning.

        When `freeze_structural_scales` is True, exported Icefall structural scale
        parameters (`bypass_scale`, `BiasNorm` `.norm.` / `out_norm.`) remain frozen
        because TorchScript export strips Icefall's `Balancer`/`Whiten` regularizers
        and `bypass_scale` range clamping, which otherwise causes exponential
        activation blowup under standard AdamW updates.

        Args:
            freeze_structural_scales: Keep `bypass_scale` and `BiasNorm` parameters frozen.
        """
        for name, param in self.encoder.named_parameters():
            if freeze_structural_scales and (
                "bypass_scale" in name or ".norm." in name or "out_norm." in name
            ):
                param.requires_grad = False
            else:
                param.requires_grad = True

    def _pool_frames(self, encoder_out: Tensor, encoder_out_lens: Tensor) -> Tensor:
        """Pool frame-level representations into an utterance-level vector.

        Args:
            encoder_out: Frame representations of shape (B, T', D).
            encoder_out_lens: Valid frame lengths of shape (B,).

        Returns:
            Utterance representation of shape (B, D) or (B, 2*D).
        """
        mean_emb = masked_mean_pooling(encoder_out, encoder_out_lens)
        if self.pooling_mode == "mean_std":
            max_len = encoder_out.size(1)
            valid_mask = ~make_pad_mask(
                encoder_out_lens.to(encoder_out.device),
                max_len=max_len,
            )
            mask_float = valid_mask.unsqueeze(-1).to(encoder_out.dtype)
            diff_sq = ((encoder_out - mean_emb.unsqueeze(1)) ** 2) * mask_float
            denom = (
                encoder_out_lens.to(encoder_out.device, dtype=encoder_out.dtype)
                .clamp(min=1.0)
                .unsqueeze(-1)
            )
            std_emb = torch.sqrt((diff_sq.sum(dim=1) / denom) + 1e-6)
            return torch.cat([mean_emb, std_emb], dim=-1)
        return mean_emb

    def forward(
        self,
        input_values: Tensor,
        feature_lengths: Tensor | None = None,
        labels: Tensor | None = None,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> SequenceClassifierOutput | tuple[Tensor, ...]:
        """Forward pass computing dialect logits and optional cross-entropy loss.

        Args:
            input_values: Padded Fbank features of shape (batch_size, num_frames, num_mel_bins).
            feature_lengths: Valid frame lengths of shape (batch_size,). If omitted,
                assumes all frames in each sequence are valid.
            labels: Optional ground-truth dialect class indices of shape (batch_size,).
            return_dict: Whether to return a SequenceClassifierOutput object.
            **kwargs: Unused extra arguments.

        Returns:
            SequenceClassifierOutput with loss and logits.
        """
        if feature_lengths is None:
            feature_lengths = torch.full(
                (input_values.size(0),),
                fill_value=input_values.size(1),
                dtype=torch.long,
                device=input_values.device,
            )

        encoder_out, encoder_out_lens = self.encoder(input_values, feature_lengths)
        pooled = self._pool_frames(encoder_out, encoder_out_lens)
        hidden = self.layer_norm(pooled)
        hidden = self.dropout(hidden)
        hidden = self.activation(self.projector(hidden))
        hidden = self.dropout(hidden)
        logits = self.classifier(hidden)

        loss: Tensor | None = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss()
            loss = loss_fn(logits.view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
        )


def resolve_zipformer_checkpoint(
    pretrained_model_name_or_path: str | Path,
    checkpoint_filename: str = "jit_script.pt",
) -> Path:
    """Resolve a local path or download the Zipformer checkpoint from Hugging Face Hub.

    Args:
        pretrained_model_name_or_path: Local file/directory path or HF Hub repo ID
            (e.g. 'hynt/Zipformer-30M-RNNT-6000h').
        checkpoint_filename: Checkpoint file name inside the repo or directory.

    Returns:
        Local Path to the resolved `.pt` checkpoint file.
    """
    local_candidate = Path(pretrained_model_name_or_path)
    if local_candidate.is_file():
        return local_candidate
    if local_candidate.is_dir():
        file_in_dir = local_candidate / checkpoint_filename
        if file_in_dir.exists():
            return file_in_dir
        pt_files = sorted(local_candidate.glob("*.pt"))
        if pt_files:
            return pt_files[0]
        raise FileNotFoundError(
            f"No '{checkpoint_filename}' or .pt checkpoint found in directory: {local_candidate}"
        )

    logger.info(
        "Downloading '%s' from Hugging Face Hub repo '%s'...",
        checkpoint_filename,
        pretrained_model_name_or_path,
    )
    downloaded_path = hf_hub_download(
        repo_id=str(pretrained_model_name_or_path),
        filename=checkpoint_filename,
        token=get_hf_token(),
    )
    return Path(downloaded_path)


def load_zipformer_encoder(
    pretrained_model_name_or_path: str | Path,
    checkpoint_filename: str = "jit_script.pt",
    map_location: str | torch.device = "cpu",
) -> ZipformerEncoderWrapper:
    """Load the Zipformer encoder from a TorchScript or PyTorch checkpoint.

    Extracts only the acoustic encoder (`encoder` / `encoder_embed`) and discards
    the RNN-T decoder and joiner modules to save memory during fine-tuning.

    Args:
        pretrained_model_name_or_path: HF repo ID (e.g. 'hynt/Zipformer-30M-RNNT-6000h')
            or local path to a checkpoint file/directory.
        checkpoint_filename: Filename inside the repository or directory.
        map_location: Device mapping when loading the checkpoint.

    Returns:
        Instantiated ZipformerEncoderWrapper ready for fine-tuning or feature extraction.
    """
    ckpt_path = resolve_zipformer_checkpoint(
        pretrained_model_name_or_path=pretrained_model_name_or_path,
        checkpoint_filename=checkpoint_filename,
    )
    logger.info("Loading Zipformer checkpoint from %s...", ckpt_path)

    loaded_model = torch.jit.load(str(ckpt_path), map_location=map_location)

    # Case 1: Exported AsrModel where `model.encoder` is already
    # EncoderModel(encoder, encoder_embed)
    if hasattr(loaded_model, "encoder"):
        encoder_submodule = loaded_model.encoder
        encoder_embed = getattr(loaded_model, "encoder_embed", None)

        # Check if encoder_submodule already wraps encoder_embed
        has_internal_embed = hasattr(encoder_submodule, "encoder_embed")
        if has_internal_embed or encoder_embed is None:
            return ZipformerEncoderWrapper(encoder=encoder_submodule, encoder_embed=None)

        # Check forward signature if inspectable
        try:
            sig = inspect.signature(encoder_submodule.forward)
            # Filter out 'self'
            params = [p for p in sig.parameters.values() if p.name != "self"]
            if len(params) == 2:
                return ZipformerEncoderWrapper(encoder=encoder_submodule, encoder_embed=None)
        except (ValueError, TypeError):
            pass

        return ZipformerEncoderWrapper(
            encoder=encoder_submodule,
            encoder_embed=encoder_embed,
        )

    # Case 2: The loaded TorchScript object is itself the EncoderModel
    return ZipformerEncoderWrapper(encoder=loaded_model, encoder_embed=None)
