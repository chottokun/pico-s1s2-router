import torch
import torch.nn.functional as F

from torch import nn
from transformers.modeling_outputs import (
    BaseModelOutput,
    MaskedLMOutput,
    SequenceClassifierOutput
)
from transformers.modeling_utils import PreTrainedModel

from .configuration_pico_intent import PicoIntentConfig


class GatedConvAttentionMixer(nn.Module):
    """
    A sequence mixer combining a depthwise convolutional local track and a global attention
    mechanism with directional gating and pre-attention non-linear conditioning.
    """

    def __init__(self, config):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads

        # Local Track: Dense Depthwise Convolution
        self.local_conv = nn.Conv1d(
            self.hidden_size, self.hidden_size, kernel_size=5, padding=2, groups=self.hidden_size,
            bias=False
        )

        # Fully Fused Projections
        self.total_proj_width = self.hidden_size * 5
        self.pointwise_gate = nn.Linear(self.hidden_size, self.total_proj_width, bias=False)
        self.global_out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    def forward(self, x, attention_mask=None):
        batch, seq_len, _ = x.shape

        # Compute local 1D convolution context
        x_perm = x.permute(0, 2, 1).contiguous()
        conv_feats = self.local_conv(x_perm).permute(0, 2, 1).contiguous()

        # Unpack fused projections
        local_gate, local_val, q_raw, k_raw, v_raw = self.pointwise_gate(conv_feats).split(
            self.hidden_size, dim=-1
        )

        # Compute Directional Gated Phrase
        gate_a, gate_b = local_gate.chunk(2, dim=-1)
        directional_gate = torch.tanh(gate_a) * torch.sigmoid(gate_b)
        fused_gate = torch.cat([directional_gate, directional_gate], dim=-1)
        local_features = F.silu(fused_gate) * local_val

        # Compute multi-head gating condition
        gate_condition = torch.sigmoid(local_features)

        # Broadcast matching the multi-head structure
        q = (q_raw * gate_condition).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = (k_raw * gate_condition).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = (v_raw * gate_condition).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Fused Native Multi-Head Attention Execution
        # pylint: disable=E1102
        attn_mask = attention_mask[:, None, None, :].bool() if attention_mask is not None else None
        global_features = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)

        # Reshape attention features back to hidden coordinates
        global_features = global_features.transpose(1, 2).reshape(batch, seq_len, self.hidden_size)
        global_out = self.global_out_proj(global_features)

        # Return raw contextual deltas directly to the Pre-LN highway
        return local_features + global_out


class PhaseGatedMoE(nn.Module):
    """
    Phase-Gated Multi-Scale Mixture of Experts.
    Combines a local phrase expert and a wide dilated clause expert 
    using a parameter-free element-wise cross-scale gating mask.
    """

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.d_ffn = config.intermediate_size

        # Core Horizontal Projections
        self.w_gate_val = nn.Linear(config.hidden_size, self.d_ffn * 2, bias=False)
        self.w_out = nn.Linear(self.d_ffn, config.hidden_size, bias=False)
        self.act = nn.SiLU()

        # Variance Reset Envelope
        self.envelope_norm = nn.LayerNorm(self.d_ffn)

        # Scale 1: Tight Local Phrase Expert
        self.expert_local = nn.Conv1d(
            self.d_ffn, self.d_ffn, kernel_size=3, padding=1, groups=self.d_ffn, bias=False
        )

        # Scale 2: Wide Dilated Clause Expert
        self.expert_global = nn.Conv1d(
            self.d_ffn, self.d_ffn, kernel_size=3, padding=2, dilation=2, groups=self.d_ffn, bias=False
        )

    def forward(self, x):
        # Compute Base Horizontal Feature Tracks
        projected = self.w_gate_val(x)
        gate_stream, value_stream = projected.chunk(2, dim=-1)

        # Permute to execute sequence-length operations natively: [Batch, Channels, Seq_Len]
        gate_perm = gate_stream.permute(0, 2, 1).contiguous()

        # Execute Multi-Scale Spatial Experts
        expert_local_out = self.expert_local(gate_perm).permute(0, 2, 1).contiguous()
        expert_global_out = self.expert_global(gate_perm).permute(0, 2, 1).contiguous()

        # Parameter-Free Cross-Scale Phase Masking
        # Derives a bounded phase modulation track from the wide clause expert
        phase_modulator = torch.tanh(expert_global_out)

        # Modulates the local phrase expert vectors without parameter overhead
        fused_expert_context = expert_local_out * (1.0 + phase_modulator)

        # Variance Reset and Asymmetric Expert Gating
        saliency_mask = torch.sigmoid(self.envelope_norm(fused_expert_context)) * self.act(value_stream)

        # Coordinate Recovery
        return self.w_out(saliency_mask)


class PicoIntentLayer(nn.Module):
    """
    Unified sequential block wrapping exactly one sequence mixer 
    and one phase-gated expert layer together for clean stack loop tracking.
    """

    def __init__(self, config):
        super().__init__()

        # Gated Convolutional Attention Sequence Mixer
        self.mixer = GatedConvAttentionMixer(config)

        # Phase-Gated Multi-Scale Mixture of Experts Feed-Forward Network
        self.moe = PhaseGatedMoE(config)

        # Explicit layer normalizations for structural Pre-LN block isolation
        self.norm_mixer = nn.RMSNorm(config.hidden_size)
        self.norm_moe = nn.RMSNorm(config.hidden_size)

    def forward(self, x, attention_mask=None):
        # Execute Pre-LN Residual Highway Loop: x = x + sub_block(norm(x))
        x = x + self.mixer(self.norm_mixer(x), attention_mask=attention_mask)
        x = x + self.moe(self.norm_moe(x))

        # Return processed tensor
        return x


class PicoIntentModel(PreTrainedModel):
    """
    Base Atto Model.
    """

    config_class = PicoIntentConfig
    base_model_prefix = "atto"

    def __init__(self, config):
        super().__init__(config)

        # Embeddings layer
        self.embeddings = nn.Embedding(config.vocab_size, config.projections)

        # Low-rank projections
        self.projections = nn.Sequential(
            nn.Linear(config.projections, config.hidden_size),
            nn.SiLU()
        )

        # Layers of Mixer + FFN
        self.layers = nn.ModuleList([
            PicoIntentLayer(config) for _ in range(config.num_hidden_layers)
        ])

        # Linear expansion
        self.expansion = nn.Linear(config.hidden_size, config.embedding_size)

        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self, value):
        self.embeddings = value

    def forward(self, input_ids, attention_mask=None, **kwargs):
        # Calculate embeddings
        x = self.embeddings(input_ids)

        # Low-rank projections
        x = self.projections(x)

        # Iterate through layers
        for layer in self.layers:
            x = layer(x, attention_mask=attention_mask)

        # Expand the output space
        hidden_states = self.expansion(x)

        return BaseModelOutput(last_hidden_state=hidden_states)


class PicoIntentForMaskedLM(PreTrainedModel):
    """
    Atto model for masked language modeling.
    """

    config_class = PicoIntentConfig
    base_model_prefix = "atto"

    def __init__(self, config):
        super().__init__(config)

        self.atto = PicoIntentModel(config)

        # MLM prediction head
        self.decoder = nn.Sequential(
            nn.Linear(config.embedding_size, config.hidden_size),
            nn.SiLU(),
            nn.RMSNorm(config.hidden_size),
            nn.Linear(config.hidden_size, config.projections)
        )

        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

        # Initialize weights and apply final processing
        self.post_init()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        outputs = self.atto(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Compute logits using a fused kernel
        # pylint: disable=E1102
        logits = F.linear(
            self.decoder(outputs.last_hidden_state),
            self.atto.embeddings.weight,
            self.bias
        )

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )

        return MaskedLMOutput(loss=loss, logits=logits)


class PicoIntentForSequenceClassification(PreTrainedModel):
    """
    Atto model for sequence classification.
    """

    config_class = PicoIntentConfig
    base_model_prefix = "atto"

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.config = config

        self.atto = PicoIntentModel(config)
        classifier_dropout = (
            config.classifier_dropout if config.classifier_dropout is not None else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)
        self.classifier = nn.Linear(config.embedding_size, config.num_labels)

        # Initialize weights and apply final processing
        self.post_init()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        outputs = self.atto(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        hidden_states = outputs.last_hidden_state

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
            pooled_output = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        else:
            pooled_output = hidden_states.mean(dim=1)

        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss = F.mse_loss(logits.squeeze(), labels.squeeze()) if self.num_labels == 1 else F.mse_loss(logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss = F.cross_entropy(logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss = F.binary_cross_entropy_with_logits(logits, labels)

        return SequenceClassifierOutput(loss=loss, logits=logits)


# Backward-compatible aliases
AttoForMaskedLM = PicoIntentForMaskedLM
AttoForSequenceClassification = PicoIntentForSequenceClassification
