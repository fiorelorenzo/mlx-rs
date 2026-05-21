//! WhisperConfig schema mirroring HuggingFace
//! `transformers.models.whisper.configuration_whisper.WhisperConfig`.
//!
//! The field set matches what OpenAI Whisper checkpoints expose on the Hub
//! via `config.json`. Defaults match the upstream HF defaults so that a
//! partial JSON deserializes cleanly.

use serde::Deserialize;

fn default_num_mel_bins() -> usize {
    80
}

fn default_max_source_positions() -> usize {
    1500
}

fn default_max_target_positions() -> usize {
    448
}

fn default_activation_function() -> String {
    "gelu".to_string()
}

fn default_scale_embedding() -> bool {
    false
}

fn default_init_std() -> f32 {
    0.02
}

/// Whisper model configuration.
///
/// Sizes use `usize` (we never store them in tensors directly), token ids
/// use `u32`, and `init_std` is `f32`. See the upstream
/// `mlx-examples/whisper/whisper/model.py` for the corresponding Python
/// layout.
#[derive(Debug, Clone, Deserialize)]
pub struct WhisperConfig {
    pub vocab_size: usize,

    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,

    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub decoder_layers: usize,
    pub decoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    pub decoder_ffn_dim: usize,

    pub decoder_start_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub bos_token_id: u32,

    #[serde(default = "default_max_source_positions")]
    pub max_source_positions: usize,

    #[serde(default = "default_max_target_positions")]
    pub max_target_positions: usize,

    pub d_model: usize,

    #[serde(default = "default_activation_function")]
    pub activation_function: String,

    #[serde(default = "default_scale_embedding")]
    pub scale_embedding: bool,

    #[serde(default = "default_init_std")]
    pub init_std: f32,
}
