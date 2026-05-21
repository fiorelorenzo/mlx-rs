//! Whisper audio encoder skeleton.
//!
//! Mirrors the upstream `mlx-examples/whisper/whisper/model.py`
//! `AudioEncoder` layout:
//!
//!   conv1 (n_mels -> d_model, k=3, s=1, p=1)
//!   conv2 (d_model -> d_model, k=3, s=2, p=1)
//!   + sinusoidal positional embedding (frozen)
//!   N x ResidualAttentionBlock { attn, attn_ln, mlp (Linear, Linear), mlp_ln }
//!   ln_post (final LayerNorm)
//!
//! This file locks the type shape. All `forward` paths currently `todo!()`;
//! they will be filled in follow-up turns alongside the decoder, mel
//! pipeline, and weight loader.

use anyhow::Result;
use mlx_rs::builder::Builder;
use mlx_rs::error::Exception;
use mlx_rs::module::Module;
use mlx_rs::nn::{Conv1dBuilder, LayerNorm, LayerNormBuilder, Linear, LinearBuilder};
use mlx_rs::Array;

use crate::config::WhisperConfig;

/// Multi-head self-attention block as used inside a Whisper encoder
/// `ResidualAttentionBlock`.
///
/// We stub this locally rather than reuse `mlx_rs::nn::MultiHeadAttention`
/// because Whisper's weight names (`query`, `key`, `value`, `out`) differ
/// from mlx-rs's (`query_proj`, ...), so the weight loader will need to
/// map onto these field names directly. The forward pass is intentionally
/// unimplemented for the scaffold.
#[derive(Debug)]
pub struct MultiHeadAttention {
    pub n_head: usize,
    pub query: Linear,
    pub key: Linear,
    pub value: Linear,
    pub out: Linear,
}

impl MultiHeadAttention {
    pub fn new(n_state: usize, n_head: usize) -> Result<Self> {
        let n_state_i32 = n_state as i32;
        // Whisper uses bias on q/v/out, no bias on k.
        let query = LinearBuilder::new(n_state_i32, n_state_i32)
            .bias(true)
            .build()?;
        let key = LinearBuilder::new(n_state_i32, n_state_i32)
            .bias(false)
            .build()?;
        let value = LinearBuilder::new(n_state_i32, n_state_i32)
            .bias(true)
            .build()?;
        let out = LinearBuilder::new(n_state_i32, n_state_i32)
            .bias(true)
            .build()?;
        Ok(Self {
            n_head,
            query,
            key,
            value,
            out,
        })
    }

    pub fn forward(
        &mut self,
        _x: &Array,
        _xa: Option<&Array>,
        _mask: Option<&Array>,
    ) -> Result<Array, Exception> {
        todo!("MultiHeadAttention::forward implemented in a follow-up turn")
    }
}

/// One residual attention block in the encoder stack.
#[derive(Debug)]
pub struct EncoderBlock {
    pub attn: MultiHeadAttention,
    pub attn_ln: LayerNorm,
    /// (fc1, fc2): d_model -> 4 * d_model -> d_model
    pub mlp: (Linear, Linear),
    pub mlp_ln: LayerNorm,
}

impl EncoderBlock {
    pub fn new(d_model: usize, n_head: usize) -> Result<Self> {
        let d_model_i32 = d_model as i32;
        let ffn_i32 = (4 * d_model) as i32;

        let attn = MultiHeadAttention::new(d_model, n_head)?;
        let attn_ln = LayerNormBuilder::new(d_model_i32).build()?;

        let fc1 = LinearBuilder::new(d_model_i32, ffn_i32).build()?;
        let fc2 = LinearBuilder::new(ffn_i32, d_model_i32).build()?;
        let mlp_ln = LayerNormBuilder::new(d_model_i32).build()?;

        Ok(Self {
            attn,
            attn_ln,
            mlp: (fc1, fc2),
            mlp_ln,
        })
    }

    pub fn forward(&mut self, _x: &Array, _mask: Option<&Array>) -> Result<Array, Exception> {
        todo!("EncoderBlock::forward implemented in a follow-up turn")
    }
}

/// Whisper audio encoder.
///
/// Input shape (once forward lands): `[batch, n_mels, n_frames]`. Output
/// shape: `[batch, max_source_positions, d_model]`.
#[derive(Debug)]
pub struct WhisperEncoder {
    pub conv1: mlx_rs::nn::Conv1d,
    pub conv2: mlx_rs::nn::Conv1d,
    /// Sinusoidal positional embedding of shape
    /// `[max_source_positions, d_model]`. Generated once at init; not a
    /// trainable parameter.
    pub pos_embedding: Array,
    pub blocks: Vec<EncoderBlock>,
    pub ln_post: LayerNorm,
}

impl WhisperEncoder {
    pub fn new(config: &WhisperConfig) -> Result<Self> {
        let d_model_i32 = config.d_model as i32;
        let n_mels_i32 = config.num_mel_bins as i32;

        let conv1 = Conv1dBuilder::new(n_mels_i32, d_model_i32, 3)
            .stride(1)
            .padding(1)
            .build()?;
        let conv2 = Conv1dBuilder::new(d_model_i32, d_model_i32, 3)
            .stride(2)
            .padding(1)
            .build()?;

        let pos_embedding =
            sinusoidal_position_embedding(config.max_source_positions, config.d_model)?;

        let mut blocks = Vec::with_capacity(config.encoder_layers);
        for _ in 0..config.encoder_layers {
            blocks.push(EncoderBlock::new(
                config.d_model,
                config.encoder_attention_heads,
            )?);
        }

        let ln_post = LayerNormBuilder::new(d_model_i32).build()?;

        Ok(Self {
            conv1,
            conv2,
            pos_embedding,
            blocks,
            ln_post,
        })
    }

    pub fn forward(&mut self, _mel: &Array) -> Result<Array, Exception> {
        todo!("WhisperEncoder::forward implemented in a follow-up turn")
    }
}

/// Build the Whisper sinusoidal positional embedding.
///
/// Matches `whisper/model.py::sinusoids` in upstream openai/whisper:
/// `inv_timescales = exp(-log(max_timescale) / (channels/2 - 1) * arange(channels/2))`,
/// then concat `[sin(scaled_time), cos(scaled_time)]` along the last axis.
fn sinusoidal_position_embedding(_length: usize, _channels: usize) -> Result<Array, Exception> {
    todo!("sinusoidal_position_embedding implemented in a follow-up turn")
}

// Silence unused-import warnings on Module/Builder until forward paths use
// them. They'll be exercised once the scaffold grows the real forward
// implementations.
#[allow(dead_code)]
fn _force_use_traits(b: &mut Linear, x: &Array) -> Result<Array, Exception> {
    let _ = <Linear as Module<&Array>>::forward(b, x)?;
    // Reference Builder so the import stays used outside `new`.
    let _ = LinearBuilder::new(1, 1).build();
    todo!()
}
