//! Whisper text decoder skeleton.
//!
//! Mirrors the upstream `mlx-examples/whisper/whisper/model.py`
//! `TextDecoder` layout:
//!
//!   token_embedding (vocab_size -> d_model)
//!   + learned positional embedding [max_target_positions, d_model]
//!   N x ResidualAttentionBlock {
//!       self_attn (causal), self_attn_ln,
//!       cross_attn (queries from decoder, K/V from encoder), cross_attn_ln,
//!       mlp (Linear, Linear), mlp_ln
//!   }
//!   ln (final LayerNorm)
//!   logits = ln(x) @ token_embedding.weight.T   (tied lm_head)
//!
//! Like `encoder.rs`, this file locks the type shape only. Every forward
//! body is `todo!()` and will be filled in alongside the encoder forward,
//! mel pipeline, and weight loader in a follow-up turn.

use anyhow::Result;
use mlx_rs::builder::Builder;
use mlx_rs::error::Exception;
use mlx_rs::module::Module;
use mlx_rs::nn::{Embedding, LayerNorm, LayerNormBuilder, Linear, LinearBuilder};
use mlx_rs::Array;

use crate::config::WhisperConfig;
use crate::encoder::MultiHeadAttention;

/// One residual attention block in the decoder stack.
///
/// Unlike the encoder block, this carries two attention sublayers: a
/// causal self-attention over the decoder hidden state, and a
/// cross-attention whose queries come from the decoder hidden state and
/// whose keys/values come from the encoder output. In real inference the
/// cross-attention K and V are computed once per audio chunk and cached;
/// that cache lives on `DecoderBlock` (not on `MultiHeadAttention`) so the
/// encoder block can keep using the same `MultiHeadAttention` struct
/// without an unused `Option` field.
#[derive(Debug)]
pub struct DecoderBlock {
    pub self_attn: MultiHeadAttention,
    pub self_attn_ln: LayerNorm,

    pub cross_attn: MultiHeadAttention,
    pub cross_attn_ln: LayerNorm,

    /// (fc1, fc2): d_model -> 4 * d_model -> d_model
    pub mlp: (Linear, Linear),
    pub mlp_ln: LayerNorm,

    /// Cross-attention K/V cache. Populated lazily on the first decode
    /// step against a given encoder output, then reused for every
    /// subsequent token. `None` until the cache is primed.
    pub cross_kv_cache: Option<(Array, Array)>,
}

impl DecoderBlock {
    pub fn new(d_model: usize, n_head: usize) -> Result<Self> {
        let d_model_i32 = d_model as i32;
        let ffn_i32 = (4 * d_model) as i32;

        let self_attn = MultiHeadAttention::new(d_model, n_head)?;
        let self_attn_ln = LayerNormBuilder::new(d_model_i32).build()?;

        let cross_attn = MultiHeadAttention::new(d_model, n_head)?;
        let cross_attn_ln = LayerNormBuilder::new(d_model_i32).build()?;

        let fc1 = LinearBuilder::new(d_model_i32, ffn_i32).build()?;
        let fc2 = LinearBuilder::new(ffn_i32, d_model_i32).build()?;
        let mlp_ln = LayerNormBuilder::new(d_model_i32).build()?;

        Ok(Self {
            self_attn,
            self_attn_ln,
            cross_attn,
            cross_attn_ln,
            mlp: (fc1, fc2),
            mlp_ln,
            cross_kv_cache: None,
        })
    }

    /// Forward through one decoder block.
    ///
    /// - `x`: decoder hidden state, `[batch, target_len, d_model]`.
    /// - `xa`: encoder output, `[batch, source_len, d_model]`.
    /// - `mask`: causal mask for the self-attention sublayer.
    pub fn forward(
        &mut self,
        _x: &Array,
        _xa: &Array,
        _mask: Option<&Array>,
    ) -> Result<Array, Exception> {
        todo!("DecoderBlock::forward implemented in a follow-up turn")
    }
}

/// Whisper text decoder.
///
/// Input shapes (once forward lands):
/// - `tokens`: `[batch, target_len]` of token ids.
/// - `xa`: `[batch, source_len, d_model]` encoder output.
///
/// Output: `[batch, target_len, vocab_size]` logits. The lm_head is tied
/// to `token_embedding.weight.T`, so we do not allocate a separate
/// `Linear` for it.
#[derive(Debug)]
pub struct WhisperDecoder {
    pub token_embedding: Embedding,
    /// Learned positional embedding of shape
    /// `[max_target_positions, d_model]`. Unlike the encoder's sinusoidal
    /// embedding this is a trainable parameter in the checkpoint.
    pub positional_embedding: Array,
    pub blocks: Vec<DecoderBlock>,
    pub ln: LayerNorm,
}

impl WhisperDecoder {
    pub fn new(config: &WhisperConfig) -> Result<Self> {
        let d_model_i32 = config.d_model as i32;
        let vocab_size_i32 = config.vocab_size as i32;

        let token_embedding = Embedding::new(vocab_size_i32, d_model_i32)?;

        let positional_embedding =
            learned_pos_embedding(config.max_target_positions, config.d_model)?;

        let mut blocks = Vec::with_capacity(config.decoder_layers);
        for _ in 0..config.decoder_layers {
            blocks.push(DecoderBlock::new(
                config.d_model,
                config.decoder_attention_heads,
            )?);
        }

        let ln = LayerNormBuilder::new(d_model_i32).build()?;

        Ok(Self {
            token_embedding,
            positional_embedding,
            blocks,
            ln,
        })
    }

    /// Forward through the full decoder stack.
    ///
    /// - `tokens`: decoder input tokens, `[batch, target_len]`.
    /// - `xa`: encoder output, `[batch, source_len, d_model]`.
    ///
    /// Returns logits `[batch, target_len, vocab_size]` via tied
    /// embedding projection.
    pub fn forward(&mut self, _tokens: &Array, _xa: &Array) -> Result<Array, Exception> {
        todo!("WhisperDecoder::forward implemented in a follow-up turn")
    }
}

/// Build the Whisper learned positional embedding.
///
/// In the OpenAI Whisper decoder this is a plain
/// `[max_target_positions, d_model]` parameter, randomly initialised and
/// loaded from the checkpoint at runtime. The signature is locked here so
/// the loader and forward path can be wired without further churn.
fn learned_pos_embedding(_length: usize, _channels: usize) -> Result<Array, Exception> {
    todo!("learned_pos_embedding implemented in a follow-up turn")
}

// Silence unused-import warnings on Module/Builder until forward paths use
// them. They'll be exercised once the scaffold grows the real forward
// implementations.
#[allow(dead_code)]
fn _force_use_traits(b: &mut Linear, x: &Array) -> Result<Array, Exception> {
    let _ = <Linear as Module<&Array>>::forward(b, x)?;
    let _ = LinearBuilder::new(1, 1).build();
    todo!()
}
