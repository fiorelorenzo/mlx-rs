//! mlx-rs port of OpenAI Whisper.
//!
//! Scaffold only. Mirrors `mlx-examples/whisper/whisper/model.py`. The
//! decoder, weight loader, mel pipeline, and audio decode are intentionally
//! absent at this stage; see `docs/20-plan.md` M2.3 in the workspace root
//! for the full plan.

pub mod config;
pub mod encoder;
pub mod decoder;

pub use config::WhisperConfig;
pub use encoder::WhisperEncoder;
pub use decoder::WhisperDecoder;
