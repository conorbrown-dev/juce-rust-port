//! DSP building blocks ported from JUCE's `juce_dsp` module, chosen for what a
//! guitar amp simulator needs: IIR and TPT filters, oversampling, convolution
//! for cabinet impulse responses, waveshaping, delay lines and dynamics.
//!
//! Processors follow JUCE's shape: `prepare` with a [`ProcessSpec`] (allowed
//! to allocate), `reset`, then `process` on an [`AudioBlock`] on the audio
//! thread (never allocates). Per-sample `process_sample(channel, x)` methods
//! exist wherever JUCE has them.

pub mod ballistics;
pub mod block;
pub mod convolution;
pub mod delay_line;
pub mod dry_wet;
pub mod dynamics;
pub mod filter_design;
pub mod fir;
pub mod gain;
pub mod iir;
pub mod impulse_response;
pub mod linkwitz_riley;
pub mod oversampling;
pub mod spec;
pub mod tpt;
pub mod util;
pub mod waveshaper;

pub use ballistics::{BallisticsFilter, LevelCalculationType};
pub use block::AudioBlock;
pub use convolution::{Convolution, ConvolutionLoader};
pub use delay_line::{DelayInterpolation, DelayLine};
pub use dry_wet::{DryWetMixer, MixingRule};
pub use dynamics::{Compressor, Limiter, NoiseGate};
pub use gain::Gain;
pub use iir::{IirCoefficients, IirFilter, MultiIirFilter};
pub use impulse_response::{ImpulseResponse, IrOptions};
pub use linkwitz_riley::{LinkwitzRileyFilter, LinkwitzRileyType};
pub use oversampling::{OversamplingFilterType, Oversampling};
pub use spec::ProcessSpec;
pub use tpt::{FirstOrderTptFilter, FirstOrderTptType, StateVariableTptFilter, StateVariableTptType};
pub use waveshaper::WaveShaper;
