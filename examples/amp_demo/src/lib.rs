//! A small guitar amp built from Ferrite's DSP modules, to show how they fit
//! together in a plugin. It's a test bed for the framework, not a voiced amp.
//!
//! Signal path, all mono (the louder input channel), copied to both outputs:
//! 1. Noise gate.
//! 2. Tight high-pass at 90 Hz and a mid push at 750 Hz, as many amps do
//!    before the first gain stage.
//! 3. Drive into an asymmetric tanh curve, run at 4x the host rate so the
//!    new harmonics don't fold back as aliasing.
//! 4. Bass, mid and treble controls.
//! 5. A cabinet: convolution with an impulse response made at start-up from
//!    filters (a real IR file can replace it later).
//! 6. Output level.

use ferrite::dsp::waveshaper::curves;
use ferrite::dsp::{
    AudioBlock, Convolution, IirCoefficients, ImpulseResponse, IrOptions, MultiIirFilter, NoiseGate, Oversampling,
    OversamplingFilterType, ProcessSpec,
};
use ferrite::prelude::*;
use std::sync::Arc;

const OVERSAMPLING_LOG2: usize = 2;

pub struct AmpDemo {
    state: Arc<AudioProcessorValueTreeState>,
    gate_param: Arc<Parameter>,
    drive_param: Arc<Parameter>,
    bass_param: Arc<Parameter>,
    mid_param: Arc<Parameter>,
    treble_param: Arc<Parameter>,
    level_param: Arc<Parameter>,

    sample_rate: f64,
    gate: NoiseGate<f32>,
    pre_high_pass: MultiIirFilter<f32>,
    pre_mid: MultiIirFilter<f32>,
    oversampling: Oversampling<f32>,
    drive: SmoothedValue<f32>,
    bass: MultiIirFilter<f32>,
    mid: MultiIirFilter<f32>,
    treble: MultiIirFilter<f32>,
    cabinet: Convolution,
    level: SmoothedValue<f32>,
}

fn decibels() -> ParameterAttributes {
    ParameterAttributes::new().with_label("dB").with_string_from_value(|v, _| format!("{v:.1} dB"))
}

impl PluginInfo for AmpDemo {
    const NAME: &'static str = "Ferrite Amp Demo";
    const VENDOR: &'static str = "Ferrite";
    const VERSION: &'static str = "0.1.0";
    const CLASS_ID: [u8; 16] = *b"FerriteAmpDemo01";
    const SUBCATEGORIES: &'static str = "Fx|Distortion";
}

/// A cabinet-like impulse response: an impulse through a 4x12-ish set of
/// filters. Steep low cut, a low resonance, presence peak and a steep top
/// roll-off.
fn synthetic_cabinet(sample_rate: f64) -> ImpulseResponse {
    let len = (sample_rate * 0.03) as usize;
    let mut x = vec![0.0f32; len];
    x[0] = 1.0;
    let filters = [
        IirCoefficients::high_pass_q(sample_rate, 75.0, 0.8),
        IirCoefficients::peak(sample_rate, 110.0, 1.2, 1.8),
        IirCoefficients::peak(sample_rate, 2600.0, 1.5, 1.6),
        IirCoefficients::peak(sample_rate, 1200.0, 0.8, 0.7),
        IirCoefficients::low_pass_q(sample_rate, 5000.0, 0.7),
        IirCoefficients::low_pass_q(sample_rate, 6500.0, 0.6),
    ];
    for c in filters {
        let mut f = ferrite::dsp::IirFilter::new(c);
        for s in x.iter_mut() {
            *s = f.process_sample(*s);
        }
    }
    ImpulseResponse::new(vec![x], sample_rate)
}

impl AmpDemo {
    fn update_tone(&mut self) {
        let sr = self.sample_rate;
        let gain = |p: &Parameter| Decibels::decibels_to_gain(p.get());
        self.bass.set_coefficients(IirCoefficients::low_shelf(sr, 120.0, 0.7, gain(&self.bass_param)));
        self.mid.set_coefficients(IirCoefficients::peak(sr, 650.0, 0.8, gain(&self.mid_param)));
        self.treble.set_coefficients(IirCoefficients::high_shelf(sr, 3000.0, 0.7, gain(&self.treble_param)));
        self.gate.set_threshold(self.gate_param.get());
    }
}

impl AudioProcessor for AmpDemo {
    fn create() -> Self {
        let float = |id: &str, name: &str, min: f32, max: f32, def: f32| {
            AudioParameterFloat::with_attributes((id, 1), name, NormalisableRange::new(min, max), def, decibels())
        };
        let layout = ParameterLayout::new()
            .with(float("gate", "Gate", -100.0, -20.0, -70.0))
            .with(float("drive", "Drive", 0.0, 48.0, 24.0))
            .with(float("bass", "Bass", -12.0, 12.0, 0.0))
            .with(float("mid", "Mid", -12.0, 12.0, 0.0))
            .with(float("treble", "Treble", -12.0, 12.0, 0.0))
            .with(float("level", "Level", -36.0, 12.0, -12.0));
        let state = AudioProcessorValueTreeState::new("STATE", layout);
        let flat = IirCoefficients::peak(48000.0, 1000.0, 1.0, 1.0);
        let mut oversampling =
            Oversampling::new(1, OVERSAMPLING_LOG2, OversamplingFilterType::HalfBandPolyphaseIir, true, true);
        oversampling.init_processing(1);
        Self {
            gate_param: state.get_raw_parameter_value("gate"),
            drive_param: state.get_raw_parameter_value("drive"),
            bass_param: state.get_raw_parameter_value("bass"),
            mid_param: state.get_raw_parameter_value("mid"),
            treble_param: state.get_raw_parameter_value("treble"),
            level_param: state.get_raw_parameter_value("level"),
            state,
            sample_rate: 48000.0,
            gate: NoiseGate::new(),
            pre_high_pass: MultiIirFilter::new(flat),
            pre_mid: MultiIirFilter::new(flat),
            oversampling,
            drive: SmoothedValue::new(1.0),
            bass: MultiIirFilter::new(flat),
            mid: MultiIirFilter::new(flat),
            treble: MultiIirFilter::new(flat),
            cabinet: Convolution::new(),
            level: SmoothedValue::new(1.0),
        }
    }

    fn buses_properties() -> BusesProperties {
        BusesProperties::new()
            .with_input("Input", AudioChannelSet::stereo(), true)
            .with_output("Output", AudioChannelSet::stereo(), true)
    }

    fn value_tree_state(&self) -> &Arc<AudioProcessorValueTreeState> {
        &self.state
    }

    fn prepare_to_play(&mut self, sample_rate: f64, max_block: usize, _layout: &BusesLayout) {
        self.sample_rate = sample_rate;
        let mono = ProcessSpec::new(sample_rate, max_block, 1);

        self.gate.prepare(&mono);
        self.gate.set_ratio(4.0);
        self.gate.set_attack(1.0);
        self.gate.set_release(80.0);

        self.pre_high_pass.set_coefficients(IirCoefficients::high_pass_q(sample_rate, 90.0, 0.7));
        self.pre_mid.set_coefficients(IirCoefficients::peak(sample_rate, 750.0, 0.7, 1.6));
        for f in [&mut self.pre_high_pass, &mut self.pre_mid, &mut self.bass, &mut self.mid, &mut self.treble] {
            f.prepare(&mono);
        }
        self.update_tone();

        self.oversampling.init_processing(max_block);
        self.drive.reset(sample_rate * self.oversampling.oversampling_factor() as f64, 0.02);
        self.drive.set_current_and_target_value(Decibels::decibels_to_gain(self.drive_param.get()));

        // Load first so prepare builds the engine straight from this IR, with
        // no crossfade from the default pass-through.
        let options = IrOptions { stereo: false, trim: true, normalise: false, max_length: None };
        self.cabinet.loader().load_impulse_response_blocking(synthetic_cabinet(sample_rate), options);
        self.cabinet.prepare(&mono);

        self.level.reset(sample_rate, 0.02);
        self.level.set_current_and_target_value(Decibels::decibels_to_gain(self.level_param.get()));
    }

    fn latency_samples(&self) -> u32 {
        // Integer latency mode rounds this up to whole samples.
        self.oversampling.latency_in_samples().round() as u32
    }

    fn tail_length_seconds(&self) -> f64 {
        0.05
    }

    fn process_block(&mut self, buffer: &mut AudioBuffer<f32>, _midi: &mut MidiBuffer, _ctx: &ProcessContext) {
        let n = buffer.num_samples();
        let channels = buffer.num_channels();
        if channels == 0 || n == 0 {
            return;
        }
        let _no_denormals = ScopedNoDenormals::new();

        // Guitar interfaces often put the instrument on input 2.
        if channels > 1 && buffer.magnitude(1, 0, n) > buffer.magnitude(0, 0, n) {
            buffer.copy_channel(0, 1);
        }

        self.update_tone();
        self.drive.set_target_value(Decibels::decibels_to_gain(self.drive_param.get()));
        self.level.set_target_value(Decibels::decibels_to_gain(self.level_param.get()));

        {
            let mut all = AudioBlock::from_buffer(buffer);
            let mut block = all.subset_channels(0, 1);

            self.gate.process(&mut block);
            self.pre_high_pass.process(&mut block);
            self.pre_mid.process(&mut block);

            {
                let mut up = self.oversampling.process_samples_up(&block);
                let drive = &mut self.drive;
                for x in up.channel_mut(0) {
                    // Bias adds even harmonics; 0.6 keeps the level in check.
                    *x = 0.6 * curves::asymmetric_tanh(*x * drive.next_value(), 0.2);
                }
            }
            self.oversampling.process_samples_down(&mut block);

            self.bass.process(&mut block);
            self.mid.process(&mut block);
            self.treble.process(&mut block);
            self.cabinet.process(&mut block);
            block.multiply_by_smoothed(&mut self.level);
        }

        for ch in 1..channels {
            buffer.copy_channel(ch, 0);
        }
    }
}

ferrite::export_vst3!(AmpDemo);

#[cfg(test)]
mod tests {
    use super::*;

    fn run(p: &mut AmpDemo, input: impl Fn(usize) -> f32, blocks: usize) -> AudioBuffer<f32> {
        let mut buf = AudioBuffer::<f32>::new(2, 256);
        for b in 0..blocks {
            for i in 0..256 {
                buf.set_sample(0, i, input(b * 256 + i));
                buf.set_sample(1, i, 0.0);
            }
            p.process_block(&mut buf, &mut MidiBuffer::default(), &ProcessContext::default());
        }
        buf
    }

    #[test]
    fn makes_bounded_finite_sound() {
        let mut p = AmpDemo::create();
        p.prepare_to_play(48000.0, 256, &AmpDemo::buses_properties().default_layout());
        let out = run(&mut p, |i| 0.3 * (std::f32::consts::TAU * 110.0 * i as f32 / 48000.0).sin(), 40);
        let peak = out.magnitude(0, 0, 256);
        assert!(peak.is_finite() && peak > 0.01 && peak < 2.0, "{peak}");
        assert_eq!(out.channel(0), out.channel(1));
        assert!(p.latency_samples() > 0);
    }

    #[test]
    fn gate_silences_hiss() {
        let mut p = AmpDemo::create();
        p.prepare_to_play(48000.0, 256, &AmpDemo::buses_properties().default_layout());
        p.state.get_parameter("gate").unwrap().set(-40.0);
        let out = run(&mut p, |i| if i % 2 == 0 { 0.0005 } else { -0.0005 }, 200);
        assert!(out.magnitude(0, 0, 256) < 1e-3, "{}", out.magnitude(0, 0, 256));
    }
}
