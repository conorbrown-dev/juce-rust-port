//! The smallest useful Ferrite plugin: input gain, output gain, and the
//! louder of two input channels sent to both outputs (guitar interfaces often
//! put the instrument jack on input 2). It's the shape an amp sim starts
//! from: the amp goes between the two gain stages.

use ferrite::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

pub struct GainPlugin {
    state: Arc<AudioProcessorValueTreeState>,
    in_gain_param: Arc<Parameter>,
    out_gain_param: Arc<Parameter>,
    in_gain: SmoothedValue<f32>,
    out_gain: SmoothedValue<f32>,
    /// Peak levels for a future meter, stored as f32 bits.
    pub input_peak: AtomicU32,
    pub output_peak: AtomicU32,
}

fn decibel_attributes() -> ParameterAttributes {
    ParameterAttributes::new()
        .with_label("dB")
        .with_string_from_value(|v, _| format!("{v:.1} dB"))
}

impl PluginInfo for GainPlugin {
    const NAME: &'static str = "Ferrite Gain";
    const VENDOR: &'static str = "Ferrite";
    const VERSION: &'static str = "0.1.0";
    const CLASS_ID: [u8; 16] = *b"FerriteGain00001";
    const SUBCATEGORIES: &'static str = "Fx|Tools";
}

impl AudioProcessor for GainPlugin {
    fn create() -> Self {
        let layout = ParameterLayout::new()
            .with(AudioParameterFloat::with_attributes(
                ("inGain", 1),
                "Input",
                NormalisableRange::new(-24.0, 24.0),
                0.0,
                decibel_attributes(),
            ))
            .with(AudioParameterFloat::with_attributes(
                ("outGain", 1),
                "Output",
                NormalisableRange::new(-24.0, 24.0),
                0.0,
                decibel_attributes(),
            ));
        let state = AudioProcessorValueTreeState::new("STATE", layout);
        Self {
            in_gain_param: state.get_raw_parameter_value("inGain"),
            out_gain_param: state.get_raw_parameter_value("outGain"),
            state,
            in_gain: SmoothedValue::new(1.0),
            out_gain: SmoothedValue::new(1.0),
            input_peak: AtomicU32::new(0),
            output_peak: AtomicU32::new(0),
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

    fn prepare_to_play(&mut self, sample_rate: f64, _max_block: usize, _layout: &BusesLayout) {
        // Glide over 20 ms so gain changes don't click.
        self.in_gain.reset(sample_rate, 0.02);
        self.out_gain.reset(sample_rate, 0.02);
        self.in_gain.set_current_and_target_value(Decibels::decibels_to_gain(self.in_gain_param.get()));
        self.out_gain.set_current_and_target_value(Decibels::decibels_to_gain(self.out_gain_param.get()));
    }

    fn process_block(&mut self, buffer: &mut AudioBuffer<f32>, _midi: &mut MidiBuffer, _ctx: &ProcessContext) {
        let n = buffer.num_samples();
        let channels = buffer.num_channels();
        if channels == 0 {
            return;
        }
        self.in_gain.set_target_value(Decibels::decibels_to_gain(self.in_gain_param.get()));
        self.out_gain.set_target_value(Decibels::decibels_to_gain(self.out_gain_param.get()));

        let source = if channels > 1 && buffer.magnitude(1, 0, n) > buffer.magnitude(0, 0, n) { 1 } else { 0 };

        let (mut in_peak, mut out_peak) = (0.0f32, 0.0f32);
        for i in 0..n {
            let mut x = buffer.sample(source, i) * self.in_gain.next_value();
            in_peak = in_peak.max(x.abs());
            x *= self.out_gain.next_value(); // the amp goes between these two lines
            out_peak = out_peak.max(x.abs());
            for ch in 0..channels {
                buffer.set_sample(ch, i, x);
            }
        }
        self.input_peak.store(in_peak.to_bits(), Ordering::Relaxed);
        self.output_peak.store(out_peak.to_bits(), Ordering::Relaxed);
    }
}

ferrite::export_vst3!(GainPlugin);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn louder_input_goes_to_both_outputs_with_gain() {
        let mut p = GainPlugin::create();
        p.state.get_parameter("inGain").unwrap().set(6.0);
        p.prepare_to_play(48000.0, 64, &GainPlugin::buses_properties().default_layout());
        let mut buf = AudioBuffer::<f32>::new(2, 64);
        buf.channel_mut(1).fill(0.25);
        p.process_block(&mut buf, &mut MidiBuffer::default(), &ProcessContext::default());
        let expected = 0.25 * Decibels::decibels_to_gain(6.0f32);
        assert!((buf.sample(0, 63) - expected).abs() < 1e-6);
        assert!((buf.sample(1, 0) - expected).abs() < 1e-6);
    }
}
