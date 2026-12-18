# leviathan-audio

A Rust port of the parts of [JUCE](https://github.com/juce-framework/JUCE) that an
amp sim plugin needs, with VST3 as the only plugin format. The crates are named
`ferrite_*`; the umbrella crate is `ferrite`.

It is a port, not a binding: no C++ is compiled. The VST3 interfaces come from the
MIT-licensed [`vst3`](https://crates.io/crates/vst3) crate.

## What's here

| Crate | Ported from | What it holds |
|---|---|---|
| `ferrite_core` | `juce_core` | `Float`, `Decibels`, `SmoothedValue`, `ValueTree`, XML, `ScopedNoDenormals` |
| `ferrite_audio_basics` | `juce_audio_basics` | `AudioBuffer`, `MidiBuffer`, `AudioChannelSet` |
| `ferrite_audio_processors` | `juce_audio_processors` | `AudioProcessor`, parameters, `AudioProcessorValueTreeState`, buses |
| `ferrite_dsp` | `juce_dsp` | `AudioBlock`, IIR/FIR filters and designs, TPT filters, Linkwitz-Riley, `DelayLine`, `BallisticsFilter`, `Compressor`, `NoiseGate`, `Limiter`, `Gain`, `DryWetMixer`, `WaveShaper`, `Oversampling`, `Convolution` with IR loading |
| `ferrite_vst3` | `juce_audio_plugin_client` (VST3) | The VST3 wrapper and the `export_vst3!` macro |
| `ferrite` | — | Re-exports everything, plus `ferrite::prelude` |

Two example plugins live in `examples/`:

- **Ferrite Gain** (`examples/gain`): input and output gain, the smallest working plugin.
- **Ferrite Amp Demo** (`examples/amp_demo`): gate, tight pre-EQ, 4x oversampled
  asymmetric drive, a three-band tone stack, a built-in cabinet impulse response and
  output level. It shows how the DSP pieces fit into an amp chain. It is a demo, not a
  finished amp.

Both pass Steinberg's VST3 validator (47 of 47 tests), and CI runs that check on every push.

## Building

Rust 1.80 or newer.

```
cargo test --workspace
cargo xtask bundle ferrite_amp_demo --release --name "Ferrite Amp Demo"
```

The bundle lands in `target/bundled/Ferrite Amp Demo.vst3`. Copy it to your VST3
folder: `C:\Program Files\Common Files\VST3` on Windows, `~/Library/Audio/Plug-Ins/VST3`
on macOS, `~/.vst3` on Linux. CI also uploads bundles for all three systems as build
artifacts.

## Writing a plugin

Implement `PluginInfo` and `AudioProcessor`, then export it:

```rust
use ferrite::prelude::*;

impl PluginInfo for MyAmp {
    const NAME: &'static str = "My Amp";
    const VENDOR: &'static str = "Me";
    const VERSION: &'static str = "0.1.0";
    const CLASS_ID: [u8; 16] = *b"MyAmpPlugin00001";
    const SUBCATEGORIES: &'static str = "Fx|Distortion";
}

impl AudioProcessor for MyAmp {
    // create, buses_properties, value_tree_state,
    // prepare_to_play, process_block, ...
}

ferrite::export_vst3!(MyAmp);
```

`examples/gain/src/lib.rs` is the full version, and `examples/amp_demo/src/lib.rs` shows
oversampling, convolution and latency reporting.

## Limits for now

- No plugin editor. Hosts show their generic parameter view.
- No MIDI input.
- Audio is processed in `f32` only. Convolution is `f32` only.
- Latency is read when the plugin is created and when the host activates it. A change
  after that is not sent to the host.
- IIR filters go up to third order per section. Cascade sections for higher orders.

## Where it differs from JUCE on purpose

- Convolution uses `realfft` and keeps the Nyquist bin, which JUCE drops.
- Impulse responses are resampled with a windowed-sinc resampler, not
  `ResamplingAudioSource`. The rest of IR preparation (trim, then resample, then
  normalise) follows JUCE's order.
- IR loads run on their own thread, and the newest load always wins.
- IIR coefficients are stored inline, so filters never allocate.
- Parameter IDs, the APVTS state format and bypass handling match JUCE's VST3 wrapper,
  so the layout of saved state is familiar. Bypass is also saved in a small trailer
  after the plugin's own state.

## Roadmap

1. A real amp sim built on this.
2. A plugin editor (GUI).
3. MIDI input, `f64` processing and latency changes pushed to the host.

## Licence

JUCE is licensed under AGPLv3 (or a commercial licence), and this port is derived from
it, so leviathan-audio is **AGPL-3.0-or-later**. A plugin built with it has to be released
under the AGPL with its source, unless you get a different licence for the JUCE parts.
See `LICENSE`.
