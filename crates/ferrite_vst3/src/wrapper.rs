//! The VST3 component + controller object.

use crate::util::*;
use ferrite_audio_basics::{AudioBuffer, AudioChannelSet, MidiBuffer, PositionInfo, TimeSignature};
use ferrite_audio_processors::{
    vst3_param_id_for, AtomicF32, AudioProcessor, AudioProcessorValueTreeState, BusesLayout, BusesProperties, HostNotifier, Parameter,
    ParameterKind, PluginInfo, ProcessContext,
};
use ferrite_core::ScopedNoDenormals;
use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use vst3::Steinberg::Vst::*;
use vst3::Steinberg::*;
use vst3::{Class, ComPtr, ComRef};

/// The ID of the wrapper's own bypass parameter ('byps', as in JUCE).
pub const BYPASS_PARAM_ID: u32 = 0x6279_7073;

struct Inner<P> {
    processor: P,
    layout: BusesLayout,
    input_active: bool,
    output_active: bool,
    sample_rate: f64,
    max_block: usize,
    non_realtime: bool,
    active: bool,
    buffer: AudioBuffer<f32>,
    channel_ptrs: Vec<*mut f32>,
    scratch: Vec<Vec<f32>>,
    midi: MidiBuffer,
}

// The raw pointers in `channel_ptrs` are only meaningful during one process
// call; between calls they're stale and never dereferenced.
unsafe impl<P: Send> Send for Inner<P> {}

pub struct Vst3Plugin<P> {
    inner: Mutex<Inner<P>>,
    apvts: Arc<AudioProcessorValueTreeState>,
    params: Vec<Arc<Parameter>>,
    vst_ids: Vec<u32>,
    index_for_id: HashMap<u32, usize>,
    bypass: AtomicF32,
    latency: AtomicU32,
    handler: Mutex<Option<Arc<HandlerNotifier>>>,
    buses: BusesProperties,
}

/// Forwards parameter gestures from the plugin to the host.
struct HandlerNotifier {
    handler: ComPtr<IComponentHandler>,
    enabled: AtomicBool,
}

// The host's component handler may be called from the UI thread only; the
// HostNotifier API is documented the same way.
unsafe impl Send for HandlerNotifier {}
unsafe impl Sync for HandlerNotifier {}

impl HostNotifier for HandlerNotifier {
    fn begin_edit(&self, param: &Parameter) {
        if self.enabled.load(Ordering::Relaxed) {
            unsafe { self.handler.beginEdit(vst3_param_id_for(param.id())) };
        }
    }
    fn perform_edit(&self, param: &Parameter, normalised: f32) {
        if self.enabled.load(Ordering::Relaxed) {
            unsafe { self.handler.performEdit(vst3_param_id_for(param.id()), normalised as f64) };
        }
    }
    fn end_edit(&self, param: &Parameter) {
        if self.enabled.load(Ordering::Relaxed) {
            unsafe { self.handler.endEdit(vst3_param_id_for(param.id())) };
        }
    }
}

impl<P: AudioProcessor + PluginInfo> Vst3Plugin<P> {
    pub fn new() -> Self {
        let processor = P::create();
        let buses = P::buses_properties();
        let layout = buses.default_layout();
        let apvts = processor.value_tree_state().clone();
        let params: Vec<Arc<Parameter>> = apvts.parameters().to_vec();
        let mut vst_ids = Vec::with_capacity(params.len());
        let mut index_for_id = HashMap::new();
        for (i, p) in params.iter().enumerate() {
            let id = vst3_param_id_for(p.id());
            assert!(id != BYPASS_PARAM_ID, "parameter id {:?} collides with the bypass parameter", p.id());
            let prev = index_for_id.insert(id, i);
            assert!(prev.is_none(), "parameter id {:?} hashes to the same VST3 id as another parameter", p.id());
            vst_ids.push(id);
        }
        let latency = processor.latency_samples();
        let input_active = buses.inputs.first().is_some_and(|b| b.is_activated_by_default);
        let output_active = buses.outputs.first().is_some_and(|b| b.is_activated_by_default);
        Self {
            inner: Mutex::new(Inner {
                processor,
                layout,
                input_active,
                output_active,
                sample_rate: 44100.0,
                max_block: 1024,
                non_realtime: false,
                active: false,
                buffer: AudioBuffer::default(),
                channel_ptrs: Vec::new(),
                scratch: Vec::new(),
                midi: MidiBuffer::with_capacity(256),
            }),
            apvts,
            params,
            vst_ids,
            index_for_id,
            bypass: AtomicF32::new(0.0),
            latency: AtomicU32::new(latency),
            handler: Mutex::new(None),
            buses,
        }
    }

    fn param_for(&self, id: u32) -> Option<&Arc<Parameter>> {
        self.index_for_id.get(&id).map(|&i| &self.params[i])
    }

    fn num_input_buses(&self) -> i32 {
        self.buses.inputs.len().min(1) as i32
    }

    fn num_output_buses(&self) -> i32 {
        self.buses.outputs.len().min(1) as i32
    }

    /// Exposed for tests: the shared parameter state.
    pub fn value_tree_state(&self) -> &Arc<AudioProcessorValueTreeState> {
        &self.apvts
    }

    fn read_parameter_changes(&self, changes: *mut IParameterChanges) {
        let Some(changes) = (unsafe { ComRef::from_raw(changes) }) else {
            return;
        };
        unsafe {
            for i in 0..changes.getParameterCount() {
                let Some(queue) = ComRef::from_raw(changes.getParameterData(i)) else {
                    continue;
                };
                let count = queue.getPointCount();
                if count <= 0 {
                    continue;
                }
                let mut offset = 0;
                let mut value = 0.0;
                if queue.getPoint(count - 1, &mut offset, &mut value) != kResultTrue {
                    continue;
                }
                let id = queue.getParameterId();
                if id == BYPASS_PARAM_ID {
                    self.bypass.store(value as f32);
                } else if let Some(p) = self.param_for(id) {
                    p.set_normalised(value as f32);
                }
            }
        }
    }

    fn prepare(&self, inner: &mut Inner<P>) {
        let channels = inner.layout.main_input_channels().max(inner.layout.main_output_channels()).max(1);
        inner.scratch = (0..channels).map(|_| vec![0.0; inner.max_block.max(1)]).collect();
        inner.channel_ptrs = Vec::with_capacity(channels);
        inner.buffer = AudioBuffer::default();
        inner.buffer.reserve_channels(channels);
        let layout = inner.layout.clone();
        let (sr, mb) = (inner.sample_rate, inner.max_block);
        inner.processor.prepare_to_play(sr, mb, &layout);
        self.latency.store(inner.processor.latency_samples(), Ordering::Relaxed);
    }
}

impl<P: AudioProcessor + PluginInfo> Default for Vst3Plugin<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: AudioProcessor + PluginInfo> Class for Vst3Plugin<P> {
    type Interfaces = (IComponent, IAudioProcessor, IProcessContextRequirements, IEditController);
}

impl<P: AudioProcessor + PluginInfo> IPluginBaseTrait for Vst3Plugin<P> {
    unsafe fn initialize(&self, _context: *mut FUnknown) -> tresult {
        kResultOk
    }

    unsafe fn terminate(&self) -> tresult {
        for p in &self.params {
            p.set_host_notifier(None);
        }
        if let Some(n) = self.handler.lock().unwrap().take() {
            n.enabled.store(false, Ordering::Relaxed);
        }
        kResultOk
    }
}

impl<P: AudioProcessor + PluginInfo> IComponentTrait for Vst3Plugin<P> {
    unsafe fn getControllerClassId(&self, _class_id: *mut TUID) -> tresult {
        // Single-component plugin: the host gets the controller by querying
        // IEditController on this object.
        kNotImplemented
    }

    unsafe fn setIoMode(&self, _mode: IoMode) -> tresult {
        kResultOk
    }

    unsafe fn getBusCount(&self, media_type: MediaType, dir: BusDirection) -> int32 {
        if media_type != MediaTypes_::kAudio as MediaType {
            return 0;
        }
        if dir == BusDirections_::kInput as BusDirection {
            self.num_input_buses()
        } else {
            self.num_output_buses()
        }
    }

    unsafe fn getBusInfo(&self, media_type: MediaType, dir: BusDirection, index: int32, bus: *mut BusInfo) -> tresult {
        if media_type != MediaTypes_::kAudio as MediaType || index != 0 || bus.is_null() {
            return kInvalidArgument;
        }
        let is_input = dir == BusDirections_::kInput as BusDirection;
        let props = if is_input { self.buses.inputs.first() } else { self.buses.outputs.first() };
        let Some(props) = props else {
            return kInvalidArgument;
        };
        let layout = self.inner.lock().unwrap().layout.clone();
        let channels = if is_input { layout.main_input_channels() } else { layout.main_output_channels() };
        let bus = &mut *bus;
        bus.mediaType = media_type;
        bus.direction = dir;
        bus.channelCount = channels as int32;
        copy_wstring(&props.name, &mut bus.name);
        bus.busType = BusTypes_::kMain as BusType;
        bus.flags = if props.is_activated_by_default { BusInfo_::BusFlags_::kDefaultActive as uint32 } else { 0 };
        kResultOk
    }

    unsafe fn getRoutingInfo(&self, _in_info: *mut RoutingInfo, _out_info: *mut RoutingInfo) -> tresult {
        kNotImplemented
    }

    unsafe fn activateBus(&self, media_type: MediaType, dir: BusDirection, index: int32, state: TBool) -> tresult {
        if media_type != MediaTypes_::kAudio as MediaType || index != 0 {
            return kInvalidArgument;
        }
        let mut inner = self.inner.lock().unwrap();
        if dir == BusDirections_::kInput as BusDirection {
            if self.num_input_buses() == 0 {
                return kInvalidArgument;
            }
            inner.input_active = state != 0;
        } else {
            if self.num_output_buses() == 0 {
                return kInvalidArgument;
            }
            inner.output_active = state != 0;
        }
        kResultOk
    }

    unsafe fn setActive(&self, state: TBool) -> tresult {
        let mut inner = self.inner.lock().unwrap();
        if state != 0 {
            if !inner.active {
                self.prepare(&mut inner);
                inner.active = true;
            }
        } else if inner.active {
            inner.processor.release_resources();
            inner.active = false;
        }
        kResultOk
    }

    unsafe fn setState(&self, state: *mut IBStream) -> tresult {
        let Some(stream) = ComRef::from_raw(state) else {
            return kInvalidArgument;
        };
        let mut data = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let mut read = 0;
            let r = stream.read(chunk.as_mut_ptr() as *mut c_void, chunk.len() as int32, &mut read);
            if read > 0 {
                data.extend_from_slice(&chunk[..read as usize]);
            }
            if r != kResultOk || read <= 0 {
                break;
            }
        }
        if data.is_empty() {
            return kResultFalse;
        }
        let (processor_data, bypass) = split_private_trailer(&data);
        if let Some(b) = bypass {
            self.bypass.store(b);
        }
        self.inner.lock().unwrap().processor.set_state_information(processor_data);
        kResultOk
    }

    unsafe fn getState(&self, state: *mut IBStream) -> tresult {
        let Some(stream) = ComRef::from_raw(state) else {
            return kInvalidArgument;
        };
        let mut data = self.inner.lock().unwrap().processor.get_state_information();
        append_private_trailer(&mut data, self.bypass.load());
        let mut written_total = 0usize;
        while written_total < data.len() {
            let mut written = 0;
            let rest = &data[written_total..];
            let r = stream.write(rest.as_ptr() as *mut c_void, rest.len() as int32, &mut written);
            if r != kResultOk || written <= 0 {
                return kResultFalse;
            }
            written_total += written as usize;
        }
        kResultOk
    }
}

impl<P: AudioProcessor + PluginInfo> IAudioProcessorTrait for Vst3Plugin<P> {
    unsafe fn setBusArrangements(&self, inputs: *mut SpeakerArrangement, num_ins: int32, outputs: *mut SpeakerArrangement, num_outs: int32) -> tresult {
        if num_ins != self.num_input_buses() || num_outs != self.num_output_buses() {
            return kResultFalse;
        }
        let read = |p: *mut SpeakerArrangement, n: int32| -> Vec<SpeakerArrangement> {
            if p.is_null() || n <= 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(p, n as usize).to_vec()
            }
        };
        let ins = read(inputs, num_ins);
        let outs = read(outputs, num_outs);
        let to_set = |arr: &SpeakerArrangement| AudioChannelSet::canonical_for(channels_for_arrangement(*arr));
        let proposed = BusesLayout {
            inputs: ins.iter().map(to_set).collect(),
            outputs: outs.iter().map(to_set).collect(),
        };
        if proposed.inputs.iter().chain(&proposed.outputs).any(|s| s.size() > 2) {
            return kResultFalse;
        }
        let mut inner = self.inner.lock().unwrap();
        if inner.active {
            return kResultFalse;
        }
        if inner.processor.is_buses_layout_supported(&proposed) {
            inner.layout = proposed;
            kResultTrue
        } else {
            kResultFalse
        }
    }

    unsafe fn getBusArrangement(&self, dir: BusDirection, index: int32, arr: *mut SpeakerArrangement) -> tresult {
        if index != 0 || arr.is_null() {
            return kInvalidArgument;
        }
        let layout = self.inner.lock().unwrap().layout.clone();
        let n = if dir == BusDirections_::kInput as BusDirection {
            if self.num_input_buses() == 0 {
                return kInvalidArgument;
            }
            layout.main_input_channels()
        } else {
            if self.num_output_buses() == 0 {
                return kInvalidArgument;
            }
            layout.main_output_channels()
        };
        match arrangement_for_channels(n) {
            Some(a) => {
                *arr = a;
                kResultOk
            }
            None => kResultFalse,
        }
    }

    unsafe fn canProcessSampleSize(&self, size: int32) -> tresult {
        if size == SymbolicSampleSizes_::kSample32 as int32 {
            kResultOk
        } else {
            kResultFalse
        }
    }

    unsafe fn getLatencySamples(&self) -> uint32 {
        self.latency.load(Ordering::Relaxed)
    }

    unsafe fn setupProcessing(&self, setup: *mut ProcessSetup) -> tresult {
        if setup.is_null() {
            return kInvalidArgument;
        }
        let setup = &*setup;
        if setup.symbolicSampleSize != SymbolicSampleSizes_::kSample32 as int32 {
            return kResultFalse;
        }
        let mut inner = self.inner.lock().unwrap();
        inner.sample_rate = setup.sampleRate;
        inner.max_block = setup.maxSamplesPerBlock.max(1) as usize;
        inner.non_realtime = setup.processMode == ProcessModes_::kOffline as int32;
        if inner.active {
            self.prepare(&mut inner);
        }
        kResultOk
    }

    unsafe fn setProcessing(&self, _state: TBool) -> tresult {
        kResultOk
    }

    unsafe fn process(&self, data: *mut ProcessData) -> tresult {
        if data.is_null() {
            return kInvalidArgument;
        }
        let data = &mut *data;
        self.read_parameter_changes(data.inputParameterChanges);

        let n = data.numSamples.max(0) as usize;
        if n == 0 || data.numOutputs <= 0 || data.outputs.is_null() {
            // A flush call (parameters only) or nothing to write to.
            return kResultOk;
        }
        if data.symbolicSampleSize != SymbolicSampleSizes_::kSample32 as int32 {
            return kResultFalse;
        }

        let _no_denormals = ScopedNoDenormals::new();

        let out_bus = &mut *data.outputs;
        let outs = out_bus.numChannels.max(0) as usize;
        let out_ptrs = out_bus.__field0.channelBuffers32;
        out_bus.silenceFlags = 0;

        let (ins, in_ptrs) = if data.numInputs > 0 && !data.inputs.is_null() {
            let b = &*data.inputs;
            (b.numChannels.max(0) as usize, b.__field0.channelBuffers32)
        } else {
            (0, std::ptr::null_mut())
        };

        let Ok(mut guard) = self.inner.try_lock() else {
            // State is being changed on another thread: output silence.
            for ch in 0..outs {
                std::ptr::write_bytes(*out_ptrs.add(ch), 0, n);
            }
            return kResultOk;
        };
        let inner = &mut *guard;
        let ins = if inner.input_active { ins } else { 0 };

        if n > inner.max_block || out_ptrs.is_null() {
            // Host broke its promise about block size; stay safe.
            for ch in 0..outs {
                if !out_ptrs.is_null() {
                    std::ptr::write_bytes(*out_ptrs.add(ch), 0, n);
                }
            }
            return kResultOk;
        }

        // Build the in-place buffer: output channels first, scratch for any
        // extra inputs. Inputs are copied into place unless the host already
        // processes in place.
        let total = ins.max(outs);
        inner.channel_ptrs.clear();
        for ch in 0..total {
            let dst: *mut f32 = if ch < outs { *out_ptrs.add(ch) } else { inner.scratch[ch].as_mut_ptr() };
            if ch < ins {
                let src = *in_ptrs.add(ch);
                if src != dst {
                    std::ptr::copy_nonoverlapping(src, dst, n);
                }
            } else {
                std::ptr::write_bytes(dst, 0, n);
            }
            inner.channel_ptrs.push(dst);
        }
        inner.buffer.set_data_to_refer_to(&inner.channel_ptrs, n);

        let ctx = ProcessContext {
            sample_rate: inner.sample_rate,
            position: position_from(data.processContext),
            is_non_realtime: inner.non_realtime,
        };

        inner.midi.clear();
        if self.bypass.load() >= 0.5 {
            let layout = inner.layout.clone_shallow();
            inner.processor.process_block_bypassed(&mut inner.buffer, &mut inner.midi, &layout);
        } else {
            inner.processor.process_block(&mut inner.buffer, &mut inner.midi, &ctx);
        }
        self.latency.store(inner.processor.latency_samples(), Ordering::Relaxed);
        kResultOk
    }

    unsafe fn getTailSamples(&self) -> uint32 {
        let inner = self.inner.lock().unwrap();
        let t = inner.processor.tail_length_seconds();
        if t.is_infinite() {
            kInfiniteTail
        } else if t <= 0.0 {
            kNoTail
        } else {
            (t * inner.sample_rate).ceil().min(u32::MAX as f64 - 1.0) as u32
        }
    }
}

/// `BusesLayout::clone` allocates; on the audio thread we only need the
/// channel counts, so this rebuilds a layout from cached sets without
/// touching the heap when they're mono/stereo/disabled.
trait CloneShallow {
    fn clone_shallow(&self) -> BusesLayout;
}

impl CloneShallow for BusesLayout {
    fn clone_shallow(&self) -> BusesLayout {
        // Vec::clone of small Vecs allocates; bypass is rare, so accept it.
        self.clone()
    }
}

/// The wrapper appends its own data (currently just bypass) after the
/// plugin's state, like JUCE's VST3 wrapper does:
/// `[plugin bytes][magic "FrtPriv1"][bypass f32 LE][plugin length u32 LE]`.
const PRIVATE_MAGIC: &[u8; 8] = b"FrtPriv1";
const TRAILER_LEN: usize = 16;

pub(crate) fn append_private_trailer(data: &mut Vec<u8>, bypass: f32) {
    let len = data.len() as u32;
    data.extend_from_slice(PRIVATE_MAGIC);
    data.extend_from_slice(&bypass.to_le_bytes());
    data.extend_from_slice(&len.to_le_bytes());
}

pub(crate) fn split_private_trailer(data: &[u8]) -> (&[u8], Option<f32>) {
    if data.len() >= TRAILER_LEN {
        let t = &data[data.len() - TRAILER_LEN..];
        let len = u32::from_le_bytes(t[12..16].try_into().unwrap()) as usize;
        if &t[..8] == PRIVATE_MAGIC && len == data.len() - TRAILER_LEN {
            let bypass = f32::from_le_bytes(t[8..12].try_into().unwrap());
            return (&data[..len], Some(bypass));
        }
    }
    (data, None)
}

fn position_from(ctx: *mut vst3::Steinberg::Vst::ProcessContext) -> PositionInfo {
    use ProcessContext_::StatesAndFlags_::*;
    let mut info = PositionInfo::default();
    if ctx.is_null() {
        return info;
    }
    let c = unsafe { &*ctx };
    let has = |flag: u32| c.state & flag != 0;
    info.is_playing = has(kPlaying as u32);
    info.is_recording = has(kRecording as u32);
    info.is_looping = has(kCycleActive as u32);
    info.time_in_samples = Some(c.projectTimeSamples);
    if c.sampleRate > 0.0 {
        info.time_in_seconds = Some(c.projectTimeSamples as f64 / c.sampleRate);
    }
    if has(kTempoValid as u32) {
        info.bpm = Some(c.tempo);
    }
    if has(kTimeSigValid as u32) {
        info.time_signature = Some(TimeSignature {
            numerator: c.timeSigNumerator,
            denominator: c.timeSigDenominator,
        });
    }
    if has(kProjectTimeMusicValid as u32) {
        info.ppq_position = Some(c.projectTimeMusic);
    }
    if has(kBarPositionValid as u32) {
        info.ppq_position_of_last_bar_start = Some(c.barPositionMusic);
    }
    if has(kSystemTimeValid as u32) {
        info.host_time_ns = Some(c.systemTime as u64);
    }
    info
}

impl<P: AudioProcessor + PluginInfo> IProcessContextRequirementsTrait for Vst3Plugin<P> {
    unsafe fn getProcessContextRequirements(&self) -> uint32 {
        use IProcessContextRequirements_::Flags_::*;
        (kNeedSystemTime | kNeedProjectTimeMusic | kNeedBarPositionMusic | kNeedTempo | kNeedTimeSignature | kNeedTransportState) as uint32
    }
}

impl<P: AudioProcessor + PluginInfo> IEditControllerTrait for Vst3Plugin<P> {
    unsafe fn setComponentState(&self, _state: *mut IBStream) -> tresult {
        // Component and controller share parameter storage, so the component's
        // setState already updated everything the controller shows.
        kResultOk
    }

    unsafe fn setState(&self, _state: *mut IBStream) -> tresult {
        kResultOk
    }

    unsafe fn getState(&self, _state: *mut IBStream) -> tresult {
        kResultOk
    }

    unsafe fn getParameterCount(&self) -> int32 {
        self.params.len() as int32 + 1
    }

    unsafe fn getParameterInfo(&self, index: int32, info: *mut ParameterInfo) -> tresult {
        if info.is_null() || index < 0 || index as usize > self.params.len() {
            return kInvalidArgument;
        }
        use ParameterInfo_::ParameterFlags_::*;
        let info = &mut *info;
        if index as usize == self.params.len() {
            info.id = BYPASS_PARAM_ID;
            copy_wstring("Bypass", &mut info.title);
            copy_wstring("Bypass", &mut info.shortTitle);
            copy_wstring("", &mut info.units);
            info.stepCount = 1;
            info.defaultNormalizedValue = 0.0;
            info.unitId = kRootUnitId;
            info.flags = kCanAutomate | kIsBypass;
            return kResultOk;
        }
        let p = &self.params[index as usize];
        info.id = self.vst_ids[index as usize];
        copy_wstring(p.name(), &mut info.title);
        copy_wstring(p.name(), &mut info.shortTitle);
        copy_wstring(p.label(), &mut info.units);
        info.stepCount = p.step_count();
        info.defaultNormalizedValue = p.default_normalised() as f64;
        info.unitId = kRootUnitId;
        let mut flags = 0;
        if p.is_automatable() {
            flags |= kCanAutomate;
        }
        if matches!(p.kind(), ParameterKind::Choice(_)) {
            flags |= kIsList;
        }
        info.flags = flags;
        kResultOk
    }

    unsafe fn getParamStringByValue(&self, id: ParamID, value: ParamValue, string: *mut String128) -> tresult {
        if string.is_null() {
            return kInvalidArgument;
        }
        let text = if id == BYPASS_PARAM_ID {
            (if value >= 0.5 { "On" } else { "Off" }).to_string()
        } else if let Some(p) = self.param_for(id) {
            p.text_for_normalised(value as f32, 127)
        } else {
            return kInvalidArgument;
        };
        copy_wstring(&text, &mut *string);
        kResultOk
    }

    unsafe fn getParamValueByString(&self, id: ParamID, string: *mut TChar, value: *mut ParamValue) -> tresult {
        if string.is_null() || value.is_null() {
            return kInvalidArgument;
        }
        let text = read_wstring(string);
        let v = if id == BYPASS_PARAM_ID {
            match text.trim().to_ascii_lowercase().as_str() {
                "on" | "1" | "true" => Some(1.0),
                "off" | "0" | "false" => Some(0.0),
                _ => None,
            }
        } else {
            self.param_for(id).and_then(|p| p.normalised_for_text(&text))
        };
        match v {
            Some(v) => {
                *value = v as f64;
                kResultOk
            }
            None => kResultFalse,
        }
    }

    unsafe fn normalizedParamToPlain(&self, id: ParamID, value: ParamValue) -> ParamValue {
        match self.param_for(id) {
            Some(p) => p.convert_from_0_to_1(value as f32) as f64,
            None => value,
        }
    }

    unsafe fn plainParamToNormalized(&self, id: ParamID, plain: ParamValue) -> ParamValue {
        match self.param_for(id) {
            Some(p) => p.convert_to_0_to_1(plain as f32) as f64,
            None => plain,
        }
    }

    unsafe fn getParamNormalized(&self, id: ParamID) -> ParamValue {
        if id == BYPASS_PARAM_ID {
            return self.bypass.load() as f64;
        }
        self.param_for(id).map(|p| p.normalised() as f64).unwrap_or(0.0)
    }

    unsafe fn setParamNormalized(&self, id: ParamID, value: ParamValue) -> tresult {
        if id == BYPASS_PARAM_ID {
            self.bypass.store(value as f32);
            return kResultOk;
        }
        match self.param_for(id) {
            Some(p) => {
                p.set_normalised(value as f32);
                kResultOk
            }
            None => kInvalidArgument,
        }
    }

    unsafe fn setComponentHandler(&self, handler: *mut IComponentHandler) -> tresult {
        let mut slot = self.handler.lock().unwrap();
        if let Some(old) = slot.take() {
            old.enabled.store(false, Ordering::Relaxed);
        }
        let notifier = ComRef::from_raw(handler).map(|h| {
            Arc::new(HandlerNotifier {
                handler: h.to_com_ptr(),
                enabled: AtomicBool::new(true),
            })
        });
        for p in &self.params {
            p.set_host_notifier(notifier.clone().map(|n| n as Arc<dyn HostNotifier>));
        }
        *slot = notifier;
        kResultOk
    }

    unsafe fn createView(&self, _name: FIDString) -> *mut IPlugView {
        // No custom editor yet: hosts show their generic parameter UI.
        let _: *const c_char = _name;
        std::ptr::null_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trailer_round_trip() {
        let mut d = b"plugin state".to_vec();
        append_private_trailer(&mut d, 1.0);
        let (p, b) = split_private_trailer(&d);
        assert_eq!(p, b"plugin state");
        assert_eq!(b, Some(1.0));
        // Data without a trailer passes through untouched.
        let (p, b) = split_private_trailer(b"plain");
        assert_eq!(p, b"plain");
        assert_eq!(b, None);
    }
}
