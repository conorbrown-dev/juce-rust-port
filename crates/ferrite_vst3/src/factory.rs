use crate::util::{copy_cstring, tuid_from_bytes};
use crate::wrapper::Vst3Plugin;
use ferrite_audio_processors::{AudioProcessor, PluginInfo};
use std::ffi::c_void;
use std::marker::PhantomData;
use vst3::Steinberg::*;
use vst3::{Class, ComWrapper};

pub struct Factory<P> {
    _p: PhantomData<fn() -> P>,
}

impl<P: AudioProcessor + PluginInfo> Factory<P> {
    pub fn create_raw() -> *mut c_void {
        ComWrapper::new(Factory::<P> { _p: PhantomData })
            .to_com_ptr::<IPluginFactory2>()
            .map(|p| p.into_raw() as *mut c_void)
            .unwrap_or(std::ptr::null_mut())
    }

    fn cid() -> TUID {
        tuid_from_bytes(P::CLASS_ID)
    }
}

impl<P: AudioProcessor + PluginInfo> Class for Factory<P> {
    type Interfaces = (IPluginFactory2,);
}

const SDK_VERSION: &str = "VST 3.8.0";

impl<P: AudioProcessor + PluginInfo> IPluginFactoryTrait for Factory<P> {
    unsafe fn getFactoryInfo(&self, info: *mut PFactoryInfo) -> tresult {
        if info.is_null() {
            return kInvalidArgument;
        }
        let info = &mut *info;
        copy_cstring(P::VENDOR, &mut info.vendor);
        copy_cstring(P::URL, &mut info.url);
        copy_cstring(P::EMAIL, &mut info.email);
        info.flags = PFactoryInfo_::FactoryFlags_::kUnicode as int32;
        kResultOk
    }

    unsafe fn countClasses(&self) -> int32 {
        1
    }

    unsafe fn getClassInfo(&self, index: int32, info: *mut PClassInfo) -> tresult {
        if index != 0 || info.is_null() {
            return kInvalidArgument;
        }
        let info = &mut *info;
        info.cid = Self::cid();
        info.cardinality = PClassInfo_::ClassCardinality_::kManyInstances as int32;
        copy_cstring("Audio Module Class", &mut info.category);
        copy_cstring(P::NAME, &mut info.name);
        kResultOk
    }

    unsafe fn createInstance(&self, cid: FIDString, iid: FIDString, obj: *mut *mut c_void) -> tresult {
        if cid.is_null() || obj.is_null() {
            return kInvalidArgument;
        }
        *obj = std::ptr::null_mut();
        if *(cid as *const TUID) != Self::cid() {
            return kNoInterface;
        }
        let instance = match ComWrapper::new(Vst3Plugin::<P>::new()).to_com_ptr::<FUnknown>() {
            Some(i) => i,
            None => return kResultFalse,
        };
        let ptr = instance.as_ptr();
        ((*(*ptr).vtbl).queryInterface)(ptr, iid as *mut TUID, obj)
    }
}

impl<P: AudioProcessor + PluginInfo> IPluginFactory2Trait for Factory<P> {
    unsafe fn getClassInfo2(&self, index: int32, info: *mut PClassInfo2) -> tresult {
        if index != 0 || info.is_null() {
            return kInvalidArgument;
        }
        let info = &mut *info;
        info.cid = Self::cid();
        info.cardinality = PClassInfo_::ClassCardinality_::kManyInstances as int32;
        copy_cstring("Audio Module Class", &mut info.category);
        copy_cstring(P::NAME, &mut info.name);
        info.classFlags = 0;
        copy_cstring(P::SUBCATEGORIES, &mut info.subCategories);
        copy_cstring(P::VENDOR, &mut info.vendor);
        copy_cstring(P::VERSION, &mut info.version);
        copy_cstring(SDK_VERSION, &mut info.sdkVersion);
        kResultOk
    }
}
