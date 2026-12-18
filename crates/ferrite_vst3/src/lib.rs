//! VST3 wrapper for Ferrite plugins, modelled on JUCE's
//! `juce_audio_plugin_client_VST3.cpp`.
//!
//! The plugin is exposed as one object that is both the audio component and
//! the edit controller (like the SDK's `SingleComponentEffect`), so the
//! controller reads the same parameter atomics the audio thread uses and no
//! messages need to pass between them.
//!
//! Use [`export_vst3!`] in a `cdylib` crate to export the entry points.

mod factory;
mod util;
mod wrapper;

pub use factory::Factory;
pub use util::tuid_from_bytes;
pub use wrapper::{Vst3Plugin, BYPASS_PARAM_ID};

#[doc(hidden)]
pub use vst3;

/// Exports the VST3 entry points for a plugin type that implements
/// `AudioProcessor + PluginInfo`.
///
/// ```ignore
/// ferrite_vst3::export_vst3!(MyPlugin);
/// ```
#[macro_export]
macro_rules! export_vst3 {
    ($plugin:ty) => {
        #[no_mangle]
        pub extern "system" fn GetPluginFactory() -> *mut ::std::ffi::c_void {
            $crate::Factory::<$plugin>::create_raw()
        }

        #[cfg(target_os = "windows")]
        #[no_mangle]
        pub extern "system" fn InitDll() -> bool {
            true
        }

        #[cfg(target_os = "windows")]
        #[no_mangle]
        pub extern "system" fn ExitDll() -> bool {
            true
        }

        #[cfg(target_os = "macos")]
        #[no_mangle]
        pub extern "system" fn bundleEntry(_bundle_ref: *mut ::std::ffi::c_void) -> bool {
            true
        }

        #[cfg(target_os = "macos")]
        #[no_mangle]
        pub extern "system" fn bundleExit() -> bool {
            true
        }

        #[cfg(target_os = "macos")]
        #[no_mangle]
        pub extern "system" fn BundleEntry(_bundle_ref: *mut ::std::ffi::c_void) -> bool {
            true
        }

        #[cfg(target_os = "macos")]
        #[no_mangle]
        pub extern "system" fn BundleExit() -> bool {
            true
        }

        #[cfg(target_os = "linux")]
        #[no_mangle]
        pub extern "system" fn ModuleEntry(_library_handle: *mut ::std::ffi::c_void) -> bool {
            true
        }

        #[cfg(target_os = "linux")]
        #[no_mangle]
        pub extern "system" fn ModuleExit() -> bool {
            true
        }
    };
}
