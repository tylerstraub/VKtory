//! What umem asks of the driver, in one place.
//!
//! The values here are RADV's, the one supported driver (docs/AGENTS.md, "Goal"). Every other file of umem
//! reads them from [`Driver`] and holds no per-driver fact of its own: the device address asked for title
//! address 0 (`bias`), the chunks' external memory handle type (`handle`)
//! and the device extension it comes through (`ext`), and the kind memory asked for is placed in (`placed`).
use crate::{Kind, BIAS_REQUEST, EXPORT};
use ash::vk;

/// What differs per driver, chosen once in [`crate::Memory::new`].
#[derive(Clone, Copy)]
pub(crate) struct Driver {
    /// The device address asked for title address 0 (`BIAS_REQUEST`).
    pub bias: u64,
}
impl Driver {
    pub fn of() -> Driver { Driver { bias: BIAS_REQUEST } }
    /// The external memory handle type of the chunks, declared on the windows that bind them.
    pub fn handle(self) -> vk::ExternalMemoryHandleTypeFlags { EXPORT }
    /// The device extension the chunks come through.
    pub fn ext(self) -> &'static std::ffi::CStr { ash::khr::external_memory_fd::NAME }
    /// The kind a request for `kind` is placed in: the kind asked for.
    pub fn placed(self, kind: Kind) -> Kind { kind }
}
