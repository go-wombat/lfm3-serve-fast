//! The caller owns the executable graph, its fixed token tensor and the stream.
//! All launches and copies use that stream. Never read past an EOS boundary.
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
type Handle = *mut c_void;
const DEVICE_TO_HOST: i32 = 2;

#[link(name = "cudart")]
extern "C" {
    fn cudaGraphLaunch(graph: Handle, stream: Handle) -> i32;
    fn cudaMemcpyAsync(
        dst: Handle,
        src: *const i64,
        bytes: usize,
        kind: i32,
        stream: Handle,
    ) -> i32;
    fn cudaStreamSynchronize(stream: Handle) -> i32;
}

/// # Safety
/// Graph must overwrite a single device int64 on each replay. The caller keeps
/// all handles and allocations alive and exclusive until return. Output is
/// pinned host memory for count tokens. Stops points to stop_count host IDs.
#[no_mangle]
pub unsafe extern "C" fn decode(
    graph: Handle,
    stream: Handle,
    token: *const i64,
    out: *mut i64,
    count: usize,
    stops: *const i64,
    stop_count: usize,
    written: *mut usize,
) -> i32 {
    let stops = std::slice::from_raw_parts(stops, stop_count);
    *written = 0;
    for i in 0..count {
        let slot = out.add(i);
        let mut status = cudaGraphLaunch(graph, stream);
        if status == 0 {
            status = cudaMemcpyAsync(slot.cast(), token, size_of::<i64>(), DEVICE_TO_HOST, stream);
        }
        if status != 0 {
            // Drain outstanding copies before Python releases the host buffer.
            cudaStreamSynchronize(stream);
            return status;
        }
        if !stops.is_empty() || i + 1 == count {
            let status = cudaStreamSynchronize(stream);
            if status != 0 {
                return status;
            }
            *written = i + 1;
            if !stops.is_empty() && stops.contains(&ptr::read(slot)) {
                break;
            }
        }
    }
    0
}
