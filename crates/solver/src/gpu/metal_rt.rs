//! Apple Metal runtime for the postflop GPU solver.
//!
//! This module mirrors the small slice of the `cudarc` API that `gpu/mod.rs`
//! and `gpu/arena.rs` use (context, stream, device slices, kernel launches,
//! graph capture), so the solver itself is written once and compiles against
//! either backend: the `gpu` feature selects CUDA, the `metal` feature
//! selects this module. The kernels live in `kernels.metal`, a line-by-line
//! translation of `kernels.cu` whose parameters keep the same order, so each
//! `.arg(..)` of a launch binds to the next `[[buffer(i)]]` of the kernel.
//!
//! Execution model:
//! - Apple silicon shares memory between CPU and GPU, so every buffer is
//!   `StorageModeShared`: host copies are plain `memcpy` into `contents()`.
//!   A host copy first waits for the queued GPU work (the CUDA stream
//!   semantics the solver relies on).
//! - Launches are encoded into a serial compute encoder, so each dispatch
//!   sees the writes of the previous one, exactly like a CUDA stream.
//!   Command buffers are committed every `FLUSH_EVERY` dispatches so the GPU
//!   starts while the CPU keeps encoding, and at every synchronization.
//! - "Graph capture" records the launches and replays them on `launch()`.

use std::{
    marker::PhantomData,
    ops::{Bound, RangeBounds},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};

/// Dispatches encoded before a command buffer is committed without waiting.
const FLUSH_EVERY: usize = 512;

#[derive(Debug, Clone)]
pub struct MetalError(pub String);

impl std::fmt::Display for MetalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn err(msg: impl Into<String>) -> MetalError {
    MetalError(msg.into())
}

type Result<T> = std::result::Result<T, MetalError>;

// Metal objects are reference counted and thread-safe to retain and release;
// the wrappers below only add the `Send`/`Sync` the solver's owners need.
// Buffer contents are accessed only after the stream has drained.
/// A retained Metal buffer (shared CPU/GPU memory).
#[derive(Clone)]
pub struct Buf(Retained<ProtocolObject<dyn MTLBuffer>>);
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

#[derive(Clone)]
struct Pipeline(Retained<ProtocolObject<dyn MTLComputePipelineState>>);

struct CmdBuf(Retained<ProtocolObject<dyn MTLCommandBuffer>>);
unsafe impl Send for CmdBuf {}

struct ComputeEnc(Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>);
unsafe impl Send for ComputeEnc {}

/// Constants that name CUDA graph modes; the Metal backend ignores them.
#[allow(non_camel_case_types, non_snake_case)]
pub mod sys {
    pub enum CUstreamCaptureMode {
        CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    }
    pub enum CUgraphInstantiate_flags {
        CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    }
}

/// The system default Metal device and its command queue.
pub struct CudaContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

impl CudaContext {
    /// `ordinal` is accepted for parity with CUDA; Metal uses the default device.
    pub fn new(_ordinal: usize) -> Result<Arc<CudaContext>> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| err("no Metal device"))?;
        let queue = device
            .newCommandQueue()
            .ok_or_else(|| err("could not create a Metal command queue"))?;
        Ok(Arc::new(CudaContext { device, queue }))
    }

    pub fn new_stream(self: &Arc<Self>) -> Result<Arc<CudaStream>> {
        Ok(Arc::new(CudaStream {
            ctx: self.clone(),
            state: Mutex::new(StreamState::default()),
        }))
    }

    /// No-op: Metal has no cross-stream event tracking to disable.
    ///
    /// # Safety
    /// Always safe; `unsafe` only mirrors the CUDA signature.
    pub unsafe fn disable_event_tracking(&self) {}

    /// Compile Metal Shading Language source into a module.
    pub fn load_module(self: &Arc<Self>, source: &str) -> Result<Arc<CudaModule>> {
        let src = NSString::from_str(source);
        let library = self
            .device
            .newLibraryWithSource_options_error(&src, None)
            .map_err(|e| {
                err(format!(
                    "Metal shader compilation failed: {}",
                    e.localizedDescription()
                ))
            })?;
        Ok(Arc::new(CudaModule {
            ctx: self.clone(),
            library,
        }))
    }

    /// (free, total) bytes of the GPU's recommended working set.
    pub fn mem_get_info(&self) -> Result<(usize, usize)> {
        let total = self.device.recommendedMaxWorkingSetSize() as usize;
        let used = self.device.currentAllocatedSize();
        Ok((total.saturating_sub(used), total))
    }

    fn new_buffer(&self, bytes: usize) -> Result<Buf> {
        // Metal refuses zero-length buffers; CUDA code may ask for them.
        let len = bytes.max(16);
        self.device
            .newBufferWithLength_options(len, MTLResourceOptions::StorageModeShared)
            .map(Buf)
            .ok_or_else(|| err(format!("Metal could not allocate {bytes} bytes")))
    }
}

pub struct CudaModule {
    ctx: Arc<CudaContext>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
}

impl CudaModule {
    pub fn load_function(&self, name: &str) -> Result<CudaFunction> {
        let function = self
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| err(format!("Metal kernel `{name}` not found")))?;
        let pipeline = self
            .ctx
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| {
                err(format!(
                    "Metal pipeline for `{name}` failed: {}",
                    e.localizedDescription()
                ))
            })?;
        Ok(CudaFunction {
            pipeline: Pipeline(pipeline),
            name: name.to_string(),
        })
    }
}

#[derive(Clone)]
pub struct CudaFunction {
    pipeline: Pipeline,
    name: String,
}

#[derive(Clone, Copy, Debug)]
pub struct LaunchConfig {
    pub grid_dim: (u32, u32, u32),
    pub block_dim: (u32, u32, u32),
    pub shared_mem_bytes: u32,
}

#[doc(hidden)]
#[derive(Clone)]
pub enum Arg {
    Buffer(Buf, usize),
    Bytes([u8; 8], usize),
}

#[derive(Clone)]
enum Op {
    Dispatch {
        pipeline: Pipeline,
        args: Vec<Arg>,
        groups: (u32, u32, u32),
        threads: (u32, u32, u32),
        shared: u32,
    },
    Copy {
        src: Buf,
        src_off: usize,
        dst: Buf,
        dst_off: usize,
        bytes: usize,
    },
    Zero {
        buf: Buf,
        off: usize,
        bytes: usize,
    },
}

#[derive(Default)]
struct StreamState {
    cmd: Option<CmdBuf>,
    enc: Option<ComputeEnc>,
    encoded: usize,
    /// Committed command buffers not yet waited on.
    in_flight: Vec<CmdBuf>,
    capture: Option<Vec<Op>>,
}

/// An in-order queue of GPU work, like a CUDA stream.
pub struct CudaStream {
    ctx: Arc<CudaContext>,
    state: Mutex<StreamState>,
}

fn check(cb: &CmdBuf) -> Result<()> {
    if cb.0.status() == MTLCommandBufferStatus::Error {
        let msg =
            cb.0.error()
                .map(|e| e.localizedDescription().to_string())
                .unwrap_or_else(|| "unknown error".into());
        return Err(err(format!("Metal command buffer failed: {msg}")));
    }
    Ok(())
}

impl CudaStream {
    fn lock(&self) -> std::sync::MutexGuard<'_, StreamState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn command_buffer<'s>(&self, st: &'s mut StreamState) -> Result<&'s CmdBuf> {
        if st.cmd.is_none() {
            let cb = self
                .ctx
                .queue
                .commandBuffer()
                .ok_or_else(|| err("could not create a Metal command buffer"))?;
            st.cmd = Some(CmdBuf(cb));
        }
        Ok(st.cmd.as_ref().unwrap())
    }

    fn end_compute(st: &mut StreamState) {
        if let Some(enc) = st.enc.take() {
            enc.0.endEncoding();
        }
    }

    /// Commit the open command buffer without waiting for it.
    fn flush(st: &mut StreamState) {
        Self::end_compute(st);
        if let Some(cb) = st.cmd.take() {
            cb.0.commit();
            st.in_flight.push(cb);
        }
        st.encoded = 0;
    }

    fn encode(&self, st: &mut StreamState, op: &Op) -> Result<()> {
        match op {
            Op::Dispatch {
                pipeline,
                args,
                groups,
                threads,
                shared,
            } => {
                if groups.0 == 0 || groups.1 == 0 || groups.2 == 0 {
                    return Ok(());
                }
                if st.enc.is_none() {
                    let enc = self
                        .command_buffer(st)?
                        .0
                        .computeCommandEncoder()
                        .ok_or_else(|| err("could not create a Metal compute encoder"))?;
                    st.enc = Some(ComputeEnc(enc));
                }
                let enc = &st.enc.as_ref().unwrap().0;
                enc.setComputePipelineState(&pipeline.0);
                for (i, a) in args.iter().enumerate() {
                    match a {
                        Arg::Buffer(b, off) => unsafe {
                            enc.setBuffer_offset_atIndex(Some(&b.0), *off, i);
                        },
                        Arg::Bytes(bytes, len) => unsafe {
                            enc.setBytes_length_atIndex(
                                NonNull::new(bytes.as_ptr() as *mut _).unwrap(),
                                *len,
                                i,
                            );
                        },
                    }
                }
                if *shared > 0 {
                    // threadgroup memory lengths are multiples of 16 bytes
                    let len = (*shared as usize).div_ceil(16) * 16;
                    unsafe { enc.setThreadgroupMemoryLength_atIndex(len, 0) };
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: groups.0 as usize,
                        height: groups.1 as usize,
                        depth: groups.2 as usize,
                    },
                    MTLSize {
                        width: threads.0 as usize,
                        height: threads.1 as usize,
                        depth: threads.2 as usize,
                    },
                );
            }
            Op::Copy {
                src,
                src_off,
                dst,
                dst_off,
                bytes,
            } => {
                if *bytes == 0 {
                    return Ok(());
                }
                Self::end_compute(st);
                let blit = self
                    .command_buffer(st)?
                    .0
                    .blitCommandEncoder()
                    .ok_or_else(|| err("could not create a Metal blit encoder"))?;
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        &src.0, *src_off, &dst.0, *dst_off, *bytes,
                    );
                }
                blit.endEncoding();
            }
            Op::Zero { buf, off, bytes } => {
                if *bytes == 0 {
                    return Ok(());
                }
                Self::end_compute(st);
                let blit = self
                    .command_buffer(st)?
                    .0
                    .blitCommandEncoder()
                    .ok_or_else(|| err("could not create a Metal blit encoder"))?;
                blit.fillBuffer_range_value(
                    &buf.0,
                    objc2_foundation::NSRange::new(*off, *bytes),
                    0,
                );
                blit.endEncoding();
            }
        }
        st.encoded += 1;
        if st.encoded >= FLUSH_EVERY {
            Self::flush(st);
        }
        Ok(())
    }

    fn submit(&self, op: Op) -> Result<()> {
        let mut st = self.lock();
        if let Some(rec) = st.capture.as_mut() {
            rec.push(op);
            return Ok(());
        }
        self.encode(&mut st, &op)
    }

    /// Wait until every queued launch and copy has finished.
    pub fn synchronize(&self) -> Result<()> {
        let mut st = self.lock();
        Self::flush(&mut st);
        let mut first_err = None;
        for cb in st.in_flight.drain(..) {
            cb.0.waitUntilCompleted();
            if let Err(e) = check(&cb) {
                first_err.get_or_insert(e);
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    pub fn launch_builder<'a>(&'a self, f: &'a CudaFunction) -> LaunchArgs<'a> {
        LaunchArgs {
            stream: self,
            func: f,
            args: Vec::with_capacity(32),
        }
    }

    pub fn alloc_zeros<T: Copy>(&self, len: usize) -> Result<CudaSlice<T>> {
        let bytes = len * std::mem::size_of::<T>();
        let buf = self.ctx.new_buffer(bytes)?;
        // a fresh buffer is not referenced by queued work: write it directly
        unsafe { std::ptr::write_bytes(buf.0.contents().as_ptr() as *mut u8, 0, bytes) };
        Ok(CudaSlice {
            buf,
            len,
            _t: PhantomData,
        })
    }

    pub fn clone_htod<T: Copy, S: AsRef<[T]> + ?Sized>(&self, src: &S) -> Result<CudaSlice<T>> {
        let src = src.as_ref();
        let buf = self.ctx.new_buffer(std::mem::size_of_val(src))?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                buf.0.contents().as_ptr() as *mut T,
                src.len(),
            )
        };
        Ok(CudaSlice {
            buf,
            len: src.len(),
            _t: PhantomData,
        })
    }

    pub fn memcpy_htod<T: Copy, S: AsRef<[T]> + ?Sized, D: DeviceMut<T>>(
        &self,
        src: &S,
        dst: &mut D,
    ) -> Result<()> {
        let src = src.as_ref();
        let (buf, off, len) = dst.raw_mut();
        if src.len() > len {
            return Err(err("memcpy_htod: source longer than destination"));
        }
        self.synchronize()?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr(),
                (buf.0.contents().as_ptr() as *mut T).add(off),
                src.len(),
            )
        };
        Ok(())
    }

    pub fn memcpy_dtoh<T: Copy, S: Device<T>, D: AsMut<[T]> + ?Sized>(
        &self,
        src: &S,
        dst: &mut D,
    ) -> Result<()> {
        let dst = dst.as_mut();
        let (buf, off, len) = src.raw();
        if dst.len() < len {
            return Err(err("memcpy_dtoh: destination shorter than source"));
        }
        self.synchronize()?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                (buf.0.contents().as_ptr() as *const T).add(off),
                dst.as_mut_ptr(),
                len,
            )
        };
        Ok(())
    }

    pub fn clone_dtoh<T: Copy, S: Device<T>>(&self, src: &S) -> Result<Vec<T>> {
        let (buf, off, len) = src.raw();
        self.synchronize()?;
        let mut out = Vec::with_capacity(len);
        unsafe {
            std::ptr::copy_nonoverlapping(
                (buf.0.contents().as_ptr() as *const T).add(off),
                out.as_mut_ptr(),
                len,
            );
            out.set_len(len);
        }
        Ok(out)
    }

    pub fn memcpy_dtod<T: Copy, S: Device<T>, D: DeviceMut<T>>(
        &self,
        src: &S,
        dst: &mut D,
    ) -> Result<()> {
        let (sbuf, soff, slen) = src.raw();
        let (dbuf, doff, dlen) = dst.raw_mut();
        if slen > dlen {
            return Err(err("memcpy_dtod: source longer than destination"));
        }
        let size = std::mem::size_of::<T>();
        self.submit(Op::Copy {
            src: sbuf.clone(),
            src_off: soff * size,
            dst: dbuf.clone(),
            dst_off: doff * size,
            bytes: slen * size,
        })
    }

    pub fn memset_zeros<T: Copy, D: DeviceMut<T>>(&self, dst: &mut D) -> Result<()> {
        let (buf, off, len) = dst.raw_mut();
        let size = std::mem::size_of::<T>();
        self.submit(Op::Zero {
            buf: buf.clone(),
            off: off * size,
            bytes: len * size,
        })
    }

    /// Start recording launches instead of running them.
    pub fn begin_capture(&self, _mode: sys::CUstreamCaptureMode) -> Result<()> {
        let mut st = self.lock();
        if st.capture.is_some() {
            return Err(err("capture already in progress"));
        }
        st.capture = Some(Vec::new());
        Ok(())
    }

    /// Stop recording; the recorded work replays on `CudaGraph::launch`.
    pub fn end_capture(
        self: &Arc<Self>,
        _flags: sys::CUgraphInstantiate_flags,
    ) -> Result<Option<CudaGraph>> {
        let ops = self
            .lock()
            .capture
            .take()
            .ok_or_else(|| err("no capture in progress"))?;
        Ok(Some(CudaGraph {
            stream: self.clone(),
            ops,
        }))
    }
}

/// Recorded stream work, replayed in order on `launch`.
pub struct CudaGraph {
    stream: Arc<CudaStream>,
    ops: Vec<Op>,
}

impl CudaGraph {
    pub fn launch(&self) -> Result<()> {
        let mut st = self.stream.lock();
        for op in &self.ops {
            self.stream.encode(&mut st, op)?;
        }
        Ok(())
    }
}

/// An owned device allocation of `len` elements.
pub struct CudaSlice<T> {
    buf: Buf,
    len: usize,
    _t: PhantomData<T>,
}

pub struct CudaView<'a, T> {
    buf: &'a Buf,
    off: usize,
    len: usize,
    _t: PhantomData<T>,
}

pub struct CudaViewMut<'a, T> {
    buf: &'a Buf,
    off: usize,
    len: usize,
    _t: PhantomData<&'a mut T>,
}

fn bounds(r: impl RangeBounds<usize>, len: usize) -> (usize, usize) {
    let start = match r.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s + 1,
        Bound::Unbounded => 0,
    };
    let end = match r.end_bound() {
        Bound::Included(&e) => e + 1,
        Bound::Excluded(&e) => e,
        Bound::Unbounded => len,
    };
    assert!(
        start <= end && end <= len,
        "device slice {start}..{end} out of 0..{len}"
    );
    (start, end - start)
}

impl<T> CudaSlice<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn slice(&self, r: impl RangeBounds<usize>) -> CudaView<'_, T> {
        let (off, len) = bounds(r, self.len);
        CudaView {
            buf: &self.buf,
            off,
            len,
            _t: PhantomData,
        }
    }

    pub fn slice_mut(&mut self, r: impl RangeBounds<usize>) -> CudaViewMut<'_, T> {
        let (off, len) = bounds(r, self.len);
        CudaViewMut {
            buf: &self.buf,
            off,
            len,
            _t: PhantomData,
        }
    }
}

/// Readable device memory: (buffer, element offset, element count).
pub trait Device<T> {
    #[doc(hidden)]
    fn raw(&self) -> (&Buf, usize, usize);
}

/// Writable device memory.
pub trait DeviceMut<T> {
    #[doc(hidden)]
    fn raw_mut(&mut self) -> (&Buf, usize, usize);
}

impl<T> Device<T> for CudaSlice<T> {
    fn raw(&self) -> (&Buf, usize, usize) {
        (&self.buf, 0, self.len)
    }
}
impl<T> Device<T> for CudaView<'_, T> {
    fn raw(&self) -> (&Buf, usize, usize) {
        (self.buf, self.off, self.len)
    }
}
impl<T> Device<T> for CudaViewMut<'_, T> {
    fn raw(&self) -> (&Buf, usize, usize) {
        (self.buf, self.off, self.len)
    }
}
impl<T> DeviceMut<T> for CudaSlice<T> {
    fn raw_mut(&mut self) -> (&Buf, usize, usize) {
        (&self.buf, 0, self.len)
    }
}
impl<T> DeviceMut<T> for CudaViewMut<'_, T> {
    fn raw_mut(&mut self) -> (&Buf, usize, usize) {
        (self.buf, self.off, self.len)
    }
}

/// A kernel launch being assembled, argument by argument.
pub struct LaunchArgs<'a> {
    stream: &'a CudaStream,
    func: &'a CudaFunction,
    args: Vec<Arg>,
}

/// Something that can be passed to a kernel: device memory or a scalar.
pub trait KernelArg {
    #[doc(hidden)]
    fn to_arg(self) -> Arg;
}

impl<T> KernelArg for &CudaSlice<T> {
    fn to_arg(self) -> Arg {
        Arg::Buffer(self.buf.clone(), 0)
    }
}
impl<T> KernelArg for &mut CudaSlice<T> {
    fn to_arg(self) -> Arg {
        Arg::Buffer(self.buf.clone(), 0)
    }
}
impl<T> KernelArg for &CudaView<'_, T> {
    fn to_arg(self) -> Arg {
        Arg::Buffer(self.buf.clone(), self.off * std::mem::size_of::<T>())
    }
}
impl<T> KernelArg for &mut CudaViewMut<'_, T> {
    fn to_arg(self) -> Arg {
        Arg::Buffer(self.buf.clone(), self.off * std::mem::size_of::<T>())
    }
}

macro_rules! scalar_arg {
    ($($t:ty),*) => {$(
        impl KernelArg for &$t {
            fn to_arg(self) -> Arg {
                let mut bytes = [0u8; 8];
                let raw = self.to_ne_bytes();
                bytes[..raw.len()].copy_from_slice(&raw);
                Arg::Bytes(bytes, raw.len())
            }
        }
    )*};
}
scalar_arg!(i32, u32, i64, u64, f32);

impl LaunchArgs<'_> {
    pub fn arg<A: KernelArg>(&mut self, a: A) -> &mut Self {
        self.args.push(a.to_arg());
        self
    }

    /// Queue the kernel on the stream.
    ///
    /// # Safety
    /// Arguments must match the kernel's parameter list, as with CUDA.
    pub unsafe fn launch(&mut self, cfg: LaunchConfig) -> Result<()> {
        let threads = cfg.block_dim.0 * cfg.block_dim.1 * cfg.block_dim.2;
        let max = self.func.pipeline.0.maxTotalThreadsPerThreadgroup() as u32;
        if threads > max {
            return Err(err(format!(
                "kernel `{}`: {threads} threads per group exceed the device limit {max}",
                self.func.name
            )));
        }
        self.stream.submit(Op::Dispatch {
            pipeline: self.func.pipeline.clone(),
            args: std::mem::take(&mut self.args),
            groups: cfg.grid_dim,
            threads: cfg.block_dim,
            shared: cfg.shared_mem_bytes,
        })
    }
}
