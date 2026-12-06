mod adapter;
use super::{gguf::FileMap, Result};
use std::{
    ffi::{c_char, c_void, CStr},
    path::Path,
    ptr::null_mut,
    rc::Rc,
};
type P = *mut c_void;
extern "C" {
    fn init() -> i32;
    fn tune_decode(gate: *const P, down: *const P, count: i32, x: P, y: P) -> i32;
    fn alloc(p: *mut P, n: usize) -> i32;
    fn release(p: P);
    fn reserve_kv(p: *mut P, bytes: usize, page: usize) -> i32;
    fn map_kv(p: P, bytes: usize) -> i32;
    fn unmap_kv(p: P, bytes: usize) -> i32;
    fn free_kv(p: P, bytes: usize);
    fn upload(p: P, src: *const c_void, n: usize) -> i32;
    fn copy_state(dst: P, src: P, n: usize) -> i32;
    fn clear(p: P, n: usize) -> i32;
    fn pack_audio(src: *const f32, dst: P, rows: i32) -> i32;
    #[cfg(target_arch = "aarch64")]
    fn download(src: P, dst: P, bytes: usize) -> i32;
    fn mel_gpu(samples: P, count: i32, frames: i32, x: P, bins: P, out: P) -> i32;
    fn synth_gpu(
        features: *const c_void,
        frames: i32,
        bins: P,
        x: P,
        start: i32,
        n: i32,
        pcm: P,
        host: *mut i16,
    ) -> i32;
    fn sample_speech(
        logits: *const c_void,
        last: P,
        frame: i32,
        book: *const i32,
        u: *const f32,
        tmp: P,
        out: *mut i32,
    ) -> i32;
    #[cfg(target_arch = "x86_64")]
    fn speech_hidden(src: P, out: P) -> i32;
    #[cfg(target_arch = "aarch64")]
    fn read_hidden(p: P, out: *mut half::bf16) -> i32;
    fn read_id(p: P, out: *mut u32) -> i32;
    fn begin_graph() -> i32;
    fn end_graph(g: *mut P) -> i32;
    fn replay(g: P) -> i32;
    fn drop_graph(g: P);
    fn error_text(e: i32) -> *const c_char;
    fn rms_norm(x: P, w: P, y: P, n: i32, add: i32);
    fn residual_norm(x: P, w: P, residual: P, next: P, n: i32);
    fn embed(w: P, ids: P, y: P, n: i32);
    fn embed_speech(table: P, ids: *const i64, y: P);
    fn scratch_bytes(n: i32) -> usize;
    fn linear(w: P, x: P, y: P, tmp: P, n: i32, k: i32, rows: i32) -> i32;
    fn project_attention(q: P, k: P, v: P, g: P, x: P, a: P, b: P, value: P, gate: P);
    fn silu(g: P, u: P, n: i32);
    fn conv(x: P, w: P, state: P, y: P, n: i32);
    fn attention(
        q: P,
        k: P,
        v: P,
        g: P,
        qw: P,
        kw: P,
        kv: P,
        y: P,
        parts: P,
        pos: P,
        cap: i32,
        local: i32,
        n: i32,
    );
    fn pack_vocabulary(vocab: P, codes: P, scale: P) -> i32;
    fn head(w: P, codes: P, scale: P, x: P, s: P, tmp: P, id: P, pos: P, n: i32, mask: i32);
    fn advance(pos: P, n: i32);
}
fn check(e: i32) -> Result<()> {
    if e != 0 {
        return Err(unsafe { CStr::from_ptr(error_text(e)) }
            .to_string_lossy()
            .into_owned()
            .into());
    }
    Ok(())
}
// A global K or V row holds 512 BF16 values. Track each plane separately
// so a failed mapping can be released even if only one plane grew.
const PAGE: usize = 2 << 20;
const PAGE_ROWS: usize = PAGE / 1024;
struct Buf(P, usize, Option<[usize; 2]>);
impl Buf {
    fn new(bytes: usize) -> Result<Self> {
        let mut p = null_mut();
        check(unsafe { alloc(&mut p, bytes) })?;
        Ok(Self(p, bytes, None))
    }
    fn load(data: &[u8]) -> Result<Self> {
        let b = Self::new(data.len())?;
        check(unsafe { upload(b.0, data.as_ptr().cast(), data.len()) })?;
        Ok(b)
    }
    fn virtual_kv(bytes: usize) -> Result<Self> {
        let mut p = null_mut();
        let err = unsafe { reserve_kv(&mut p, bytes, PAGE) };
        if err != 0 {
            return Self::new(bytes);
        }
        Ok(Self(p, bytes, Some([0; 2])))
    }
    fn resize_kv(&mut self, rows: usize) -> Result<()> {
        let Some(mapped) = &mut self.2 else {
            return Ok(());
        };
        let need = rows.div_ceil(PAGE_ROWS);
        for (plane, count) in mapped.iter_mut().enumerate() {
            let base = unsafe { self.0.byte_add(plane * self.1 / 2) };
            while *count < need {
                check(unsafe { map_kv(base.byte_add(*count * PAGE), PAGE) })?;
                *count += 1;
            }
            while *count > need {
                check(unsafe { unmap_kv(base.byte_add((*count - 1) * PAGE), PAGE) })?;
                *count -= 1;
            }
        }
        Ok(())
    }
    fn zero(&self) -> Result<()> {
        check(unsafe { clear(self.0, self.1) })
    }
}
impl Drop for Buf {
    fn drop(&mut self) {
        if self.2.is_some() {
            let _ = self.resize_kv(0);
            unsafe { free_kv(self.0, self.1) }
        } else {
            unsafe { release(self.0) }
        }
    }
}
struct Graph(P);
impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { drop_graph(self.0) }
    }
}
enum Op {
    Conv {
        input: Buf,
        filter: Buf,
        output: Buf,
    },
    Att {
        q: Buf,
        k: Buf,
        v: Buf,
        g: Buf,
        qw: Buf,
        kw: Buf,
        output: Buf,
        local: bool,
    },
}
pub struct LayerLoop {
    pub start: usize,
    pub end: usize,
    pub passes: usize,
    pub scale: f32,
    pub adapter: Option<std::path::PathBuf>,
}
struct Layer {
    before: Buf,
    after: Buf,
    ff: Buf,
    post: Buf,
    gate: Buf,
    up: Buf,
    down: Buf,
    op: Op,
}
impl Layer {
    fn load(f: &FileMap, i: usize, scale: f32) -> Result<Self> {
        let get = |key: &str, dims: &[usize], ty| {
            Buf::load(f.tensor(&format!("blk.{i}.{key}"), dims, ty)?)
        };
        let norm = |key: &str| get(key, &[2048], 0);
        // Scale each residual branch after normalization, on every visit.
        let post_norm = |key: &str| -> Result<Buf> {
            if scale == 1.0 {
                return norm(key);
            }
            let mut bytes = f.tensor(&format!("blk.{i}.{key}"), &[2048], 0)?.to_vec();
            for word in bytes.chunks_exact_mut(4) {
                let value = f32::from_le_bytes(word.try_into()?);
                word.copy_from_slice(&(value * scale).to_le_bytes());
            }
            Buf::load(&bytes)
        };
        let mat = |key: &str, k, n| {
            let src = f.tensor(&format!("blk.{i}.{key}"), &[k, n], 2)?;
            let mut packed = vec![0; src.len()];
            let (values, scales) = packed.split_at_mut(k * n / 2);
            for ((b, v), s) in src
                .chunks_exact(18)
                .zip(values.chunks_exact_mut(16))
                .zip(scales.chunks_exact_mut(2))
            {
                v.copy_from_slice(&b[2..]);
                s.copy_from_slice(&b[..2]);
            }
            Buf::load(&packed)
        };
        let op = if i >= 2 && i % 2 == 0 {
            Op::Att {
                q: mat("attn_q", 2048, 2048)?,
                k: mat("attn_k", 2048, 512)?,
                v: mat("attn_v", 2048, 512)?,
                g: mat("attn_gate", 2048, 16)?,
                qw: get("attn_q_norm", &[128], 0)?,
                kw: get("attn_k_norm", &[128], 0)?,
                output: mat("attn_output", 2048, 2048)?,
                local: i % 4 == 0,
            }
        } else {
            Op::Conv {
                input: mat("shortconv.in_proj", 2048, 6144)?,
                filter: get("shortconv.conv", &[7, 2048], 0)?,
                output: mat("shortconv.out_proj", 2048, 2048)?,
            }
        };
        Ok(Self {
            op,
            before: norm("attn_norm")?,
            after: post_norm("post_attention_norm")?,
            ff: norm("ffn_norm")?,
            post: post_norm("post_ffw_norm")?,
            gate: mat("ffn_gate", 2048, 7680)?,
            up: mat("ffn_up", 2048, 7680)?,
            down: mat("ffn_down", 7680, 2048)?,
        })
    }
}
const CHUNK: usize = 1024;
// Preserve the previous sliding window while writing the next prompt chunk.
const WINDOW: usize = 256;
const RING: usize = CHUNK + WINDOW;
pub const LIMIT: usize = 131072;
#[derive(Default)]
struct Checkpoint {
    prefix: Vec<u32>,
    saved: Vec<Buf>,
}
enum Output {
    CacheOnly,
    Hidden,
    Token(i32),
}

#[derive(Default)]
struct Cache {
    lazy: bool,
    checkpoints: [Checkpoint; 2],
    graph: Option<Graph>,
    speech_graph: Option<Graph>,
    states: Vec<Buf>,
    capacity: usize,
}
// The decode graph owns stable addresses. Larger prompt buffers live only
// through prefill and never become part of the captured graph.
struct Workspace {
    x: Buf,
    y: Buf,
    z: Buf,
    a: Buf,
    b: Buf,
    v: Buf,
    g: Buf,
    scratch: Buf,
}
impl Workspace {
    fn new(n: usize) -> Result<Self> {
        let rows = |width| Buf::new(n * width * 2);
        Ok(Self {
            x: rows(2048)?,
            y: rows(2048)?,
            z: rows(2048)?,
            a: rows(7680)?,
            b: rows(7680)?,
            v: rows(512)?,
            g: rows(16)?,
            scratch: Buf::new(unsafe { scratch_bytes(n as i32) })?,
        })
    }
}
pub struct Engine {
    adapter: Option<adapter::Adapter>,
    cache: Cache,
    layers: Vec<Rc<Layer>>,
    vocab: Buf,
    codes: Buf,
    scale: Buf,
    last: Buf,
    ids: Buf,
    pos: Buf,
    decode: Workspace,
    scores: Buf,
}
impl Engine {
    pub fn load(path: &Path, looping: Option<LayerLoop>) -> Result<Self> {
        check(unsafe { init() })?;
        let f = FileMap::open(path)?;
        let mut layers = Vec::with_capacity(24);
        for i in 0..24 {
            let scale = looping
                .as_ref()
                .filter(|cfg| (cfg.start..=cfg.end).contains(&i))
                .map_or(1.0, |cfg| cfg.scale);
            layers.push(Rc::new(Layer::load(&f, i, scale)?));
        }
        let adapter = looping
            .as_ref()
            .and_then(|c| {
                c.adapter
                    .as_deref()
                    .map(|path| adapter::Adapter::load(path, c.passes == 1))
            })
            .transpose()?;
        if let Some(cfg) = looping.filter(|c| c.passes > 1) {
            // Each visit gets its own cache entry. Only the weights are shared.
            let block = layers[cfg.start..=cfg.end].to_vec();
            layers.splice(
                cfg.start..=cfg.end,
                (0..cfg.passes).flat_map(|_| block.iter().cloned()),
            );
            eprintln!(
                "Looping layers {}–{}, {} passes, scale {}",
                cfg.start, cfg.end, cfg.passes, cfg.scale
            );
        }
        let decode = Workspace::new(32)?;
        decode.b.zero()?;
        let gates: Vec<_> = layers.iter().map(|l| l.gate.0).collect();
        let downs: Vec<_> = layers.iter().map(|l| l.down.0).collect();
        check(unsafe {
            tune_decode(
                gates.as_ptr(),
                downs.as_ptr(),
                layers.len() as i32,
                decode.b.0,
                decode.a.0,
            )
        })?;
        let codes = Buf::new(128000 * 512)?;
        let scale = Buf::new(128000 * 4)?;
        let vocab = Buf::load(f.tensor("token_embd", &[2048, 128000], 14)?)?;
        check(unsafe { pack_vocabulary(vocab.0, codes.0, scale.0) })?;
        Ok(Self {
            adapter,
            cache: Cache::default(),
            layers,
            vocab,
            codes,
            scale,
            last: Buf::load(f.tensor("output_norm", &[2048], 0)?)?,
            ids: Buf::new(CHUNK * 4)?,
            pos: Buf::new(4)?,
            decode,
            scores: Buf::new(128000 * 4)?,
        })
    }
    // Reserve stable addresses before capture. Physical pages can grow during replay.
    fn prepare(&mut self, length: usize, prompt: usize) -> Result<()> {
        if !(1..=LIMIT).contains(&length) {
            return Err("context exceeds 131072 tokens".into());
        }
        let capacity = length.next_multiple_of(CHUNK);
        // At 16K and above attention already uses the maximum split count.
        let lazy = capacity >= 16384 && length - prompt >= 4096;
        let capacity = if lazy {
            capacity.next_multiple_of(PAGE_ROWS)
        } else {
            capacity
        };
        if self.cache.lazy != lazy
            || self.cache.capacity < capacity
            || self.cache.capacity > 2 * capacity
            || self.cache.graph.is_none()
        {
            self.cache = Cache::default();
            let states = self
                .layers
                .iter()
                .map(|l| {
                    if lazy && matches!(l.op, Op::Att { local: false, .. }) {
                        return Buf::virtual_kv(2048 * capacity);
                    }
                    Buf::new(match l.op {
                        Op::Conv { .. } => 7 * 2048 * 2,
                        Op::Att { local, .. } => 2048 * if local { RING } else { capacity },
                    })
                })
                .collect::<Result<_>>()?;
            self.cache.states = states;
            self.cache.capacity = capacity;
            self.cache.lazy = lazy;
            unsafe {
                check(begin_graph())?;
                self.forward(&self.decode, 1, true)?;
                let mut g = null_mut();
                check(end_graph(&mut g))?;
                self.cache.graph = Some(Graph(g));
            }
        }
        self.pos.zero()
    }
    // Global KV rows survive decode. Only the convolution history and sliding
    // rings need a snapshot. A window can wrap across the end of the ring.
    fn snapshot(&mut self, slot: usize, offset: usize, restore: bool) -> Result<()> {
        let buffers = &mut self.cache.checkpoints[slot].saved;
        let mut index = 0;
        for (layer, state) in self.layers.iter().zip(&self.cache.states) {
            let (planes, bytes, start) = match layer.op {
                Op::Att { local: false, .. } => continue,
                Op::Att { local: true, .. } => (2, WINDOW * 1024, (offset - WINDOW) % RING * 1024),
                Op::Conv { .. } => (1, state.1, 0),
            };
            if index == buffers.len() {
                buffers.push(Buf::new(planes * bytes)?)
            }
            let saved = &buffers[index];
            for plane in 0..planes {
                let stride = state.1 / planes;
                let first = bytes.min(stride - start);
                for (ring, packed, size) in [(start, 0, first), (0, first, bytes - first)] {
                    if size == 0 {
                        continue;
                    }
                    unsafe {
                        let live = state.0.byte_add(plane * stride + ring);
                        let copy = saved.0.byte_add(plane * bytes + packed);
                        let (dst, src) = if restore { (live, copy) } else { (copy, live) };
                        check(copy_state(dst, src, size))?;
                    }
                }
            }
            index += 1;
        }
        Ok(())
    }
    unsafe fn forward(&self, work: &Workspace, n: i32, final_chunk: bool) -> Result<()> {
        embed(self.vocab.0, self.ids.0, work.x.0, n);
        self.layers_forward(
            work,
            n,
            if final_chunk {
                Output::Token(0)
            } else {
                Output::CacheOnly
            },
        )
    }
    unsafe fn layers_forward(&self, work: &Workspace, n: i32, output_kind: Output) -> Result<()> {
        let (x, y, z, a, b) = (work.x.0, work.y.0, work.z.0, work.a.0, work.b.0);
        for (index, (l, state)) in self.layers.iter().zip(&self.cache.states).enumerate() {
            // The final layer is a seven-tap convolution followed by token-local
            // operations. Only its last output and seven history rows survive.
            let last = index + 1 == self.layers.len();
            let skip = if last { (n - 7).max(0) } else { 0 };
            let x = x.byte_add(skip as usize * 4096);
            let n = n - skip;
            let proj = |w: &Buf, input, out, k, rows| {
                check(linear(w.0, input, out, work.scratch.0, n, k, rows))
            };
            let (extra, changed) = if let Some(ad) = &self.adapter {
                let (start, changed) = ad.prepare(index, x, n)?;
                let pair = index
                    .checked_sub(start)
                    .and_then(|i| ad.layers.get(i))
                    .map(|pair| (pair, ad.tmp.0));
                (pair, changed)
            } else {
                (None, false)
            };
            // A bridge invalidates the preceding fused normalization.
            if index == 0 || skip > 0 || changed {
                rms_norm(x, l.before.0, y, n, 0);
            }
            match &l.op {
                Op::Conv {
                    input,
                    filter,
                    output,
                } => {
                    proj(input, y, a, 2048, 6144)?;
                    conv(a, filter.0, state.0, z, n);
                    if last && matches!(output_kind, Output::CacheOnly) {
                        break;
                    }
                    proj(output, z, y, 2048, 2048)?;
                }
                Op::Att {
                    q,
                    k,
                    v,
                    g,
                    qw,
                    kw,
                    output,
                    local,
                } => {
                    if n == 1 {
                        project_attention(q.0, k.0, v.0, g.0, y, a, b, work.v.0, work.g.0);
                    } else {
                        proj(q, y, a, 2048, 2048)?;
                        proj(k, y, b, 2048, 512)?;
                        proj(v, y, work.v.0, 2048, 512)?;
                        proj(g, y, work.g.0, 2048, 16)?;
                    }
                    attention(
                        a,
                        b,
                        work.v.0,
                        work.g.0,
                        qw.0,
                        kw.0,
                        state.0,
                        z,
                        work.scratch.0,
                        self.pos.0,
                        if *local {
                            RING as i32
                        } else {
                            self.cache.capacity as i32
                        },
                        *local as i32,
                        n,
                    );
                    proj(output, z, y, 2048, 2048)?;
                }
            }
            if let Some(((op, _), tmp)) = extra {
                op.add(z, null_mut(), y, tmp, n);
            }
            residual_norm(y, l.after.0, x, l.ff.0, n);
            proj(&l.gate, y, a, 2048, 7680)?;
            proj(&l.up, y, b, 2048, 7680)?;
            silu(a, b, n);
            proj(&l.down, a, y, 7680, 2048)?;
            if let Some(((_, ff), tmp)) = extra {
                ff.add(a, null_mut(), y, tmp, n);
            }
            // The last convolution reads a trimmed slice at the start of y.
            if last || (index + 2 == self.layers.len() && n > 7) {
                rms_norm(y, l.post.0, x, n, 1);
            } else {
                residual_norm(y, l.post.0, x, self.layers[index + 1].before.0, n);
            }
        }
        if !matches!(output_kind, Output::CacheOnly) {
            rms_norm(x.byte_add((n as usize - 1) * 4096), self.last.0, y, 1, 0);
        }
        if let Output::Token(mask) = output_kind {
            head(
                self.vocab.0,
                self.codes.0,
                self.scale.0,
                y,
                self.scores.0,
                work.scratch.0,
                self.ids.0,
                self.pos.0,
                n,
                mask,
            );
        } else {
            advance(self.pos.0, n)
        }
        Ok(())
    }
    fn token(&self) -> Result<u32> {
        let mut id = 0;
        check(unsafe { read_id(self.ids.0, &mut id) })?;
        Ok(id)
    }
    pub fn generate(
        &mut self,
        ids: &[u32],
        limit: usize,
        mut emit: impl FnMut(u32) -> Result<bool>,
    ) -> Result<()> {
        if ids.is_empty() || limit == 0 || limit > LIMIT || ids.iter().any(|&i| i >= 128000) {
            return Err("invalid tokens or limit".into());
        }
        self.prepare(ids.len() + limit - 1, ids.len())?;
        let mut hit = None;
        let mut offset = 0;
        for (slot, checkpoint) in self.cache.checkpoints.iter_mut().enumerate() {
            let n = checkpoint.prefix.len();
            if n >= ids.len() || !ids.starts_with(&checkpoint.prefix) {
                checkpoint.prefix.clear();
            } else if n > offset {
                offset = n;
                hit = Some(slot);
            }
        }
        for state in &mut self.cache.states {
            state.resize_kv(ids.len())?;
        }
        if let Some(slot) = hit {
            self.snapshot(slot, offset, true)?;
            unsafe { advance(self.pos.0, offset as i32) }
        } else {
            for (l, b) in self.layers.iter().zip(&self.cache.states) {
                if matches!(l.op, Op::Conv { .. }) {
                    b.zero()?
                }
            }
        }
        let boundary = (ids.len() - 1) / CHUNK * CHUNK;
        // Keep the full-chunk fallback when a new question changes the tail.
        // A 64-token stride leaves 24 to 87 tokens for the question and template.
        let tail = (ids.len().saturating_sub(24) / 64 * 64).max(boundary);
        let rows = (ids.len() - offset).min(CHUNK);
        let prompt = if rows > 32 {
            Some(Workspace::new(rows)?)
        } else {
            None
        };
        while offset < ids.len() {
            let mut end = (offset + CHUNK).min(ids.len());
            if offset < boundary {
                end = end.min(boundary);
            } else if boundary > 0 && offset < tail {
                end = tail;
            }
            let chunk = &ids[offset..end];
            unsafe {
                check(upload(self.ids.0, chunk.as_ptr().cast(), chunk.len() * 4))?;
                self.forward(
                    prompt.as_ref().unwrap_or(&self.decode),
                    chunk.len() as i32,
                    end == ids.len(),
                )?;
            }
            offset = end;
            if boundary > 0 && (offset == boundary || offset == tail) {
                let slot = usize::from(offset != boundary);
                self.cache.checkpoints[slot].prefix.clear();
                self.snapshot(slot, offset, false)?;
                self.cache.checkpoints[slot]
                    .prefix
                    .extend_from_slice(&ids[..offset]);
            }
        }
        drop(prompt);
        for i in 0..limit {
            if i != 0 {
                let row = ids.len() + i - 1;
                if row % PAGE_ROWS == 0 {
                    for state in &mut self.cache.states {
                        state.resize_kv(row + 1)?;
                    }
                }
                check(unsafe { replay(self.cache.graph.as_ref().unwrap().0) })?
            }
            let id = self.token()?;
            if id == 124900 || !emit(id)? {
                break;
            }
        }
        Ok(())
    }
}

pub fn audio_memory() -> Result<ort::memory::MemoryInfo> {
    use ort::memory::*;
    #[cfg(target_arch = "x86_64")]
    let device = AllocationDevice::CUDA;
    #[cfg(target_arch = "aarch64")]
    let device = AllocationDevice::CPU;
    Ok(MemoryInfo::new(
        device,
        0,
        AllocatorType::Device,
        MemoryType::Default,
    )?)
}

// CUDA graph replay requires the same device addresses for the whole session.
pub struct DepthInputs {
    pub binding: ort::session::IoBinding,
    hidden: ort::value::Tensor<f32>,
    codes: ort::value::Tensor<i64>,
    masked: ort::value::Tensor<bool>,
    _allocator: ort::memory::Allocator,
}
impl DepthInputs {
    pub fn new(session: &ort::session::Session) -> Result<Self> {
        use ort::value::Tensor;
        let allocator = ort::memory::Allocator::new(session, audio_memory()?)?;
        let hidden = Tensor::new(&allocator, [1usize, 2048])?;
        let codes = Tensor::new(&allocator, [1usize, 12])?;
        let masked = Tensor::new(&allocator, [1usize, 12])?;
        let mut binding = session.create_binding()?;
        binding.bind_input(session.inputs()[0].name(), &hidden)?;
        binding.bind_input(session.inputs()[1].name(), &codes)?;
        binding.bind_input(session.inputs()[2].name(), &masked)?;
        binding.bind_output(
            session.outputs()[0].name(),
            Tensor::<f32>::new(&allocator, [1usize, 12, 2017])?,
        )?;
        Ok(Self {
            binding,
            hidden,
            codes,
            masked,
            _allocator: allocator,
        })
    }
    pub fn hidden(&mut self, gpu: &Engine) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        check(unsafe { speech_hidden(gpu.decode.y.0, self.hidden.data_ptr_mut()) })?;
        #[cfg(target_arch = "aarch64")]
        self.hidden
            .try_extract_tensor_mut::<f32>()?
            .1
            .copy_from_slice(&gpu.hidden()?);
        Ok(())
    }
    pub fn update(&mut self, codes: &[i64; 12], masked: &[bool; 12]) -> Result<()> {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            check(upload(
                self.codes.data_ptr_mut(),
                codes.as_ptr().cast(),
                std::mem::size_of_val(codes),
            ))?;
            check(upload(
                self.masked.data_ptr_mut(),
                masked.as_ptr().cast(),
                std::mem::size_of_val(masked),
            ))?;
        }
        #[cfg(target_arch = "aarch64")]
        {
            self.codes
                .try_extract_tensor_mut::<i64>()?
                .1
                .copy_from_slice(codes);
            self.masked
                .try_extract_tensor_mut::<bool>()?
                .1
                .copy_from_slice(masked);
        }
        Ok(())
    }
}

pub struct SpeechSampler {
    last: Buf,
    scratch: Buf,
}
impl SpeechSampler {
    pub fn new() -> Result<Self> {
        Ok(Self {
            last: Buf::new(12 * 2017 * 4)?,
            scratch: Buf::new(16)?,
        })
    }
    pub fn draw(
        &mut self,
        logits: &ort::value::DynValue,
        frame: usize,
        books: [i32; 4],
    ) -> Result<[i32; 4]> {
        let values = logits.downcast_ref::<ort::value::TensorValueType<f32>>()?;
        if values.shape().num_elements() != 12 * 2017 {
            return Err("wrong depth logits shape".into());
        }
        #[cfg(target_arch = "x86_64")]
        let ptr = values.data_ptr();
        #[cfg(target_arch = "aarch64")]
        let copy = {
            let b = Buf::new(12 * 2017 * 4)?;
            check(unsafe { upload(b.0, values.data_ptr(), 12 * 2017 * 4) })?;
            b
        };
        #[cfg(target_arch = "aarch64")]
        let ptr = copy.0;
        let u: [f32; 4] = rand::random();
        let mut out = [0; 4];
        check(unsafe {
            sample_speech(
                ptr,
                self.last.0,
                frame as i32,
                books.as_ptr(),
                u.as_ptr(),
                self.scratch.0,
                out.as_mut_ptr(),
            )
        })?;
        Ok(out)
    }
}

pub struct SpeechTable(Buf);
impl SpeechTable {
    pub fn load(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != 12 * 2017 * 4096 {
            return Err("wrong speech codebook size".into());
        }
        Ok(Self(Buf::load(bytes)?))
    }
}

// Audio replaces selected embedding rows. Identical placeholder IDs can refer
// to different recordings, so never share text prefix snapshots across turns.
impl Engine {
    // At a speech frame boundary the next codes are on the host. The
    // suspended turn only needs its attention/convolution state and position.
    pub fn during_speech(&mut self, run: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        let pos = std::mem::replace(&mut self.pos, Buf::new(4)?);
        let cache = std::mem::take(&mut self.cache);
        let result = run(self);
        self.cache = cache;
        self.pos = pos;
        result
    }
    pub fn start_audio(&mut self, length: usize) -> Result<()> {
        self.prepare(length, length)?;
        for checkpoint in &mut self.cache.checkpoints {
            checkpoint.prefix.clear();
        }
        for (layer, state) in self.layers.iter().zip(&self.cache.states) {
            if matches!(layer.op, Op::Conv { .. }) {
                state.zero()?;
            }
        }
        Ok(())
    }
    pub fn audio_step(&self, ids: &[u32], rows: &[AudioRows], mask: i32) -> Result<u32> {
        let mut rows = rows
            .iter()
            .flat_map(|r| (r.start..r.end).map(move |i| r.buf.0.wrapping_byte_add(i * 4096)));
        for chunk in ids.chunks(CHUNK) {
            let extra = if chunk.len() > 32 {
                Some(Workspace::new(chunk.len())?)
            } else {
                None
            };
            let w = extra.as_ref().unwrap_or(&self.decode);
            unsafe {
                check(upload(self.ids.0, chunk.as_ptr().cast(), chunk.len() * 4))?;
                embed(self.vocab.0, self.ids.0, w.x.0, chunk.len() as i32);
                for (i, &id) in chunk.iter().enumerate() {
                    if id == 125031 {
                        let row = rows.next().ok_or("missing audio embeddings")?;
                        check(copy_state(w.x.0.byte_add(i * 4096), row, 4096))?;
                    }
                }
                self.layers_forward(w, chunk.len() as i32, Output::Token(mask))?;
                if extra.is_some() {
                    check(copy_state(self.decode.y.0, w.y.0, 4096))?;
                }
            }
        }
        self.token()
    }
    pub fn speech_step(
        &mut self,
        table: &SpeechTable,
        codes: &[i64; 12],
        next_is_speech: bool,
        mask: i32,
    ) -> Result<Option<u32>> {
        unsafe {
            embed_speech((table.0).0, codes.as_ptr(), self.decode.x.0);
            if next_is_speech {
                // The depth decoder consumes the normalized hidden state directly.
                // Skip vocabulary scoring and the host token read between audio frames.
                if self.cache.speech_graph.is_none() {
                    check(begin_graph())?;
                    self.layers_forward(&self.decode, 1, Output::Hidden)?;
                    let mut graph = null_mut();
                    check(end_graph(&mut graph))?;
                    self.cache.speech_graph = Some(Graph(graph));
                }
                check(replay(self.cache.speech_graph.as_ref().unwrap().0))?;
                return Ok(None);
            }
            self.layers_forward(&self.decode, 1, Output::Token(mask))?;
        }
        Ok(Some(self.token()?))
    }
    #[cfg(target_arch = "aarch64")]
    fn hidden(&self) -> Result<Vec<f32>> {
        let mut h = vec![half::bf16::ZERO; 2048];
        check(unsafe { read_hidden(self.decode.y.0, h.as_mut_ptr()) })?;
        Ok(h.into_iter().map(f32::from).collect())
    }
}

pub struct AudioRows {
    buf: Buf,
    start: usize,
    end: usize,
}
impl AudioRows {
    pub fn len(&self) -> usize {
        self.end - self.start
    }
    pub fn skip(&mut self, n: usize) {
        self.start = (self.start + n).min(self.end);
    }
}
pub fn encode_audio(
    session: &mut ort::session::Session,
    samples: &[f32],
    frames: usize,
) -> Result<AudioRows> {
    use ort::value::{Shape, TensorRefMut};
    let input = Buf::new(samples.len() * 4)?;
    check(unsafe { upload(input.0, samples.as_ptr().cast(), samples.len() * 4) })?;
    let time = Buf::new(frames * 400 * 4)?;
    let bins = Buf::new(frames * 201 * 8)?;
    let mel = Buf::new(frames * 128 * 4)?;
    check(unsafe {
        mel_gpu(
            input.0,
            samples.len() as i32,
            frames as i32,
            time.0,
            bins.0,
            mel.0,
        )
    })?;
    let shape = Shape::new([1, 128, frames as i64]);
    #[cfg(target_arch = "x86_64")]
    let view = unsafe { TensorRefMut::<f32>::from_raw(audio_memory()?, mel.0, shape)? };
    #[cfg(target_arch = "aarch64")]
    let view = {
        let mut host = vec![0f32; 128 * frames];
        check(unsafe { download(mel.0, host.as_mut_ptr().cast(), host.len() * 4) })?;
        ort::value::Tensor::from_array((shape, host))?
    };
    let mut binding = session.create_binding()?;
    binding.bind_input(session.inputs()[0].name(), &view)?;
    binding.bind_output_to_device(session.outputs()[0].name(), &audio_memory()?)?;
    let out = session.run_binding(&binding)?;
    let values = out[0].downcast_ref::<ort::value::TensorValueType<f32>>()?;
    let end = values.shape().num_elements() / 2048;
    let buf = Buf::new(end * 4096)?;
    #[cfg(target_arch = "x86_64")]
    check(unsafe { pack_audio(values.data_ptr().cast(), buf.0, end as i32) })?;
    #[cfg(target_arch = "aarch64")]
    {
        let rows: Vec<_> = values
            .try_extract_tensor()?
            .1
            .iter()
            .copied()
            .map(half::bf16::from_f32)
            .collect();
        check(unsafe { upload(buf.0, rows.as_ptr().cast(), rows.len() * 2) })?;
    }
    Ok(AudioRows { buf, start: 0, end })
}

pub fn synth_audio(
    features: &ort::value::DynValue,
    start: usize,
    finish: bool,
) -> Result<Vec<i16>> {
    let values = features.downcast_ref::<ort::value::TensorValueType<f32>>()?;
    let frames = values.shape().num_elements() / 1282;
    let end = frames * 320 - if finish { 0 } else { 480 };
    if end <= start {
        return Ok(vec![]);
    }
    let n = end - start;
    #[cfg(target_arch = "x86_64")]
    let ptr = values.data_ptr();
    #[cfg(target_arch = "aarch64")]
    let copy = {
        let b = Buf::new(frames * 1282 * 4)?;
        check(unsafe { upload(b.0, values.data_ptr(), frames * 1282 * 4) })?;
        b
    };
    #[cfg(target_arch = "aarch64")]
    let ptr = copy.0;
    let bins = Buf::new(frames * 641 * 8)?;
    let time = Buf::new(frames * 1280 * 4)?;
    let pcm = Buf::new(n * 2)?;
    let mut out = vec![0i16; n];
    check(unsafe {
        synth_gpu(
            ptr,
            frames as i32,
            bins.0,
            time.0,
            start as i32,
            n as i32,
            pcm.0,
            out.as_mut_ptr(),
        )
    })?;
    Ok(out)
}
