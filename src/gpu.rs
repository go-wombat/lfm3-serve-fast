mod adapter;
mod dspark;
mod m85;
pub mod nanbeige;
mod voltron;
use dspark::DSpark;
mod codec;
mod encoder;
pub use encoder::Encoder;
mod weights;
pub use codec::Codec;
use weights::Weights;
mod depth;
use super::{audio, gguf::FileMap, Result};
pub use depth::Depth;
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
    fn mel_gpu(samples: P, count: i32, frames: i32, x: P, bins: P, out: P) -> i32;
    fn audio_mm(w: P, x: P, y: P, rows: i32, k: i32, n: i32) -> i32;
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
    fn linear(w: P, x: P, y: P, tmp: P, n: i32, k: i32, rows: i32, verify: bool) -> i32;
    fn project_attention(q: P, k: P, v: P, g: P, x: P, a: P, b: P, value: P, gate: P);
    fn fused_ff(gate: P, up: P, x: P, out: P, n: i32) -> bool;
    fn silu(g: P, u: P, n: i32);
    fn conv(x: P, w: P, state: P, y: P, n: i32, verify: bool, pos: P, skip: i32, branch: bool);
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
        verify: bool,
        branch: bool,
    );
    fn pack_vocabulary(vocab: P, codes: P, scale: P) -> i32;
    fn remember(ids: P, n: i32, seen: P);
    fn sample_text(
        scores: P,
        ids: P,
        out: P,
        seen: P,
        penalty: f32,
        temp: f32,
        k: i32,
        p: f32,
        min_p: f32,
        draws: *const [f32; 8],
        proposals: P,
        rows: i32,
        branch: bool,
    );
    fn head(
        w: P,
        codes: P,
        scale: P,
        x: P,
        s: P,
        tmp: P,
        id: P,
        pos: P,
        n: i32,
        tokens: *const [u32; 8],
        masked: i32,
    );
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
        self.resize_kv_bytes(rows * 1024)
    }
    fn resize_kv_bytes(&mut self, bytes: usize) -> Result<()> {
        let Some(mapped) = &mut self.2 else {
            return Ok(());
        };
        let need = bytes.div_ceil(PAGE);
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
impl Graph {
    unsafe fn capture(run: impl FnOnce() -> Result<()>) -> Result<Self> {
        check(begin_graph())?;
        let result = run();
        let mut graph = null_mut();
        check(end_graph(&mut graph))?;
        let graph = Self(graph);
        result?;
        Ok(graph)
    }
}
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
pub const MINICO: &str = "Mincofficial/Minico-M2.1-1.7B";
pub const VOLTRON_13: &str = "Akahsizrr/voltron-1.3-mini";
pub const VOLTRON_14: &str = "Akahsizrr/voltron-1.4-mini";
#[derive(Default)]
struct Checkpoint {
    prefix: Vec<u32>,
    saved: Vec<Buf>,
}
enum Output {
    Verify { branch: bool },
    CacheOnly,
    Hidden,
    Token,
}

#[derive(Clone, Copy)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: i32,
    pub penalty: f32,
}
#[derive(Default)]
struct Cache {
    draft: Option<dspark::State>,
    sampling: Option<Sampling>,
    seen: Option<Buf>,
    lazy: bool,
    checkpoints: [Checkpoint; 2],
    graph: Option<Graph>,
    audio_graph: Option<Graph>,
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
    pub(super) text_model: &'static str,
    draft: Option<DSpark>,
    adapter: Option<adapter::Adapter>,
    cache: Cache,
    layers: Vec<Rc<Layer>>,
    vocab: Buf,
    output: Option<Buf>,
    voltron: Option<voltron::Voltron>,
    memory: Option<m85::Memory>,
    codes: Buf,
    scale: Buf,
    last: Buf,
    ids: Buf,
    pos: Buf,
    decode: Workspace,
    scores: Buf,
}
impl Engine {
    pub fn has_ngram_tables(&self) -> bool {
        self.voltron.is_some()
    }
    pub fn load(f: &FileMap, looping: Option<LayerLoop>, draft: Option<&Path>) -> Result<Self> {
        check(unsafe { init() })?;
        let mut layers = Vec::with_capacity(24);
        for i in 0..24 {
            let scale = looping
                .as_ref()
                .filter(|cfg| (cfg.start..=cfg.end).contains(&i))
                .map_or(1.0, |cfg| cfg.scale);
            layers.push(Rc::new(Layer::load(f, i, scale)?));
        }
        let adapter = looping
            .as_ref()
            .and_then(|c| {
                c.adapter
                    .as_deref()
                    .map(|path| adapter::Adapter::load(path, c.passes == 1))
            })
            .transpose()?;
        if let Some(cfg) = looping.as_ref().filter(|c| c.passes > 1) {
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
        let draft = draft.map(DSpark::load).transpose()?;
        let mut decode = Workspace::new(32)?;
        if draft.is_some() {
            decode.scratch = Buf::new(8 * 16 * 256 * 130 * 4)?;
        }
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
        let output = if f.has("output") {
            Some(Buf::load(f.tensor("output", &[2048, 128000], 14)?)?)
        } else {
            None
        };
        let voltron = if f.has("blk.2.ngram.table") {
            if draft.as_ref().is_some_and(|d| d.tree) {
                return Err("DSpark tree mode does not support Voltron n-gram tables".into());
            }
            if output.is_none() || looping.is_some() {
                return Err("Voltron requires its output weights and standard layer order".into());
            }
            Some(voltron::Voltron::load(f)?)
        } else {
            None
        };
        let text_model = match f.name.as_deref() {
            _ if voltron.is_some() => "Akahsizrr/voltron-1.2-mini",
            Some(VOLTRON_13) => VOLTRON_13,
            Some(VOLTRON_14) => VOLTRON_14,
            Some(MINICO) => MINICO,
            _ => "lfm3-1.7b",
        };
        if matches!(text_model, VOLTRON_13 | VOLTRON_14) && output.is_none() {
            return Err(format!("{text_model} requires separate output weights").into());
        }
        let memory = match std::env::var_os("LFM3_M85") {
            None => None,
            Some(dir) if text_model == VOLTRON_14 => Some(m85::Memory::load(Path::new(&dir))?),
            Some(_) => return Err("LFM3_M85 requires Voltron 1.4 Mini".into()),
        };
        check(unsafe { pack_vocabulary(output.as_ref().unwrap_or(&vocab).0, codes.0, scale.0) })?;
        Ok(Self {
            text_model,
            draft,
            adapter,
            cache: Cache::default(),
            layers,
            vocab,
            output,
            voltron,
            memory,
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
                        Op::Conv { .. } => (if self.draft.is_some() { 16 } else { 7 }) * 2048 * 2,
                        Op::Att { local, .. } => 2048 * if local { RING } else { capacity },
                    })
                })
                .collect::<Result<_>>()?;
            self.cache.states = states;
            self.cache.capacity = capacity;
            self.cache.lazy = lazy;
            if self.draft.is_some() {
                self.cache.draft = Some(dspark::State::new(self)?);
            }
        }
        self.pos.zero()
    }
    // Global KV rows survive decode. Only the convolution history and sliding
    // rings need a snapshot. A window can wrap across the end of the ring.
    fn snapshot(&mut self, slot: usize, offset: usize, restore: bool) -> Result<()> {
        let buffers = &mut self.cache.checkpoints[slot].saved;
        let target = self
            .layers
            .iter()
            .zip(&self.cache.states)
            .filter_map(|(l, b)| match l.op {
                Op::Att { local: false, .. } => None,
                Op::Att { local: true, .. } => Some((b, true)),
                Op::Conv { .. } => Some((b, false)),
            });
        let draft = self
            .cache
            .draft
            .iter()
            .flat_map(|d| d.kv[..3].iter().map(|b| (b, true)));
        let base = target.chain(draft).map(|(state, sliding)| {
            if sliding {
                (
                    state,
                    2,
                    WINDOW * 1024,
                    (offset - WINDOW) * 1024 % (state.1 / 2),
                )
            } else {
                let row = if self.draft.is_some() { offset % 16 } else { 0 };
                (state, 1, 7 * 4096, row * 4096)
            }
        });
        let extra = self
            .voltron
            .iter()
            .flat_map(|v| v.windows())
            .map(|(state, rows, width)| {
                (state, 1, rows * width, (offset - rows) * width % state.1)
            });
        for (index, (state, planes, bytes, start)) in base.chain(extra).enumerate() {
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
        }
        Ok(())
    }
    unsafe fn forward(&self, work: &Workspace, n: i32, final_chunk: bool) -> Result<()> {
        embed(self.vocab.0, self.ids.0, work.x.0, n);
        self.layers_forward(
            work,
            n,
            if final_chunk {
                Output::Token
            } else {
                Output::CacheOnly
            },
        )
    }
    unsafe fn layers_forward(&self, work: &Workspace, n: i32, output_kind: Output) -> Result<()> {
        let verify = matches!(output_kind, Output::Verify { .. });
        let branch = matches!(output_kind, Output::Verify { branch: true });
        let (x, y, z, a, b) = (work.x.0, work.y.0, work.z.0, work.a.0, work.b.0);
        for (index, (l, state)) in self.layers.iter().zip(&self.cache.states).enumerate() {
            // The final layer is a seven-tap convolution followed by token-local
            // operations. Only its last output and seven history rows survive.
            let last = index + 1 == self.layers.len();
            let skip = if last && !verify { (n - 7).max(0) } else { 0 };
            let x = x.byte_add(skip as usize * 4096);
            let n = n - skip;
            let proj = |w: &Buf, input, out, k, rows| {
                check(linear(w.0, input, out, work.scratch.0, n, k, rows, verify))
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
            if index == 0 || skip > 0 || (last && n > 7) || changed {
                rms_norm(x, l.before.0, y, n, 0);
            }
            match &l.op {
                Op::Conv {
                    input,
                    filter,
                    output,
                } => {
                    proj(input, y, a, 2048, 6144)?;
                    let pos = self.draft.as_ref().map_or(null_mut(), |_| self.pos.0);
                    conv(a, filter.0, state.0, z, n, verify, pos, skip, branch);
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
                        verify,
                        branch,
                    );
                    proj(output, z, y, 2048, 2048)?;
                }
            }
            if let Some(((op, _), tmp)) = extra {
                op.add(z, null_mut(), y, tmp, n);
            }
            residual_norm(y, l.after.0, x, l.ff.0, n);
            if !verify || !fused_ff(l.gate.0, l.up.0, y, a, n) {
                proj(&l.gate, y, a, 2048, 7680)?;
                proj(&l.up, y, b, 2048, 7680)?;
                silu(a, b, n * 7680);
            }
            proj(&l.down, a, y, 7680, 2048)?;
            if let Some(((_, ff), tmp)) = extra {
                ff.add(a, null_mut(), y, tmp, n);
            }
            // The last convolution reads a trimmed slice at the start of y.
            if let Some(v) = self.voltron.as_ref().filter(|_| index % 4 == 2) {
                rms_norm(y, l.post.0, x, n, 1);
                v.apply(index, work, self.ids.0, self.pos.0, n)?;
                rms_norm(x, self.layers[index + 1].before.0, y, n, 0);
            } else if last || (index + 2 == self.layers.len() && n > 7) {
                rms_norm(y, l.post.0, x, n, 1);
            } else {
                residual_norm(y, l.post.0, x, self.layers[index + 1].before.0, n);
            }
            if let Some(d) = &self.draft {
                d.tap(index, x, n as usize)?;
            }
        }
        if verify {
            rms_norm(x, self.last.0, y, n, 0);
            dspark::multihead(
                self.output.as_ref().unwrap_or(&self.vocab).0,
                self.codes.0,
                self.scale.0,
                y,
                self.draft.as_ref().unwrap().scores.0,
                work.scratch.0,
                self.ids.0,
                self.pos.0,
                n,
            );
            if let Some(m) = &self.memory {
                m.apply(self, y, n, branch);
            }
            return Ok(());
        }
        if !matches!(output_kind, Output::CacheOnly) {
            rms_norm(x.byte_add((n as usize - 1) * 4096), self.last.0, y, 1, 0);
        }
        if let Output::Token = output_kind {
            self.score(work, n, 0);
            if let Some(m) = &self.memory {
                m.apply(self, y, 1, false);
            }
        } else {
            advance(self.pos.0, n)
        }
        Ok(())
    }
    unsafe fn score(&self, work: &Workspace, n: i32, mask: i32) {
        head(
            self.output.as_ref().unwrap_or(&self.vocab).0,
            self.codes.0,
            self.scale.0,
            work.y.0,
            self.scores.0,
            self.decode.scratch.0,
            self.ids.0,
            self.pos.0,
            n,
            &audio::MASKED_IDS,
            mask,
        );
    }
    fn set_sampling(&mut self, sampling: Option<Sampling>) -> Result<()> {
        self.cache.sampling = sampling;
        if sampling.is_some_and(|s| s.penalty != 1.) {
            if self.cache.seen.is_none() {
                self.cache.seen = Some(Buf::new(128000 * 4)?);
            }
            self.cache.seen.as_ref().unwrap().zero()?;
        } else {
            self.cache.seen = None;
        }
        Ok(())
    }
    // Sample after graph replay so each step gets fresh draws and request settings.
    unsafe fn sample(&self, scores: P, proposals: P, rows: usize, branch: bool) {
        if let Some(s) = self.cache.sampling {
            let seen = self.cache.seen.as_ref().map_or(null_mut(), |b| b.0);
            sample_text(
                scores,
                self.decode.scratch.0,
                self.ids.0,
                seen,
                s.penalty,
                s.temperature,
                s.top_k,
                s.top_p,
                s.min_p,
                &rand::random(),
                proposals,
                rows as i32,
                branch,
            );
        }
    }
    fn remember_ids(&self, count: usize) {
        if let Some(seen) = &self.cache.seen {
            unsafe { remember(self.ids.0, count as i32, seen.0) };
        }
    }
    fn upload_prompt(&self, chunk: &[u32]) -> Result<()> {
        unsafe { check(upload(self.ids.0, chunk.as_ptr().cast(), chunk.len() * 4))? }
        self.remember_ids(chunk.len());
        Ok(())
    }
    fn token(&self) -> Result<u32> {
        unsafe { self.sample(self.scores.0, null_mut(), 1, false) };
        self.remember_ids(1);
        if let Some(m) = &self.memory {
            m.push(self.ids.0, 1);
        }
        let mut id = 0;
        check(unsafe { read_id(self.ids.0, &mut id) })?;
        Ok(id)
    }
    pub fn generate(
        &mut self,
        ids: &[u32],
        limit: usize,
        sampling: Option<Sampling>,
        mut emit: impl FnMut(u32) -> Result<bool>,
    ) -> Result<()> {
        if ids.is_empty() || limit == 0 || limit > LIMIT || ids.iter().any(|&i| i >= 128000) {
            return Err("invalid tokens or limit".into());
        }
        self.prepare(ids.len() + limit - 1, ids.len())?;
        self.set_sampling(sampling)?;
        if let Some(m) = &self.memory {
            m.begin(ids)?;
        }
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
        if let Some(d) = &mut self.cache.draft {
            d.resize(ids.len() + 8)?;
        }
        if let Some(slot) = hit {
            self.snapshot(slot, offset, true)?;
            // Reused KV rows still count towards the repetition penalty.
            if self.cache.seen.is_some() {
                for chunk in ids[..offset].chunks(CHUNK) {
                    self.upload_prompt(chunk)?;
                }
            }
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
        let tail = if tail >= WINDOW { tail } else { 0 };
        let rows = (ids.len() - offset).min(CHUNK);
        let prompt = if rows > 32 {
            Some(Workspace::new(rows)?)
        } else {
            None
        };
        let mut last_chunk = 0;
        while offset < ids.len() {
            let mut end = (offset + CHUNK).min(ids.len());
            if offset < boundary {
                end = end.min(boundary);
            } else if offset < tail {
                end = tail;
            }
            let chunk = &ids[offset..end];
            self.upload_prompt(chunk)?;
            unsafe {
                self.forward(
                    prompt.as_ref().unwrap_or(&self.decode),
                    chunk.len() as i32,
                    end == ids.len(),
                )?;
                if let (Some(d), Some(state)) = (&self.draft, &self.cache.draft) {
                    last_chunk = chunk.len();
                    if end < ids.len() {
                        d.prefill(
                            self,
                            state,
                            offset,
                            chunk.len(),
                            boundary.saturating_sub(WINDOW),
                        )?;
                    }
                }
            }
            offset = end;
            if offset == boundary || offset == tail {
                let slot = usize::from(offset != boundary);
                self.cache.checkpoints[slot].prefix.clear();
                self.snapshot(slot, offset, false)?;
                self.cache.checkpoints[slot]
                    .prefix
                    .extend_from_slice(&ids[..offset]);
            }
        }
        drop(prompt);
        if self.draft.is_some() {
            return self.speculate(ids.len(), last_chunk, limit, emit);
        }
        for i in 0..limit {
            if i != 0 {
                let row = ids.len() + i - 1;
                if row % PAGE_ROWS == 0 {
                    for state in &mut self.cache.states {
                        state.resize_kv(row + 1)?;
                    }
                }
                unsafe {
                    if self.cache.graph.is_none() {
                        self.cache.graph =
                            Some(Graph::capture(|| self.forward(&self.decode, 1, true))?);
                    }
                    check(replay(self.cache.graph.as_ref().unwrap().0))?;
                }
            }
            let id = self.token()?;
            if id == audio::EOS || !emit(id)? {
                break;
            }
        }
        Ok(())
    }
}

pub struct SpeechSampler {
    last: Buf,
}
impl SpeechSampler {
    pub fn new() -> Result<Self> {
        Ok(Self {
            last: Buf::new(12 * 2017 * 4)?,
        })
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
    pub fn start_audio(&mut self, length: usize, sampling: Option<Sampling>) -> Result<()> {
        self.prepare(length, length)?;
        self.set_sampling(sampling)?;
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
    // Text and speech both supply an embedding in decode.x. Capture the shared
    // backbone once. Masks and random sampling change between steps.
    unsafe fn audio_decode(&mut self) -> Result<()> {
        if self.cache.audio_graph.is_none() {
            self.cache.audio_graph = Some(Graph::capture(|| {
                self.layers_forward(&self.decode, 1, Output::Hidden)
            })?);
        }
        check(replay(self.cache.audio_graph.as_ref().unwrap().0))
    }
    pub fn audio_token(&self, mask: audio::Mask) -> Result<u32> {
        // The backbone already advanced the position. Only text needs the vocabulary.
        unsafe { self.score(&self.decode, 0, mask as i32) };
        self.token()
    }
    pub fn audio_step(&mut self, ids: &[u32], rows: &[AudioRows]) -> Result<()> {
        let mut rows = rows
            .iter()
            .flat_map(|r| (0..r.len).map(move |i| r.buf.0.wrapping_byte_add(i * 4096)));
        let chunks = ids.chunks(CHUNK);
        let last = chunks.len() - 1;
        for (index, chunk) in chunks.enumerate() {
            let extra = if chunk.len() > 32 {
                Some(Workspace::new(chunk.len())?)
            } else {
                None
            };
            let w = extra.as_ref().unwrap_or(&self.decode);
            self.upload_prompt(chunk)?;
            unsafe {
                embed(self.vocab.0, self.ids.0, w.x.0, chunk.len() as i32);
                for (i, &id) in chunk.iter().enumerate() {
                    if id == audio::INPUT {
                        let row = rows.next().ok_or("missing audio embeddings")?;
                        check(copy_state(w.x.0.byte_add(i * 4096), row, 4096))?;
                    }
                }
                if index != last {
                    self.layers_forward(w, chunk.len() as i32, Output::CacheOnly)?;
                    continue;
                }
                if chunk.len() == 1 {
                    self.audio_decode()?;
                    continue;
                }
                self.layers_forward(w, chunk.len() as i32, Output::Hidden)?;
                if extra.is_some() {
                    check(copy_state(self.decode.y.0, w.y.0, 4096))?;
                }
            }
        }
        Ok(())
    }
    pub fn speech_step(&mut self, depth: &Depth, codes: &[i64; 12]) -> Result<()> {
        unsafe {
            embed_speech(depth.table.0, codes.as_ptr(), self.decode.x.0);
            self.audio_decode()
        }
    }
}

pub struct AudioRows {
    buf: Buf,
    len: usize,
}
impl AudioRows {
    pub fn len(&self) -> usize {
        self.len
    }
}
