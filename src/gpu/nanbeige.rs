use super::*;
mod dflash;
use dflash::DFlash;

pub const MODEL: &str = "Nanbeige/Nanbeige4.3-3B";
pub const CONTEXT: usize = 524288;
const LAYERS: usize = 22;
const LOOPS: usize = 2;
const HIDDEN: usize = 3072;
const Q: usize = 6144;
const KV: usize = 1024;
// Permit an eight-position verification at the very end of the context.
const CAPACITY: usize = CONTEXT + PAGE / (KV * 2);
const FF: usize = 10752;
const PREFILL: usize = 4096;
const VOCAB: usize = 166144;
const EOS: u32 = 166101;

extern "C" {
    fn nb_embed(w: P, ids: P, x: P, n: i32);
    fn nb_norm(x: P, add: P, w: P, out: P, n: i32);
    fn nb_linear(w: P, ty: u32, x: P, y: P, tmp: P, rows: i32, k: i32, n: i32) -> i32;
    fn df_linear(w: P, ty: u32, x: P, y: P, tmp: P, rows: i32, k: i32, n: i32) -> i32;
    fn df_prepare4(w: P, tmp: P, ty: u32, rows: i32, k: i32, bytes: *mut usize) -> i32;
    fn df_pack(w: P, out: P, ty: u32, rows: i32, k: i32) -> i32;
    fn df_verify4(w: P, x: P, y: P, tmp: P, rows: i32, k: i32) -> i32;
    fn df_down4(w: P, gate: P, up: P, out: P, tmp: P) -> i32;
    fn df_group4(x: P, tmp: P, a: P, b: P, c: P, y: P, z: P, v: P) -> i32;
    fn nb_attention(q: P, k: P, v: P, kv: P, y: P, parts: P, pos: P, cap: i32, n: i32);
    fn nb_head(w: P, x: P, scores: P, indices: P);
}

struct Matrix {
    data: Buf,
    compact: Option<Buf>,
    packed: bool,
    ty: u32,
    input: i32,
    output: i32,
}
impl Matrix {
    fn load(
        f: &FileMap,
        name: &str,
        input: usize,
        output: usize,
        draft: Option<&DFlash>,
    ) -> Result<Self> {
        let ty = f.tensor_type(name)?;
        if !matches!(ty, 8 | 14) || (name == "output" && ty != 8) {
            return Err(format!("expected Q8_0 or Q6_K for {name}").into());
        }
        let raw = Buf::load(f.tensor(name, &[input, output], ty)?)?;
        let mut compact = None;
        let data = if let Some(d) = draft {
            let buf = Buf::new(raw.1)?;
            let (rows, k) = (output as i32, input as i32);
            if d.verify4 {
                let mut bytes = 0;
                check(unsafe { df_prepare4(raw.0, buf.0, ty, rows, k, &mut bytes) })?;
                let weights = Buf::new(bytes)?;
                check(unsafe { copy_state(weights.0, buf.0, bytes) })?;
                compact = Some(weights);
            }
            check(unsafe { df_pack(raw.0, buf.0, ty, rows, k) })?;
            buf
        } else {
            raw
        };
        Ok(Self {
            data,
            compact,
            packed: draft.is_some(),
            ty,
            input: input as i32,
            output: output as i32,
        })
    }
    fn verify4(&self) -> P {
        self.compact.as_ref().map_or(null_mut(), |buf| buf.0)
    }
    unsafe fn apply(&self, x: P, y: P, tmp: P, n: i32, verify: bool) -> Result<()> {
        if verify && !self.verify4().is_null() {
            return check(df_verify4(self.verify4(), x, y, tmp, self.output, self.input));
        }
        let run = if self.packed { df_linear } else { nb_linear };
        check(run(
            self.data.0,
            self.ty,
            x,
            y,
            tmp,
            self.output,
            self.input,
            n,
        ))
    }
}
struct Block {
    attn_norm: Buf,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    out: Matrix,
    ffn_norm: Buf,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

pub struct Nanbeige {
    graph: Option<Graph>,
    draft: Option<DFlash>,
    blocks: Vec<Block>,
    cache: Vec<Buf>,
    embeddings: Buf,
    norm: Buf,
    head: Matrix,
    ids: Buf,
    pos: Buf,
    decode: Rows,
    scratch: Buf,
    scores: Buf,
    indices: Buf,
    seen: Buf,
}

// Only the small decode buffers need stable addresses for graph replay.
struct Rows {
    x: Buf,
    normalized: Buf,
    residual: Buf,
    a: Buf,
    b: Buf,
    k: Buf,
    v: Buf,
    taps: Option<Buf>,
}

impl Rows {
    fn new(n: usize, draft: bool) -> Result<Self> {
        let rows = |width| Buf::new(n * width * 2);
        Ok(Self {
            x: rows(HIDDEN)?,
            normalized: rows(HIDDEN)?,
            residual: rows(HIDDEN)?,
            a: rows(FF)?,
            b: rows(FF)?,
            k: rows(KV)?,
            v: rows(KV)?,
            taps: draft.then(|| rows(5 * HIDDEN)).transpose()?,
        })
    }
}

impl Nanbeige {
    pub fn load(f: &FileMap, dflash: Option<&Path>) -> Result<Self> {
        if !f
            .name
            .as_deref()
            .is_some_and(|s| s.starts_with("Nanbeige4.3 3B"))
        {
            return Err("expected Nanbeige4.3-3B".into());
        }
        check(unsafe { init() })?;
        let embeddings = Buf::load(f.tensor("token_embd", &[HIDDEN, VOCAB], 8)?)?;
        let draft = dflash.map(DFlash::load).transpose()?;
        let width = if draft.is_some() { 8 } else { 1 };
        let head = Matrix::load(f, "output", HIDDEN, VOCAB, draft.as_ref())?;
        let mut blocks = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let matrix = |name, k, rows| {
                Matrix::load(f, &format!("blk.{i}.{name}"), k, rows, draft.as_ref())
            };
            let norm = |name| Buf::load(f.tensor(&format!("blk.{i}.{name}"), &[HIDDEN], 0)?);
            blocks.push(Block {
                attn_norm: norm("attn_norm")?,
                q: matrix("attn_q", HIDDEN, Q)?,
                k: matrix("attn_k", HIDDEN, KV)?,
                v: matrix("attn_v", HIDDEN, KV)?,
                out: matrix("attn_output", Q, HIDDEN)?,
                ffn_norm: norm("ffn_norm")?,
                gate: matrix("ffn_gate", HIDDEN, FF)?,
                up: matrix("ffn_up", HIDDEN, FF)?,
                down: matrix("ffn_down", FF, HIDDEN)?,
            });
        }
        let cache = (0..LAYERS * LOOPS)
            .map(|_| Buf::virtual_kv(CAPACITY * 2 * KV * 2))
            .collect::<Result<_>>()?;
        Ok(Self {
            graph: None,
            decode: Rows::new(width, draft.is_some())?,
            draft,
            blocks,
            cache,
            embeddings,
            head,
            norm: Buf::load(f.tensor("output_norm", &[HIDDEN], 0)?)?,
            ids: Buf::new(PREFILL * 4)?,
            pos: Buf::new(4)?,
            // Reuse the unpack buffer for attention partials and draft context/K/V.
            scratch: Buf::new((HIDDEN * FF).max(PREFILL * (HIDDEN + 2 * KV)) * 2)?,
            scores: Buf::new((VOCAB + 128) * width * 4)?,
            indices: Buf::new(32000 * width * 4)?,
            seen: Buf::new(VOCAB * 4)?,
        })
    }

    fn resize(&mut self, tokens: usize) -> Result<()> {
        if let Some(d) = &mut self.draft {
            d.resize(tokens)?;
        }
        for cache in &mut self.cache {
            cache.resize_kv_bytes(tokens * KV * 2)?;
        }
        Ok(())
    }

    unsafe fn prefill(&self, ids: &[u32], seen: P) -> Result<()> {
        let rows = Rows::new(ids.len().min(PREFILL), self.draft.is_some())?;
        let mut chunks = ids.chunks(PREFILL).peekable();
        while let Some(chunk) = chunks.next() {
            let n = chunk.len() as i32;
            check(upload(
                self.ids.0,
                chunk.as_ptr().cast(),
                std::mem::size_of_val(chunk),
            ))?;
            if !seen.is_null() {
                remember(self.ids.0, n, seen);
            }
            self.forward(&rows, n, chunks.peek().is_none())?;
        }
        Ok(())
    }

    unsafe fn forward(&self, rows: &Rows, n: i32, predict: bool) -> Result<()> {
        let (x, y, delta) = (rows.x.0, rows.normalized.0, rows.residual.0);
        let (a, b, k, v, tmp) = (rows.a.0, rows.b.0, rows.k.0, rows.v.0, self.scratch.0);
        let draft = self.draft.as_ref().zip(rows.taps.as_ref());
        let verify = n == 8 && !predict;
        nb_embed(self.embeddings.0, self.ids.0, x, n);
        // Share all 22 blocks, but keep independent K/V planes for each pass.
        for (pass_id, pass) in self.cache.chunks_exact(LAYERS).enumerate() {
            let mut add = null_mut();
            for (index, (layer, kv)) in self.blocks.iter().zip(pass).enumerate() {
                nb_norm(x, add, layer.attn_norm.0, y, n);
                if let Some((_, taps)) = draft {
                    DFlash::tap(pass_id * LAYERS + index, x, taps.0, n);
                }
                let grouped = verify && layer.q.compact.is_some();
                if grouped {
                    check(df_group4(
                        y,
                        tmp,
                        layer.q.verify4(),
                        layer.k.verify4(),
                        layer.v.verify4(),
                        a,
                        k,
                        v,
                    ))?;
                } else {
                    layer.q.apply(y, a, tmp, n, verify)?;
                    layer.k.apply(y, k, tmp, n, verify)?;
                    layer.v.apply(y, v, tmp, n, verify)?;
                }
                nb_attention(a, k, v, kv.0, b, tmp, self.pos.0, CAPACITY as i32, n);
                layer.out.apply(b, delta, tmp, n, verify)?;
                nb_norm(x, delta, layer.ffn_norm.0, y, n);
                if grouped {
                    check(df_group4(
                        y,
                        tmp,
                        layer.gate.verify4(),
                        layer.up.verify4(),
                        null_mut(),
                        a,
                        b,
                        null_mut(),
                    ))?;
                    check(df_down4(layer.down.verify4(), a, b, delta, tmp))?;
                } else {
                    layer.gate.apply(y, a, tmp, n, verify)?;
                    layer.up.apply(y, b, tmp, n, verify)?;
                    silu(a, b, n * FF as i32);
                    layer.down.apply(a, delta, tmp, n, verify)?;
                }
                add = delta;
            }
            nb_norm(x, delta, self.norm.0, x, n);
        }
        if let Some((d, taps)) = draft {
            d.context(self, taps.0, x, n, predict)?;
        } else if predict {
            let last = x.byte_add((n as usize - 1) * HIDDEN * 2);
            nb_head(self.head.data.0, last, self.scores.0, self.indices.0);
        }
        advance(self.pos.0, n);
        Ok(())
    }

    pub fn generate(
        &mut self,
        ids: &[u32],
        limit: usize,
        sampling: Option<Sampling>,
        mut emit: impl FnMut(u32) -> Result<bool>,
    ) -> Result<()> {
        if ids.is_empty() || ids.len() + limit > CONTEXT || ids.iter().any(|&i| i as usize >= VOCAB)
        {
            return Err("invalid Nanbeige input".into());
        }
        let s = sampling.unwrap_or(Sampling {
            temperature: 0.,
            top_p: 1.,
            min_p: 0.,
            top_k: 1,
            penalty: 1.,
        });
        if self.draft.is_some() {
            return self.speculate(ids, limit, s, emit);
        }
        let seen = if s.penalty == 1. {
            null_mut()
        } else {
            self.seen.zero()?;
            self.seen.0
        };
        self.resize(ids.len())?;
        self.pos.zero()?;
        unsafe {
            self.prefill(ids, seen)?;
            for step in 0..limit {
                if step != 0 {
                    let pos = ids.len() + step - 1;
                    if pos % (PAGE / (KV * 2)) == 0 {
                        self.resize(pos + 1)?;
                    }
                    if self.graph.is_none() {
                        self.graph = Some(Graph::capture(|| self.forward(&self.decode, 1, true))?);
                    }
                    check(replay(self.graph.as_ref().unwrap().0))?;
                }
                sample_text(
                    self.scores.0.byte_add(VOCAB * 4),
                    self.indices.0,
                    self.ids.0,
                    seen,
                    s.penalty,
                    s.temperature,
                    s.top_k,
                    s.top_p,
                    s.min_p,
                    &rand::random(),
                    null_mut(),
                    1,
                    false,
                );
                if !seen.is_null() {
                    remember(self.ids.0, 1, seen);
                }
                let mut id = 0;
                check(read_id(self.ids.0, &mut id))?;
                if id == EOS || !emit(id)? {
                    break;
                }
            }
        }
        Ok(())
    }
}
