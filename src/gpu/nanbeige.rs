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
const VOCAB: usize = 166144;
const EOS: u32 = 166101;

extern "C" {
    fn nb_embed(w: P, ids: P, x: P, n: i32);
    fn nb_norm(x: P, add: P, w: P, out: P, n: i32);
    fn nb_linear(w: P, ty: u32, x: P, y: P, tmp: P, rows: i32, k: i32, n: i32) -> i32;
    fn df_linear(w: P, ty: u32, x: P, y: P, tmp: P, rows: i32, k: i32, n: i32) -> i32;
    fn df_pack(w: P, out: P, verify4: P, ty: u32, rows: i32, k: i32) -> i32;
    fn df_verify4(w: P, x: P, y: P, tmp: P, rows: i32, k: i32) -> i32;
    fn nb_attention(q: P, k: P, v: P, kv: P, y: P, parts: P, pos: P, cap: i32, n: i32);
    fn nb_head(w: P, x: P, scores: P, indices: P);
}

struct Matrix {
    data: Buf,
    verify4: P,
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
        let mut verify4 = null_mut();
        let data = if let Some(d) = draft {
            // Only the transformer projections get a second layout for verification.
            let extra = if d.verify4 && name != "output" {
                input * output * 9 / 16
            } else {
                0
            };
            let buf = Buf::new(raw.1 + extra)?;
            if extra != 0 {
                verify4 = unsafe { buf.0.byte_add(raw.1) };
            }
            check(unsafe { df_pack(raw.0, buf.0, verify4, ty, output as i32, input as i32) })?;
            buf
        } else {
            raw
        };
        Ok(Self {
            data,
            verify4,
            packed: draft.is_some(),
            ty,
            input: input as i32,
            output: output as i32,
        })
    }
    unsafe fn apply(&self, x: P, y: P, tmp: P, n: i32, verify: bool) -> Result<()> {
        if verify && !self.verify4.is_null() {
            return check(df_verify4(self.verify4, x, y, tmp, self.output, self.input));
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
    head: Buf,
    ids: Buf,
    pos: Buf,
    x: Buf,
    normalized: Buf,
    residual: Buf,
    a: Buf,
    b: Buf,
    k: Buf,
    v: Buf,
    scratch: Buf,
    scores: Buf,
    indices: Buf,
    seen: Buf,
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
        let head = Matrix::load(f, "output", HIDDEN, VOCAB, draft.as_ref())?.data;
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
        let rows = |width| Buf::new(CHUNK * width * 2);
        Ok(Self {
            graph: None,
            draft,
            blocks,
            cache,
            embeddings,
            head,
            norm: Buf::load(f.tensor("output_norm", &[HIDDEN], 0)?)?,
            ids: Buf::new(CHUNK * 4)?,
            pos: Buf::new(4)?,
            x: rows(HIDDEN)?,
            normalized: rows(HIDDEN)?,
            residual: rows(HIDDEN)?,
            a: rows(FF)?,
            b: rows(FF)?,
            k: rows(KV)?,
            v: rows(KV)?,
            // One unpacked prefill matrix or the split attention partials.
            scratch: Buf::new(HIDDEN * FF * 2)?,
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

    unsafe fn forward(&self, n: i32, predict: bool) -> Result<()> {
        let (x, y, delta) = (self.x.0, self.normalized.0, self.residual.0);
        let (a, b, k, v, tmp) = (self.a.0, self.b.0, self.k.0, self.v.0, self.scratch.0);
        let verify = n == 8 && !predict;
        nb_embed(self.embeddings.0, self.ids.0, x, n);
        // Share all 22 blocks, but keep independent K/V planes for each pass.
        for (pass_id, pass) in self.cache.chunks_exact(LAYERS).enumerate() {
            let mut add = null_mut();
            for (index, (layer, kv)) in self.blocks.iter().zip(pass).enumerate() {
                nb_norm(x, add, layer.attn_norm.0, y, n);
                if let Some(d) = &self.draft {
                    d.tap(pass_id * LAYERS + index, x, n);
                }
                layer.q.apply(y, a, tmp, n, verify)?;
                layer.k.apply(y, k, tmp, n, verify)?;
                layer.v.apply(y, v, tmp, n, verify)?;
                nb_attention(a, k, v, kv.0, b, tmp, self.pos.0, CAPACITY as i32, n);
                layer.out.apply(b, delta, tmp, n, verify)?;
                nb_norm(x, delta, layer.ffn_norm.0, y, n);
                layer.gate.apply(y, a, tmp, n, verify)?;
                layer.up.apply(y, b, tmp, n, verify)?;
                silu(a, b, n * FF as i32);
                layer.down.apply(a, delta, tmp, n, verify)?;
                add = delta;
            }
            nb_norm(x, delta, self.norm.0, x, n);
        }
        if let Some(d) = &self.draft {
            d.context(self, n, predict)?;
        } else if predict {
            let last = x.byte_add((n as usize - 1) * HIDDEN * 2);
            nb_head(self.head.0, last, self.scores.0, self.indices.0);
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
            let mut chunks = ids.chunks(CHUNK).peekable();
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
                self.forward(n, chunks.peek().is_none())?;
            }
            for step in 0..limit {
                if step != 0 {
                    let pos = ids.len() + step - 1;
                    if pos % (PAGE / (KV * 2)) == 0 {
                        self.resize(pos + 1)?;
                    }
                    if self.graph.is_none() {
                        self.graph = Some(Graph::capture(|| self.forward(1, true))?);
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
                    &rand::random(),
                    null_mut(),
                    1,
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
