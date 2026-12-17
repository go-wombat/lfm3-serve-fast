use super::*;
use std::cell::OnceCell;

const RING_ROWS: usize = 2 * WINDOW;
#[repr(i32)]
enum Pass {
    Draft,
    Prefill,
    GlobalOnly,
}

unsafe fn replay_cached(slot: &OnceCell<Graph>, run: impl FnOnce() -> Result<()>) -> Result<()> {
    let graph = match slot.get() {
        Some(graph) => graph,
        None => {
            let graph = Graph::capture(run)?;
            slot.get_or_init(|| graph)
        }
    };
    check(replay(graph.0))
}

extern "C" {
    fn spark_config(mode: *const std::ffi::c_char) -> i32;
    fn download(dst: P, src: P, n: usize) -> i32;
    pub(super) fn multihead(w: P, c: P, s: P, x: P, sc: P, tmp: P, id: P, pos: P, n: i32);
    fn pack_bias(x: P, y: P) -> i32;
    fn spark_bytes() -> usize;
    fn spark_pack(x: P, w: P, tmp: P, rows: i32, k: i32) -> i32;
    fn spark_start(ids: P, start: u32, pos: u32, anchor: u32);
    fn spark_run(
        model: *const P,
        d: P,
        vocab: P,
        taps: P,
        ids: P,
        offset: i32,
        n: i32,
        mode: Pass,
        states: *const P,
        cap: i32,
        ring: i32,
    ) -> i32;
}
pub(super) struct DSpark {
    pub(super) tree: bool,
    _weights: Vec<Buf>,
    ptr: Vec<P>,
    work: Buf,
    pub(super) ids: Buf,
    taps: Buf,
    pub(super) scores: Buf,
}
pub(super) struct State {
    verify: [[OnceCell<Graph>; 7]; 2],
    draft: [OnceCell<Graph>; 8],
    pub(super) kv: Vec<Buf>,
    cap: usize,
}
impl DSpark {
    pub(super) fn load(path: &Path) -> Result<Self> {
        let mode = std::ffi::CString::new(
            std::env::var("LFM3_DSPARK_MODE").unwrap_or_else(|_| "auto".into()),
        )?;
        let fp4 = match unsafe { spark_config(mode.as_ptr()) } {
            0 => false,
            1 => true,
            -2 => {
                return Err("LFM3_DSPARK_MODE must be auto, fast, tree, draft or reference".into())
            }
            _ => return Err("DSpark requires FP8 Tensor Cores (SM 89 or newer)".into()),
        };
        let f = Weights::open(path)?;
        let tmp = (!fp4).then(|| Buf::new(32000 * 2048)).transpose()?;
        let mut weights = vec![];
        // Pointer order matches Model and Layer in draft.cuh.
        let matrix = |name: &str, rows: usize, k: usize| -> Result<Buf> {
            let x = f.get(name, &[rows, k])?;
            let stride = if fp4 { k / 2 + k / 16 } else { k + 4 };
            let y = Buf::new(rows * stride)?;
            let scratch = tmp.as_ref().map_or(null_mut(), |b| b.0);
            check(unsafe { spark_pack(x.0, y.0, scratch, rows as i32, k as i32) })?;
            Ok(y)
        };
        weights.push(matrix("fc.weight", 2048, 8192)?);
        weights.push(f.get("hidden_norm.weight", &[2048])?);
        weights.push(f.get("norm.weight", &[2048])?);
        weights.push(matrix("lm_head.weight", 32000, 2048)?);
        weights.push(f.get("markov_head.markov_w1.weight", &[128000, 256])?);
        let bias = f.get("markov_head.markov_w2.weight", &[32000, 256])?;
        let packed = Buf::new(32000 * 260)?;
        check(unsafe { pack_bias(bias.0, packed.0) })?;
        weights.push(packed);
        weights.push(f.get("confidence_head.proj.weight", &[1, 2304])?);
        weights.push(f.get("confidence_head.proj.bias", &[1])?);
        let map = f.typed("d2t", &[32000], "I64", 8)?;
        for (i, x) in map.chunks_exact(8).enumerate() {
            if !(0..128000).contains(&i64::from_le_bytes(x.try_into()?).saturating_add(i as i64)) {
                return Err("invalid DSpark vocabulary map".into());
            }
        }
        weights.push(Buf::load(map)?);
        for i in 0..4 {
            for (name, k) in [
                ("input_layernorm", 2048),
                ("post_attention_layernorm", 2048),
                ("self_attn.q_norm", 128),
                ("self_attn.k_norm", 128),
            ] {
                weights.push(f.get(&format!("layers.{i}.{name}.weight"), &[k])?);
            }
            for (name, rows, k) in [
                ("self_attn.q_proj", 2048, 2048),
                ("self_attn.k_proj", 512, 2048),
                ("self_attn.v_proj", 512, 2048),
                ("self_attn.o_proj", 2048, 2048),
                ("mlp.gate_proj", 6144, 2048),
                ("mlp.up_proj", 6144, 2048),
                ("mlp.down_proj", 2048, 6144),
            ] {
                weights.push(matrix(&format!("layers.{i}.{name}.weight"), rows, k)?);
            }
        }
        eprintln!("DSpark enabled: {}", path.display());
        let work = Buf::new(unsafe { spark_bytes() })?;
        work.zero()?;
        Ok(Self {
            tree: mode.as_bytes() == b"tree",
            ptr: weights.iter().map(|x| x.0).collect(),
            _weights: weights,
            work,
            ids: Buf::new(12 * 4)?,
            taps: Buf::new(4 * CHUNK * 4096)?,
            scores: Buf::new(8 * 128000 * 4)?,
        })
    }
    pub(super) unsafe fn tap(&self, index: usize, x: P, n: usize) -> Result<()> {
        if let Some(j) = [2, 10, 18, 22].iter().position(|&i| i == index) {
            check(copy_state(
                self.taps.0.byte_add(j * CHUNK * 4096),
                x,
                n * 4096,
            ))?
        }
        Ok(())
    }
    unsafe fn run(&self, e: &Engine, s: &State, offset: usize, n: usize, mode: Pass) -> Result<()> {
        let kv: [P; 4] = std::array::from_fn(|i| s.kv[i].0);
        check(spark_run(
            self.ptr.as_ptr(),
            self.work.0,
            e.vocab.0,
            self.taps.0,
            self.ids.0,
            offset as i32,
            n as i32,
            mode,
            kv.as_ptr(),
            s.cap as i32,
            RING_ROWS as i32,
        ))
    }
    pub(super) unsafe fn prefill(
        &self,
        e: &Engine,
        s: &State,
        start: usize,
        n: usize,
        keep_from: usize,
    ) -> Result<()> {
        for off in (0..n).step_by(128) {
            let pos = (start + off) as i32;
            check(upload(self.ids.0, (&pos as *const i32).cast(), 4))?;
            let rows = (n - off).min(128);
            // Only the global layer reads positions older than the next saved window.
            let mode = if start + off + rows <= keep_from {
                Pass::GlobalOnly
            } else {
                Pass::Prefill
            };
            self.run(e, s, off, rows, mode)?;
        }
        Ok(())
    }
}
impl State {
    pub(super) fn new(e: &Engine) -> Result<Self> {
        let mut cap = e.cache.capacity + 8;
        if e.cache.lazy {
            cap = cap.next_multiple_of(PAGE_ROWS)
        }
        let kv = (0..4)
            .map(|i| {
                if i < 3 {
                    Buf::new(RING_ROWS * 2048)
                } else if e.cache.lazy {
                    Buf::virtual_kv(cap * 2048)
                } else {
                    Buf::new(cap * 2048)
                }
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            verify: Default::default(),
            draft: Default::default(),
            kv,
            cap,
        })
    }
    pub(super) fn resize(&mut self, rows: usize) -> Result<()> {
        self.kv[3].resize_kv(rows)
    }
}
impl Engine {
    // The extra leaf occupies the last physical row but follows the anchor.
    // Commit it at position one before rewinding the rest of the proposal.
    unsafe fn accept_sibling(&self, d: &DSpark, pos: usize, row: usize) -> Result<()> {
        for (layer, state) in self.layers.iter().zip(&self.cache.states) {
            match &layer.op {
                Op::Conv { .. } => check(copy_state(
                    state.0.byte_add(((pos + 8) & 15) * 4096),
                    state.0.byte_add(((pos + 7 + row) & 15) * 4096),
                    4096,
                ))?,
                Op::Att { local, .. } => {
                    let cap = if *local { RING } else { self.cache.capacity };
                    for plane in [0, cap] {
                        check(copy_state(
                            state.0.byte_add((plane + (pos + 1) % cap) * 1024),
                            state.0.byte_add((plane + (pos + row) % cap) * 1024),
                            1024,
                        ))?;
                    }
                }
            }
        }
        for plane in 0..4 {
            let p = d.taps.0.byte_add(plane * CHUNK * 4096);
            check(copy_state(p.byte_add(4096), p.byte_add(row * 4096), 4096))?;
        }
        check(copy_state(
            self.ids.0.byte_add(4),
            self.ids.0.byte_add(row * 4),
            4,
        ))
    }

    pub(super) fn speculate(
        &mut self,
        start: usize,
        last_chunk: usize,
        limit: usize,
        mut emit: impl FnMut(u32) -> Result<bool>,
    ) -> Result<()> {
        let d = self.draft.as_ref().unwrap();
        let mut anchor = self.token()?;
        if anchor == audio::EOS || !emit(anchor)? {
            return Ok(());
        }
        let mut left = limit - 1;
        let mut pos = start;
        let tail = last_chunk.min(8);
        let mut last = tail;
        while left > 0 {
            let s = self.cache.draft.as_mut().unwrap();
            let max = left.min(8);
            if self.cache.lazy {
                for b in &mut self.cache.states {
                    b.resize_kv(pos + max)?
                }
                s.resize(pos + 8)?;
            }
            unsafe {
                if left == 1 {
                    check(upload(self.ids.0, (&anchor as *const u32).cast(), 4))?;
                    self.forward(&self.decode, 1, true)?;
                    let id = self.token()?;
                    if id != audio::EOS {
                        emit(id)?;
                    }
                    break;
                }
                // Context start, anchor position, anchor ID, seven proposals, width, sibling.
                let mut ids = [0u32; 12];
                let s = self.cache.draft.as_ref().unwrap();
                // Delay the final draft chunk until the first target token is visible.
                if pos == start {
                    d.prefill(self, s, start - last_chunk, last_chunk - tail, 0)?;
                }
                spark_start(d.ids.0, (pos - last) as u32, pos as u32, anchor);
                if pos == start {
                    d.run(self, s, last_chunk - tail, tail, Pass::Draft)?
                } else {
                    replay_cached(&s.draft[last - 1], || d.run(self, s, 0, last, Pass::Draft))?
                }
                check(download(
                    ids.as_mut_ptr().cast(),
                    d.ids.0,
                    size_of_val(&ids),
                ))?;
                let chain = (ids[10] as usize).min(max);
                let branch = ids[11] != u32::MAX && chain >= 3 && chain < max;
                let n = chain + usize::from(branch);
                let proposals = d.ids.0.byte_add(8);
                if branch {
                    check(copy_state(
                        proposals.byte_add(4 * chain),
                        d.ids.0.byte_add(44),
                        4,
                    ))?;
                }
                check(copy_state(self.ids.0, proposals, 4 * n))?;
                replay_cached(&s.verify[branch as usize][n - 2], || {
                    embed(self.vocab.0, self.ids.0, self.decode.x.0, n as i32);
                    self.layers_forward(&self.decode, n as i32, Output::Verify { branch })
                })?;
                self.sample(d.scores.0, proposals, n, branch);
                let mut out = [0u32; 8];
                check(download(out.as_mut_ptr().cast(), self.ids.0, n * 4))?;
                last = 1;
                while last < chain && ids[2 + last] == out[last - 1] {
                    last += 1
                }
                if branch && last == 1 && out[0] == ids[11] {
                    self.accept_sibling(d, pos, chain)?;
                    out[1] = out[chain];
                    last = 2;
                }
                self.remember_ids(last);
                if let Some(m) = &self.memory {
                    m.push(self.ids.0, last);
                }
                for &id in &out[..last] {
                    if id == audio::EOS || !emit(id)? {
                        return Ok(());
                    }
                }
                pos += last;
                left -= last;
                anchor = out[last - 1];
                if last < n {
                    advance(self.pos.0, last as i32 - n as i32);
                }
            }
        }
        Ok(())
    }
}
