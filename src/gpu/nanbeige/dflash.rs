use super::*;
use std::mem::{size_of, size_of_val};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Choice {
    token: u32,
    value: f32,
}
#[repr(C)]
struct Predictions {
    target: [[Choice; 128]; 8],
    draft: [[Choice; 16]; 7],
    proposal: [u32; 7],
}
#[repr(C)]
struct Request {
    anchor: u32,
    temperature: f32,
    draws: [f32; 7],
}

extern "C" {
    fn df_config() -> i32;
    fn spark_pack(x: P, w: P, tmp: P, rows: i32, k: i32) -> i32;
    fn df_bytes() -> usize;
    fn df_tap(x: P, dst: P, slot: i32, n: i32);
    fn df_run(
        model: *const P,
        work: P,
        taps: P,
        cache: *const P,
        pos: P,
        cap: i32,
        n: i32,
        emb: P,
        head: P,
        ids: P,
        scores: P,
        indices: P,
        request: P,
        predictions: P,
        fast: i32,
    ) -> i32;
    fn df_head(w: P, w4: P, x: P, scores: P, indices: P, result: P, n: i32, work: P);
    fn download(dst: P, src: P, n: usize) -> i32;
}

pub(super) struct DFlash {
    pub(super) verify4: bool,
    _weights: Vec<Buf>,
    ptr: Vec<P>,
    kv: Vec<Buf>,
    prefix: Vec<u32>,
    taps: Buf,
    work: Buf,
    request: Buf,
    result: Buf,
}

impl DFlash {
    pub(super) fn load(path: &Path) -> Result<Self> {
        let f = Weights::open(path)?;
        let mode = unsafe { df_config() };
        let verify4 = match std::env::var("NANBEIGE_VERIFY").as_deref() {
            Err(_) | Ok("q6") => false,
            Ok("nvfp4") if mode == 1 => true,
            Ok("nvfp4") => return Err("NVFP4 verification requires SM120a kernels".into()),
            _ => return Err("NANBEIGE_VERIFY expects q6 or nvfp4".into()),
        };
        let format = match mode {
            1 => "NVFP4",
            0 => "FP8",
            _ => "BF16",
        };
        let tmp = (mode == 0).then(|| Buf::new(FF * HIDDEN)).transpose()?;
        // Context projections keep their BF16 prefix for variable-length prefill.
        let pack = |raw: Buf, rows: usize, k: usize, context: bool| -> Result<Buf> {
            if mode < 0 || (context && !verify4) {
                return Ok(raw);
            }
            let offset = if context { raw.1 } else { 0 };
            let stride = if mode == 1 { k / 2 + k / 16 } else { k + 4 };
            let data = Buf::new(offset + rows * stride)?;
            let scratch = tmp.as_ref().map_or(null_mut(), |b| b.0);
            unsafe {
                if context {
                    check(copy_state(data.0, raw.0, offset))?;
                }
                check(spark_pack(
                    raw.0,
                    data.0.byte_add(offset),
                    scratch,
                    rows as i32,
                    k as i32,
                ))?;
            }
            Ok(data)
        };
        // Matches Model and Layer in dflash.cuh.
        let mut weights = vec![
            pack(
                f.get("fc.weight", &[HIDDEN, HIDDEN * 5])?,
                HIDDEN,
                HIDDEN * 5,
                true,
            )?,
            f.get("hidden_norm.weight", &[HIDDEN])?,
            f.get("norm.weight", &[HIDDEN])?,
            f.get(
                "candidate_selector.hidden_projection.weight",
                &[256, HIDDEN],
            )?,
            f.get("candidate_selector.predecessor_codebook", &[VOCAB, 256])?,
            f.get("candidate_selector.successor_codebook", &[VOCAB, 256])?,
        ];
        for i in 0..5 {
            let get = |name: &str, dims: &[usize]| f.get(&format!("layers.{i}.{name}"), dims);
            for (name, width) in [
                ("input_layernorm", HIDDEN),
                ("post_attention_layernorm", HIDDEN),
                ("self_attn.q_norm", 128),
                ("self_attn.k_norm", 128),
            ] {
                weights.push(get(&format!("{name}.weight"), &[width])?);
            }
            for (name, rows, k) in [
                ("self_attn.q_proj", Q, HIDDEN),
                ("self_attn.k_proj", KV, HIDDEN),
                ("self_attn.v_proj", KV, HIDDEN),
                ("self_attn.o_proj", HIDDEN, Q),
                ("mlp.gate_proj", FF, HIDDEN),
                ("mlp.up_proj", FF, HIDDEN),
                ("mlp.down_proj", HIDDEN, FF),
            ] {
                let raw = get(&format!("{name}.weight"), &[rows, k])?;
                weights.push(pack(raw, rows, k, rows == KV)?);
            }
            for conv in ["attention_conv", "mlp_conv"] {
                weights.push(get(&format!("{conv}.base_kernel"), &[2, 2, HIDDEN])?);
                let raw = get(&format!("{conv}.kernel_projection.weight"), &[768, HIDDEN])?;
                weights.push(if verify4 {
                    pack(raw, 768, HIDDEN, false)?
                } else {
                    raw
                });
            }
        }
        let kv = (0..5)
            .map(|_| Buf::virtual_kv(CAPACITY * 2 * KV * 2))
            .collect::<Result<_>>()?;
        let target = if verify4 { "NVFP4" } else { "Q6_K" };
        eprintln!(
            "Nanbeige DFlash2 ({format} draft, {target} verification): {}",
            path.display()
        );
        Ok(Self {
            verify4,
            ptr: weights.iter().map(|w| w.0).collect(),
            _weights: weights,
            kv,
            prefix: Vec::new(),
            taps: Buf::new(5 * CHUNK * HIDDEN * 2)?,
            work: Buf::new(unsafe { df_bytes() })?,
            request: Buf::new(size_of::<Request>())?,
            result: Buf::new(size_of::<Predictions>())?,
        })
    }

    pub(super) fn resize(&mut self, n: usize) -> Result<()> {
        for kv in &mut self.kv {
            kv.resize_kv_bytes(n * KV * 2)?;
        }
        Ok(())
    }

    pub(super) unsafe fn tap(&self, before: usize, x: P, n: i32) {
        // The checkpoint uses the residual stream after unrolled layers 1,10,22,32,40.
        if let Some(slot) = [2, 11, 23, 33, 41].iter().position(|&i| i == before) {
            df_tap(x, self.taps.0, slot as i32, n);
        }
    }

    unsafe fn run(&self, e: &Nanbeige, taps: P, n: i32, decode: bool) -> Result<()> {
        let cache: [P; 5] = std::array::from_fn(|i| self.kv[i].0);
        check(df_run(
            self.ptr.as_ptr(),
            self.work.0,
            taps,
            cache.as_ptr(),
            e.pos.0,
            CAPACITY as i32,
            n,
            e.embeddings.0,
            e.head.data.0,
            e.ids.0,
            e.scores.0,
            e.indices.0,
            self.request.0,
            self.result.0,
            (self.verify4 && decode && n == 8) as i32,
        ))
    }

    pub(super) unsafe fn context(&self, e: &Nanbeige, n: i32, predict: bool) -> Result<()> {
        self.run(e, self.taps.0, n, !predict)?;
        if predict {
            let x = e.x.0.byte_add((n as usize - 1) * HIDDEN * 2);
            df_head(
                e.head.data.0,
                null_mut(),
                x,
                e.scores.0,
                e.indices.0,
                self.result.0,
                1,
                self.work.0,
            );
        }
        Ok(())
    }

    unsafe fn cycle(&self, e: &Nanbeige) -> Result<()> {
        self.run(e, null_mut(), 8, true)?;
        e.forward(8, false)?;
        df_head(
            e.head.data.0,
            e.head.verify4,
            e.x.0,
            e.scores.0,
            e.indices.0,
            self.result.0,
            8,
            self.work.0,
        );
        Ok(())
    }
}

fn distribution<'a>(
    row: &'a mut [Choice],
    s: Sampling,
    seen: &[bool],
    path: &[u32],
) -> &'a mut [Choice] {
    if !seen.is_empty() {
        for c in row.iter_mut() {
            if seen[c.token as usize] || path.contains(&c.token) {
                c.value = if c.value < 0. {
                    c.value * s.penalty
                } else {
                    c.value / s.penalty
                };
            }
        }
        row.sort_by(|a, b| b.value.total_cmp(&a.value));
    }
    if s.temperature == 0. {
        row[0].value = 1.;
        return &mut row[..1];
    }
    let top = &mut row[..s.top_k as usize];
    let best = top[0].value;
    let mut total = 0.;
    for c in top.iter_mut() {
        c.value = ((c.value - best) / s.temperature).exp();
        total += c.value;
    }
    let mut mass = 0.;
    let mut n = 0;
    for c in top.iter() {
        mass += c.value;
        n += 1;
        if mass >= s.top_p * total {
            break;
        }
    }
    for c in &mut top[..n] {
        c.value /= mass;
    }
    &mut top[..n]
}

fn draw(p: &[Choice]) -> u32 {
    let mut u = rand::random::<f32>() * p.iter().map(|c| c.value).sum::<f32>();
    for c in p {
        u -= c.value;
        if u < 0. {
            return c.token;
        }
    }
    p.last().unwrap().token
}

// Block verification (arXiv:2403.10444). A later high p/q can rescue an
// earlier low one. Keep the longest prefix selected by the residual draws.
fn verify(block: &mut Predictions, s: Sampling, seen: &[bool]) -> (usize, u32) {
    let prob = |row: &[Choice], token| {
        row.iter()
            .find(|c| c.token == token)
            .map_or(0., |c| c.value)
    };
    let mut weight = 1.;
    let mut result = None;
    for (i, row) in block.target.iter_mut().enumerate() {
        let p = distribution(row, s, seen, &block.proposal[..i]);
        let Some(q) = block.draft.get(i) else {
            if rand::random::<f32>() < weight {
                return (i, draw(p));
            }
            break;
        };
        let id = block.proposal[i];
        let next = (weight * prob(p, id) / prob(q, id)).min(1.);
        // A certain prefix supersedes every earlier residual.
        if next == 1. {
            weight = 1.;
            continue;
        }
        let mut mass = 0.;
        for c in p.iter_mut() {
            c.value = (weight * c.value - prob(q, c.token)).max(0.);
            mass += c.value;
        }
        if weight == 1. || rand::random::<f32>() * (mass + (1. - weight)) < mass {
            result = Some((i, draw(p)));
        }
        if next == 0. {
            break;
        }
        weight = next;
    }
    result.expect("rejected block must have a residual")
}

impl Nanbeige {
    pub(super) fn speculate(
        &mut self,
        ids: &[u32],
        limit: usize,
        s: Sampling,
        mut emit: impl FnMut(u32) -> Result<bool>,
    ) -> Result<()> {
        let mut seen = if s.penalty == 1. {
            vec![]
        } else {
            vec![false; VOCAB]
        };
        if !seen.is_empty() {
            for &id in ids {
                seen[id as usize] = true;
            }
        }
        // Both KV caches retain the prompt and verified history. Recompute the final token for logits.
        let prefix = &mut self.draft.as_mut().unwrap().prefix;
        let offset = prefix
            .iter()
            .zip(&ids[..ids.len() - 1])
            .take_while(|(a, b)| a == b)
            .count();
        prefix.clear();
        self.resize(ids.len() + 8)?;
        let mut output = Predictions {
            target: [[Choice::default(); 128]; 8],
            draft: [[Choice::default(); 16]; 7],
            proposal: [0; 7],
        };
        let result = self.draft.as_ref().unwrap().result.0;
        unsafe {
            check(upload(
                self.pos.0,
                (&(offset as i32) as *const i32).cast(),
                4,
            ))?;
            let mut chunks = ids[offset..].chunks(CHUNK).peekable();
            while let Some(chunk) = chunks.next() {
                check(upload(
                    self.ids.0,
                    chunk.as_ptr().cast(),
                    size_of_val(chunk),
                ))?;
                self.forward(chunk.len() as i32, chunks.peek().is_none())?;
            }
            check(download(
                output.target.as_mut_ptr().cast(),
                result,
                size_of_val(&output.target[0]),
            ))?;
        }
        self.draft.as_mut().unwrap().prefix.extend_from_slice(ids);
        let mut anchor = draw(distribution(&mut output.target[0], s, &seen, &[]));
        if anchor == EOS || !emit(anchor)? {
            return Ok(());
        }
        if !seen.is_empty() {
            seen[anchor as usize] = true;
        }
        let mut pos = ids.len();
        let mut left = limit - 1;
        while left > 0 {
            self.resize(pos + 8)?;
            let d = self.draft.as_ref().unwrap();
            let req = Request {
                anchor,
                temperature: s.temperature,
                draws: rand::random(),
            };
            unsafe {
                // Both caches overwrite every rejected row starting at pos.
                check(upload(self.pos.0, (&(pos as i32) as *const i32).cast(), 4))?;
                check(upload(
                    d.request.0,
                    (&req as *const Request).cast(),
                    size_of_val(&req),
                ))?;
                if self.graph.is_none() {
                    self.graph = Some(Graph::capture(|| d.cycle(self))?);
                }
                check(replay(self.graph.as_ref().unwrap().0))?;
                check(download(
                    (&mut output as *mut Predictions).cast(),
                    result,
                    size_of::<Predictions>(),
                ))?;
            }
            let (accepted, bonus) = verify(&mut output, s, &seen);
            let prefix = &mut self.draft.as_mut().unwrap().prefix;
            for id in output.proposal[..accepted]
                .iter()
                .copied()
                .chain([bonus])
                .take(left)
            {
                // The new bonus token gets its KV row on the next pass.
                prefix.push(anchor);
                if id == EOS || !emit(id)? {
                    return Ok(());
                }
                if !seen.is_empty() {
                    seen[id as usize] = true;
                }
                pos += 1;
                left -= 1;
                anchor = id;
            }
        }
        Ok(())
    }
}
