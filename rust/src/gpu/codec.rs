use super::*;

// The server emits at most eight code frames per packet.
const ROWS: usize = 8 * 6;
extern "C" {
    fn codec_input(ids: P, a: P, b: P, x: P, w: P, bias: P, p: P, pb: P, n: i32);
    fn codec_norm(x: P, w: P, y: P, add: i32, n: i32);
    fn codec_silu(g: P, u: P, n: i32);
    fn codec_conv(p: P, w: P, out: P, n: i32);
    fn codec_attention(q: P, k: P, v: P, gate: P, qw: P, kw: P, out: P, pos: i32, n: i32);
    fn synth_gpu(
        hidden: P,
        w: P,
        bias: P,
        features: P,
        frames: i32,
        bins: P,
        time: P,
        history: i32,
        n: i32,
        pcm: P,
        host: *mut i16,
    ) -> i32;
}

enum Operator {
    Conv {
        input: Buf,
        filter: Buf,
    },
    Attention {
        q: Buf,
        k: Buf,
        v: Buf,
        gate: Buf,
        qn: Buf,
        kn: Buf,
    },
}
struct Layer {
    op: Operator,
    output: Buf,
    norm: Buf,
    post: Buf,
    ffn: Buf,
    post_ffn: Buf,
    w1: Buf,
    w2: Buf,
    w3: Buf,
}
impl Layer {
    fn load(w: &Weights, i: usize) -> Result<Self> {
        let get = |name: &str, shape: &[usize]| {
            w.get(&format!("decoder.lfm.layers.{i}.{name}.weight"), shape)
        };
        let (op, output) = if matches!(i, 2 | 4 | 6) {
            (
                Operator::Attention {
                    q: get("self_attn.q_proj", &[512, 512])?,
                    k: get("self_attn.k_proj", &[128, 512])?,
                    v: get("self_attn.v_proj", &[128, 512])?,
                    gate: get("self_attn.gate_proj", &[8, 512])?,
                    qn: get("self_attn.q_norm", &[64])?,
                    kn: get("self_attn.k_norm", &[64])?,
                },
                get("self_attn.o_proj", &[512, 512])?,
            )
        } else {
            (
                Operator::Conv {
                    input: get("conv.in_proj", &[1536, 512])?,
                    filter: get("conv.conv", &[512, 1, 7])?,
                },
                get("conv.out_proj", &[512, 512])?,
            )
        };
        Ok(Self {
            op,
            output,
            norm: get("operator_norm", &[512])?,
            post: get("post_operator_norm", &[512])?,
            ffn: get("ffn_norm", &[512])?,
            post_ffn: get("post_ffn_norm", &[512])?,
            w1: get("feed_forward.w1", &[2304, 512])?,
            w2: get("feed_forward.w2", &[512, 2304])?,
            w3: get("feed_forward.w3", &[2304, 512])?,
        })
    }
}

// History belongs to the reply. Another request can run between speech frames.
pub struct CodecStream {
    history: Vec<Buf>,
    time: Buf,
    pos: i32,
}
pub struct Codec {
    quant: Buf,
    qbias: Buf,
    project: Buf,
    pbias: Buf,
    layers: Vec<Layer>,
    norm: Buf,
    head: Buf,
    bias: Buf,
    ids: Buf,
    x: Buf,
    y: Buf,
    z: Buf,
    g: Buf,
    u: Buf,
    bins: Buf,
    pcm: Buf,
}
impl Codec {
    pub fn load(root: &Path) -> Result<Self> {
        let w = Weights::open(&root.join("audio_tokenizer"))?;
        let rows = |width: usize| Buf::new(ROWS * width * 2);
        Ok(Self {
            quant: w.get("quantizer.project_out.weight", &[256, 48])?,
            qbias: w.get("quantizer.project_out.bias", &[256])?,
            project: w.get("from_quantizer.weight", &[512, 256])?,
            pbias: w.get("from_quantizer.bias", &[512])?,
            layers: (0..8).map(|i| Layer::load(&w, i)).collect::<Result<_>>()?,
            norm: w.get("decoder.lfm.embedding_norm.weight", &[512])?,
            head: w.get("decoder.lin.weight", &[1282, 512])?,
            bias: w.get("decoder.lin.bias", &[1282])?,
            ids: Buf::new(8 * 12 * 8)?,
            x: rows(512)?,
            y: rows(512)?,
            z: rows(512)?,
            g: rows(2304)?,
            u: rows(2304)?,
            bins: Buf::new(ROWS * 641 * 8)?,
            pcm: Buf::new((ROWS * 320 + 480) * 2)?,
        })
    }
    pub fn stream(&self) -> Result<CodecStream> {
        let mut history = Vec::new();
        for l in &self.layers {
            let size = match l.op {
                Operator::Conv { .. } => (6 + ROWS) * 1536,
                Operator::Attention { .. } => 2 * (29 + ROWS) * 128,
            };
            let buf = Buf::new(size * 2)?;
            check(unsafe { clear(buf.0, size * 2) })?;
            history.push(buf);
        }
        Ok(CodecStream {
            history,
            time: Buf::new((ROWS + 3) * 1280 * 4)?,
            pos: 0,
        })
    }

    unsafe fn forward(&self, state: &CodecStream, n: i32) -> Result<()> {
        let mm = |w: &Buf, x: P, y: P, m, k| check(audio_mm(w.0, x, y, m, k, n));
        let (x, y, z, g, u) = (self.x.0, self.y.0, self.z.0, self.g.0, self.u.0);
        codec_input(
            self.ids.0,
            g,
            u,
            x,
            self.quant.0,
            self.qbias.0,
            self.project.0,
            self.pbias.0,
            n / 6,
        );
        for (l, history) in self.layers.iter().zip(&state.history) {
            codec_norm(x, l.norm.0, y, 0, n);
            let p = history.0;
            match &l.op {
                Operator::Conv { input, filter } => {
                    mm(input, y, p.byte_add(6 * 1536 * 2), 1536, 512)?;
                    codec_conv(p, filter.0, z, n);
                }
                Operator::Attention {
                    q,
                    k,
                    v,
                    gate,
                    qn,
                    kn,
                } => {
                    let values = p.byte_add((29 + ROWS) * 128 * 2);
                    mm(q, y, g, 512, 512)?;
                    mm(k, y, p.byte_add(29 * 128 * 2), 128, 512)?;
                    mm(v, y, values.byte_add(29 * 128 * 2), 128, 512)?;
                    mm(gate, y, u, 8, 512)?;
                    codec_attention(g, p, values, u, qn.0, kn.0, z, state.pos, n);
                }
            }
            mm(&l.output, z, y, 512, 512)?;
            codec_norm(y, l.post.0, x, 1, n);
            codec_norm(x, l.ffn.0, y, 0, n);
            mm(&l.w1, y, g, 2304, 512)?;
            mm(&l.w3, y, u, 2304, 512)?;
            codec_silu(g, u, n);
            mm(&l.w2, g, y, 512, 2304)?;
            codec_norm(y, l.post_ffn.0, x, 1, n);
        }
        codec_norm(x, self.norm.0, y, 0, n);
        Ok(())
    }

    pub fn pcm(
        &self,
        state: &mut CodecStream,
        codes: &[[i64; 12]],
        finish: bool,
    ) -> Result<Vec<i16>> {
        let rows = codes.len() * 6;
        assert!(rows <= ROWS);
        if rows == 0 && (!finish || state.pos == 0) {
            return Ok(Vec::new());
        }
        if rows > 0 {
            unsafe {
                check(upload(
                    self.ids.0,
                    codes.as_ptr().cast(),
                    std::mem::size_of_val(codes),
                ))?;
                self.forward(state, rows as i32)?;
            }
        }
        // The final three FFT windows overlap the next packet by 960 samples.
        // Trim 480 at the start and hold 480 until the next packet or flush.
        let history = if state.pos == 0 { 0 } else { 3 };
        let n = rows * 320 + if finish { 480 } else { 0 } - if history == 0 { 480 } else { 0 };
        let mut out = vec![0i16; n];
        check(unsafe {
            synth_gpu(
                self.y.0,
                self.head.0,
                self.bias.0,
                self.g.0,
                rows as i32,
                self.bins.0,
                state.time.0,
                history,
                n as i32,
                self.pcm.0,
                out.as_mut_ptr(),
            )
        })?;
        state.pos += rows as i32;
        Ok(out)
    }
}
