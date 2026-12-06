use super::*;

extern "C" {
    fn enc_stride2(src: P, w: P, bias: P, out: P, frames: i32, bins: i32);
    fn enc_pointwise(x: P, bias: P, out: P, bins: i32, n: i32);
    fn enc_bias(x: P, bias: P, width: i32, n: i32, gelu: i32);
    fn enc_norm(x: P, add: P, w: P, out: P, n: i32);
    fn enc_layer_norm(x: P, w: P, bias: P, n: i32);
    fn enc_silu(g: P, u: P, n: i32);
    fn enc_conv(p: P, w: P, out: P, n: i32);
    fn enc_attention(q: P, k: P, v: P, qw: P, kw: P, out: P, pos: i32, n: i32);
}

struct Linear {
    w: Buf,
    b: Buf,
}
impl Linear {
    fn load(w: &Weights, name: &str, shape: &[usize]) -> Result<Self> {
        Ok(Self {
            w: w.get(&format!("{name}.weight"), shape)?,
            b: w.get(&format!("{name}.bias"), &[shape[0]])?,
        })
    }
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
        qn: Buf,
        kn: Buf,
    },
}
struct Layer {
    op: Operator,
    output: Buf,
    norm: Buf,
    ffn: Buf,
    w1: Buf,
    w2: Buf,
    w3: Buf,
}
impl Layer {
    fn load(w: &Weights, i: usize) -> Result<Self> {
        let get = |name: &str, shape: &[usize]| {
            w.get(&format!("encoder.lfm.lfm.layers.{i}.{name}.weight"), shape)
        };
        let (op, output) = if matches!(i, 2 | 5 | 8 | 11 | 14..=16) {
            (
                Operator::Attention {
                    q: get("self_attn.q_proj", &[768, 768])?,
                    k: get("self_attn.k_proj", &[384, 768])?,
                    v: get("self_attn.v_proj", &[384, 768])?,
                    qn: get("self_attn.q_layernorm", &[96])?,
                    kn: get("self_attn.k_layernorm", &[96])?,
                },
                get("self_attn.out_proj", &[768, 768])?,
            )
        } else {
            (
                Operator::Conv {
                    input: get("conv.in_proj", &[2304, 768])?,
                    filter: get("conv.conv", &[768, 1, 3])?,
                },
                get("conv.out_proj", &[768, 768])?,
            )
        };
        Ok(Self {
            op,
            output,
            norm: get("operator_norm", &[768])?,
            ffn: get("ffn_norm", &[768])?,
            w1: get("feed_forward.w1", &[1792, 768])?,
            w2: get("feed_forward.w2", &[768, 1792])?,
            w3: get("feed_forward.w3", &[1792, 768])?,
        })
    }
}

pub struct Encoder {
    first: Linear,
    mid: Linear,
    end: Linear,
    mix_mid: Linear,
    mix_end: Linear,
    down: Linear,
    layers: Vec<Layer>,
    norm: Buf,
    ln: Linear,
    up: Linear,
    out: Linear,
}
pub struct EncoderStream {
    history: Vec<Buf>,
    capacity: usize,
    pos: i32,
}
impl Encoder {
    pub fn load(root: &Path) -> Result<Self> {
        let w = Weights::open(root)?;
        let down = |name: &str, shape: &[usize]| {
            Linear::load(&w, &format!("encoder.downsample.{name}"), shape)
        };
        Ok(Self {
            first: down("conv_in", &[256, 1, 3, 3])?,
            mid: down("conv_mid", &[256, 1, 3, 3])?,
            end: down("conv_end", &[256, 1, 3, 3])?,
            mix_mid: down("lin_mid", &[256, 256, 1, 1])?,
            mix_end: down("lin_end", &[256, 256, 1, 1])?,
            down: down("lin_out", &[768, 4096, 1])?,
            layers: (0..17).map(|i| Layer::load(&w, i)).collect::<Result<_>>()?,
            norm: w.get("encoder.lfm.lfm.embedding_norm.weight", &[768])?,
            ln: Linear::load(&w, "mlp.model.0", &[768])?,
            up: Linear::load(&w, "mlp.model.1", &[2048, 768])?,
            out: Linear::load(&w, "mlp.model.3", &[2048, 2048])?,
        })
    }
    pub fn stream(&self, capacity: usize) -> Result<EncoderStream> {
        let mut history = Vec::new();
        for layer in &self.layers {
            let size = match layer.op {
                Operator::Conv { .. } => (2 + capacity) * 2304,
                Operator::Attention { .. } => 2 * (31 + capacity) * 384,
            };
            let buf = Buf::new(size * 2)?;
            buf.zero()?;
            history.push(buf);
        }
        Ok(EncoderStream {
            history,
            capacity,
            pos: 0,
        })
    }

    pub fn encode(&self, samples: &[f32]) -> Result<Vec<AudioRows>> {
        let frames = 1 + samples.len().saturating_sub(400).div_ceil(160);
        let mut state = self.stream(frames.div_ceil(8).min(256))?;
        let mut out = Vec::new();
        for start in (0..frames).step_by(2048) {
            let left = start.saturating_sub(8);
            let end = (start + 2048).min(frames);
            let clip = &samples[left * 160..((end - 1) * 160 + 400).min(samples.len())];
            out.extend(self.chunk(&mut state, clip)?);
        }
        Ok(out)
    }

    // After the first chunk the caller retains one stride (1280 samples).
    // Only the downsampler needs that overlap. The recurrent layers keep their own state.
    pub fn chunk(&self, state: &mut EncoderStream, samples: &[f32]) -> Result<Option<AudioRows>> {
        let frames = 1 + samples.len().saturating_sub(400).div_ceil(160);
        let skip = usize::from(state.pos != 0);
        let rows = frames.div_ceil(8) - skip;
        if rows == 0 {
            return Ok(None);
        }
        assert!(rows <= state.capacity);
        let input = Buf::new(samples.len() * 4)?;
        let time = Buf::new(frames * 400 * 4)?;
        let bins = Buf::new(frames * 201 * 8)?;
        let mel = Buf::new(frames * 128 * 4)?;
        let a = Buf::new(frames.div_ceil(2) * 64 * 256 * 2)?;
        let b = Buf::new(frames.div_ceil(4) * 32 * 256 * 2)?;
        let x = Buf::new(rows * 768 * 2)?;
        let y = Buf::new(rows * 768 * 2)?;
        let z = Buf::new(rows * 768 * 2)?;
        let out = Buf::new(rows * 2048 * 2)?;
        let n = rows as i32;
        let mm = |w: &Buf, src: P, dst: P, m, k| check(unsafe { audio_mm(w.0, src, dst, m, k, n) });
        unsafe {
            check(upload(
                input.0,
                samples.as_ptr().cast(),
                std::mem::size_of_val(samples),
            ))?;
            check(mel_gpu(
                input.0,
                samples.len() as i32,
                frames as i32,
                time.0,
                bins.0,
                mel.0,
            ))?;
            enc_stride2(
                mel.0,
                self.first.w.0,
                self.first.b.0,
                a.0,
                frames as i32,
                128,
            );
            let mut t = frames.div_ceil(2) as i32;
            for (conv, mix, f) in [
                (&self.mid, &self.mix_mid, 32),
                (&self.end, &self.mix_end, 16),
            ] {
                enc_stride2(a.0, conv.w.0, conv.b.0, b.0, t, f * 2);
                t = (t + 1) / 2;
                check(audio_mm(mix.w.0, b.0, a.0, 256, 256, t * f))?;
                enc_pointwise(a.0, mix.b.0, if f == 32 { a.0 } else { b.0 }, f, t);
            }
            mm(&self.down.w, b.0.byte_add(skip * 4096 * 2), x.0, 768, 4096)?;
            enc_bias(x.0, self.down.b.0, 768, n, 0);
            // Reuse the downsampler buffers for the attention and MLP projections.
            let mut add = null_mut();
            for (l, h) in self.layers.iter().zip(&state.history) {
                enc_norm(x.0, add, l.norm.0, y.0, n);
                match &l.op {
                    Operator::Conv { input, filter } => {
                        mm(input, y.0, h.0.byte_add(2 * 2304 * 2), 2304, 768)?;
                        enc_conv(h.0, filter.0, z.0, n);
                    }
                    Operator::Attention { q, k, v, qn, kn } => {
                        let values = h.0.byte_add((31 + state.capacity) * 384 * 2);
                        mm(q, y.0, a.0, 768, 768)?;
                        mm(k, y.0, h.0.byte_add(31 * 384 * 2), 384, 768)?;
                        mm(v, y.0, values.byte_add(31 * 384 * 2), 384, 768)?;
                        enc_attention(a.0, h.0, values, qn.0, kn.0, z.0, state.pos, n);
                    }
                }
                mm(&l.output, z.0, y.0, 768, 768)?;
                enc_norm(x.0, y.0, l.ffn.0, z.0, n);
                mm(&l.w1, z.0, a.0, 1792, 768)?;
                mm(&l.w3, z.0, b.0, 1792, 768)?;
                enc_silu(a.0, b.0, n);
                mm(&l.w2, a.0, y.0, 768, 1792)?;
                add = y.0;
            }
            enc_norm(x.0, add, self.norm.0, y.0, n);
            enc_layer_norm(y.0, self.ln.w.0, self.ln.b.0, n);
            mm(&self.up.w, y.0, a.0, 2048, 768)?;
            enc_bias(a.0, self.up.b.0, 2048, n, 1);
            mm(&self.out.w, a.0, out.0, 2048, 2048)?;
            enc_bias(out.0, self.out.b.0, 2048, n, 0);
        }
        state.pos += n;
        Ok(Some(AudioRows {
            buf: out,
            len: rows,
        }))
    }
}
