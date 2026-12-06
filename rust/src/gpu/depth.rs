use super::*;
use rand::seq::SliceRandom;

extern "C" {
    fn speech_group(ids: P, books: *const i32, first: i32);
    fn sample_speech(logits: P, last: P, frame: i32, u: *const f32, ids: P);
    fn read_speech(ids: P, out: *mut i32) -> i32;
    fn depth_input(p: P, bias: P, mask: P, books: P, ids: P, x: P);
    fn depth_norm(x: P, add: P, w: P, y: P, stride: i32);
    fn depth_attention(q: P, k: P, v: P, gate: P, qw: P, kw: P, y: P);
    fn depth_silu(g: P, u: P);
    fn depth_logits(x: P, books: P, ids: P, out: P);
}

impl Weights {
    fn books(&self, name: &str, shape: &[usize]) -> Result<Buf> {
        let bytes = shape.iter().product::<usize>() * 2;
        let out = Buf::new(12 * bytes)?;
        for i in 0..12 {
            let data = self.bytes(&format!("depth_embeddings.{i}.{name}.weight"), shape)?;
            check(unsafe { upload(out.0.byte_add(i * bytes), data.as_ptr().cast(), bytes) })?;
        }
        Ok(out)
    }
}

struct Layer {
    norm: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    gate: Buf,
    qn: Buf,
    kn: Buf,
    o: Buf,
    ffn_norm: Buf,
    w1: Buf,
    w2: Buf,
    w3: Buf,
}
impl Layer {
    fn load(w: &Weights, i: usize) -> Result<Self> {
        let get = |name: &str, shape: &[usize]| {
            w.get(
                &format!("depthformer.model.layers.{i}.{name}.weight"),
                shape,
            )
        };
        Ok(Self {
            norm: get("operator_norm", &[1024])?,
            q: get("self_attn.q_proj", &[1024, 1024])?,
            k: get("self_attn.k_proj", &[256, 1024])?,
            v: get("self_attn.v_proj", &[256, 1024])?,
            gate: get("self_attn.gate_proj", &[32, 1024])?,
            qn: get("self_attn.q_norm", &[32])?,
            kn: get("self_attn.k_norm", &[32])?,
            o: get("self_attn.o_proj", &[1024, 1024])?,
            ffn_norm: get("ffn_norm", &[1024])?,
            w1: get("feed_forward.w1", &[2816, 1024])?,
            w2: get("feed_forward.w2", &[1024, 2816])?,
            w3: get("feed_forward.w3", &[2816, 1024])?,
        })
    }
}

pub struct Depth {
    pub(super) table: Buf,
    graph: Option<Graph>,
    projection: Buf,
    bias: Buf,
    mask: Buf,
    books: Buf,
    book_norm: Buf,
    layers: Vec<Layer>,
    norm: Buf,
    projected: Buf,
    ids: Buf,
    x: Buf,
    y: Buf,
    res: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    gate: Buf,
    g: Buf,
    u: Buf,
    logits: Buf,
}
impl Depth {
    pub fn load(root: &Path) -> Result<Self> {
        let w = Weights::open(root)?;
        let rows = |width: usize| Buf::new(12 * width * 2);
        Ok(Self {
            table: w.get("codebook_embedding.weight", &[24204, 2048])?,
            graph: None,
            projection: w.get("depth_linear.weight", &[12288, 2048])?,
            bias: w.get("depth_linear.bias", &[12288])?,
            mask: w.get("mask_embedding", &[1024])?,
            books: w.books("embedding", &[2017, 1024])?,
            book_norm: w.books("embedding_norm", &[1024])?,
            layers: (0..3).map(|i| Layer::load(&w, i)).collect::<Result<_>>()?,
            norm: w.get("depthformer.model.embedding_norm.weight", &[1024])?,
            projected: rows(1024)?,
            ids: Buf::new(16 * 4)?,
            x: rows(1024)?,
            y: rows(1024)?,
            res: rows(1024)?,
            q: rows(1024)?,
            k: rows(256)?,
            v: rows(256)?,
            gate: rows(32)?,
            g: rows(2816)?,
            u: rows(2816)?,
            logits: Buf::new(12 * 2017 * 4)?,
        })
    }

    unsafe fn forward(&self) -> Result<()> {
        let mm = |w: &Buf, x: &Buf, y: &Buf, m, k| check(audio_mm(w.0, x.0, y.0, m, k, 12));
        depth_input(
            self.projected.0,
            self.bias.0,
            self.mask.0,
            self.books.0,
            self.ids.0,
            self.x.0,
        );
        let mut add = null_mut();
        for l in &self.layers {
            depth_norm(self.x.0, add, l.norm.0, self.y.0, 0);
            mm(&l.q, &self.y, &self.q, 1024, 1024)?;
            mm(&l.k, &self.y, &self.k, 256, 1024)?;
            mm(&l.v, &self.y, &self.v, 256, 1024)?;
            mm(&l.gate, &self.y, &self.gate, 32, 1024)?;
            depth_attention(
                self.q.0,
                self.k.0,
                self.v.0,
                self.gate.0,
                l.qn.0,
                l.kn.0,
                self.y.0,
            );
            mm(&l.o, &self.y, &self.res, 1024, 1024)?;
            depth_norm(self.x.0, self.res.0, l.ffn_norm.0, self.y.0, 0);
            mm(&l.w1, &self.y, &self.g, 2816, 1024)?;
            mm(&l.w3, &self.y, &self.u, 2816, 1024)?;
            depth_silu(self.g.0, self.u.0);
            mm(&l.w2, &self.g, &self.res, 1024, 2816)?;
            add = self.res.0;
        }
        depth_norm(self.x.0, add, self.norm.0, self.y.0, 0);
        depth_norm(self.y.0, null_mut(), self.book_norm.0, self.x.0, 1024);
        depth_logits(self.x.0, self.books.0, self.ids.0, self.logits.0);
        Ok(())
    }

    pub fn frame(
        &mut self,
        gpu: &Engine,
        sampler: &mut SpeechSampler,
        frame: usize,
    ) -> Result<[i64; 12]> {
        // Project once. All three rounds share the same language state.
        check(unsafe {
            audio_mm(
                self.projection.0,
                gpu.decode.y.0,
                self.projected.0,
                12288,
                2048,
                1,
            )
        })?;
        if self.graph.is_none() {
            let mut g = null_mut();
            unsafe {
                check(begin_graph())?;
                let result = self.forward();
                check(end_graph(&mut g))?;
                let graph = Graph(g);
                result?;
                self.graph = Some(graph);
            }
        }
        let mut order: [i32; 12] = std::array::from_fn(|i| i as i32);
        order.shuffle(&mut rand::rng());
        // Keep intermediate codes on the device. The next round consumes them
        // on the same stream, so only the completed frame needs a host read.
        let graph = self.graph.as_ref().unwrap().0;
        for (round, group) in order.chunks_exact(4).enumerate() {
            let u: [f32; 4] = rand::random();
            unsafe {
                speech_group(self.ids.0, group.as_ptr(), (round == 0) as i32);
                check(replay(graph))?;
                sample_speech(
                    self.logits.0,
                    sampler.last.0,
                    frame as i32,
                    u.as_ptr(),
                    self.ids.0,
                );
            }
        }
        let mut ids = [0; 12];
        check(unsafe { read_speech(self.ids.0, ids.as_mut_ptr()) })?;
        Ok(if ids.contains(&2016) {
            [2016; 12]
        } else {
            ids.map(i64::from)
        })
    }
}
