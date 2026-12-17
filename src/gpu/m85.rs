// Optional Voltron 1.4 memory. The model and the six lookup tables stay on GPU.
use super::*;

extern "C" {
    fn m85_bytes() -> usize;
    fn m85_push(state: P, ids: P, count: i32);
    fn m85_apply(
        weights: *const P,
        state: P,
        output: P,
        x: P,
        scores: P,
        scratch: P,
        proposals: P,
        ids: P,
        pos: P,
        rows: i32,
        branch: bool,
    );
}

pub(super) struct Memory {
    _weights: Vec<Buf>,
    ptr: Vec<P>,
    state: Buf,
}

impl Memory {
    pub(super) fn load(root: &Path) -> Result<Self> {
        let w = Weights::open(root)?;
        // Order matches m85::Weights in m85.cuh.
        let mut weights = vec![
            Buf::load(w.typed("router.weight", &[4, 2048], "F32", 4)?)?,
            Buf::load(w.typed("router.bias", &[4], "F32", 4)?)?,
            Buf::load(w.typed("classes", &[128000], "I8", 1)?)?,
            Buf::load(w.typed("centroids", &[4096, 2048], "F16", 2)?)?,
            Buf::load(w.typed("chart_conf", &[4096], "F32", 4)?)?,
            Buf::load(w.typed("u_q", &[4096, 2048, 16], "I8", 1)?)?,
            Buf::load(w.typed("u_scale", &[4096], "F16", 2)?)?,
            Buf::load(w.typed("v_q", &[4096, 16, 2048], "I8", 1)?)?,
            Buf::load(w.typed("v_scale", &[4096], "F16", 2)?)?,
            Buf::load(w.typed("bias", &[4096, 2048], "F16", 2)?)?,
            w.get("morph_to_lat.weight", &[256, 2048])?,
            w.get("student_to_lat.weight", &[256, 2048])?,
            w.get("refiner.w_gate_up.weight", &[2048, 2048])?,
            w.get("refiner.w_down.weight", &[2048, 1024])?,
            w.get("lat_to_hid.0.weight", &[512, 256])?,
            w.get("lat_to_hid.2.weight", &[2048, 512])?,
            Buf::load(w.typed("refiner.step_emb", &[4, 2048], "F32", 4)?)?,
            Buf::load(w.typed("refiner.rms_weight", &[2048], "F32", 4)?)?,
            Buf::load(w.typed("loop_step_scales", &[4], "F32", 4)?)?,
            Buf::load(w.typed("morphism_scale", &[], "F32", 4)?)?,
            Buf::load(w.typed("boundary_boost", &[], "F32", 4)?)?,
            Buf::load(w.typed("view", &[6], "F32", 4)?)?,
            Buf::load(w.typed("sheaf.stalk_proj.weight", &[32, 256], "F32", 4)?)?,
            Buf::load(w.typed("sheaf.omega_proj.weight", &[8, 32], "F32", 4)?)?,
            Buf::load(w.typed("sheaf.omega_proj.bias", &[8], "F32", 4)?)?,
            Buf::load(w.typed("rho", &[8, 8, 32, 32], "F32", 4)?)?,
            Buf::load(w.typed("eta", &[], "F32", 4)?)?,
            Buf::load(w.typed("sheaf.out_proj.weight", &[256, 224], "F32", 4)?)?,
            Buf::load(w.typed("sheaf.trust_head.0.weight", &[32, 7], "F32", 4)?)?,
            Buf::load(w.typed("sheaf.trust_head.0.bias", &[32], "F32", 4)?)?,
            Buf::load(w.typed("sheaf.trust_head.2.weight", &[1, 32], "F32", 4)?)?,
            Buf::load(w.typed("sheaf.trust_head.2.bias", &[1], "F32", 4)?)?,
            Buf::load(w.typed("halt_head.0.weight", &[32, 5], "F32", 4)?)?,
            Buf::load(w.typed("halt_head.0.bias", &[32], "F32", 4)?)?,
            Buf::load(w.typed("halt_head.2.weight", &[1, 32], "F32", 4)?)?,
            Buf::load(w.typed("halt_head.2.bias", &[1], "F32", 4)?)?,
        ];
        for (name, width) in [
            ("counts.mmap", 4),
            ("scale.mmap", 2),
            ("val_q.mmap", 256),
            ("tok_ids.mmap", 32),
            ("tok_hybrid_m8.mmap", 16),
        ] {
            let f = std::fs::File::open(root.join("m1_ssd").join(name))?;
            if f.metadata()?.len() != (6 << 20) * width {
                return Err(format!("invalid M8.5 table size for {name}").into());
            }
            let table = unsafe { memmap2::Mmap::map(&f)? };
            weights.push(Buf::load(&table)?);
        }
        let ptr = weights.iter().map(|b| b.0).collect();
        let state = Buf::new(unsafe { m85_bytes() })?;
        eprintln!("Voltron 1.4 experimental M8.5 enabled: {}", root.display());
        Ok(Self {
            _weights: weights,
            ptr,
            state,
        })
    }

    pub(super) fn begin(&self, ids: &[u32]) -> Result<()> {
        self.state.zero()?;
        let mut past = [0u32; 6];
        for (slot, &id) in past.iter_mut().zip(ids.iter().rev()) {
            *slot = id;
        }
        unsafe {
            check(upload(
                self.state.0,
                past.as_ptr().cast(),
                size_of_val(&past),
            ))
        }
    }

    pub(super) fn push(&self, ids: P, n: usize) {
        unsafe { m85_push(self.state.0, ids, n as i32) }
    }

    pub(super) unsafe fn apply(&self, e: &Engine, x: P, n: i32, branch: bool) {
        let (scores, proposals) = if n > 1 {
            let d = e.draft.as_ref().unwrap();
            (d.scores.0, d.ids.0.byte_add(8))
        } else {
            (e.scores.0, null_mut())
        };
        m85_apply(
            self.ptr.as_ptr(),
            self.state.0,
            e.output.as_ref().unwrap().0,
            x,
            scores,
            e.decode.scratch.0,
            proposals,
            e.ids.0,
            e.pos.0,
            n,
            branch,
        );
    }
}
