use super::*;
use serde_json::Value;
extern "C" {
    fn mix_input(x: P, anchor: P, weight: f32, n: i32);
    fn adapt(x: P, sub: P, out: P, a: P, b: P, tmp: P, n: i32, k: i32, rank: i32);
}
pub(super) struct Pair {
    a: Buf,
    b: Buf,
    k: i32,
    rank: i32,
}
impl Pair {
    pub(super) unsafe fn add(&self, x: P, sub: P, out: P, tmp: P, n: i32) {
        adapt(x, sub, out, self.a.0, self.b.0, tmp, n, self.k, self.rank)
    }
}
enum Bridge {
    Projection(Pair),
    Mix(f32),
}
pub(super) struct Adapter {
    bridge: Option<(Buf, Bridge)>,
    pub tmp: Buf,
    pub layers: Vec<(Pair, Pair)>,
}
impl Adapter {
    pub(super) unsafe fn prepare(&self, index: usize, x: P, n: i32) -> Result<(usize, bool)> {
        let Some((anchor, bridge)) = &self.bridge else {
            return Ok((8, false));
        };
        if index == 8 {
            check(copy_state(anchor.0, x, n as usize * 4096))?;
        }
        if index == 12 {
            match bridge {
                Bridge::Projection(p) => p.add(anchor.0, x, x, self.tmp.0, n),
                Bridge::Mix(weight) => mix_input(x, anchor.0, *weight, n),
            }
        }
        Ok((12, index == 12))
    }
    pub fn load(path: &Path, single: bool) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let len = u64::from_le_bytes(bytes.get(..8).ok_or("missing adapter header")?.try_into()?)
            as usize;
        let (header, data) = bytes[8..]
            .split_at_checked(len)
            .ok_or("invalid adapter header length")?;
        let header: Value = serde_json::from_slice(header)?;
        if single != (header["__metadata__"]["loop"] == "none") {
            return Err(
                "use --adapter for single-pass weights and --loop-adapter for repeated layers"
                    .into(),
            );
        }
        let rank = match header["8.op.a"]["shape"][0].as_u64() {
            Some(r @ (16 | 64)) => r as usize,
            _ => return Err("expected a rank-16 or rank-64 adapter".into()),
        };
        let tensor = |name: String, rows: usize, cols: usize| -> Result<Buf> {
            let t = &header[&name];
            if t["dtype"] != "BF16" || t["shape"] != serde_json::json!([rows, cols]) {
                return Err(format!("expected BF16 [{rows},{cols}] for {name}").into());
            }
            let offsets = &t["data_offsets"];
            let start = offsets[0].as_u64().ok_or("missing tensor start")? as usize;
            let end = offsets[1].as_u64().ok_or("missing tensor end")? as usize;
            Buf::load(
                data.get(start..end)
                    .filter(|s| s.len() == rows * cols * 2)
                    .ok_or("invalid adapter offsets")?,
            )
        };
        let pair = |name: &str, k: usize| -> Result<Pair> {
            Ok(Pair {
                a: tensor(format!("{name}.a"), rank, k)?,
                b: tensor(format!("{name}.b"), 2048, rank)?,
                k: k as i32,
                rank: rank as i32,
            })
        };
        let mut layers = Vec::new();
        for i in 8..12 {
            layers.push((
                pair(&format!("{i}.op"), 2048)?,
                pair(&format!("{i}.ff"), 7680)?,
            ));
        }
        Ok(Self {
            tmp: Buf::new(CHUNK * rank * 2)?,
            bridge: if single {
                None
            } else {
                Some((
                    Buf::new(CHUNK * 4096)?,
                    match header["__metadata__"].get("input_mix") {
                        Some(value) => {
                            let weight =
                                value.as_str().ok_or("invalid input_mix")?.parse::<f32>()?;
                            if !(0.0..=1.0).contains(&weight) {
                                return Err("input_mix must be in [0,1]".into());
                            }
                            Bridge::Mix(weight)
                        }
                        None => Bridge::Projection(pair("bridge", 2048)?),
                    },
                ))
            },
            layers,
        })
    }
}
