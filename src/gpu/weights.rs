use super::*;
use serde_json::Value;
pub(super) struct Weights {
    file: memmap2::Mmap,
    start: usize,
    header: Value,
}
impl Weights {
    pub(super) fn open(root: &Path) -> Result<Self> {
        let f = std::fs::File::open(root.join("model.safetensors"))?;
        let file = unsafe { memmap2::Mmap::map(&f)? };
        let len = u64::from_le_bytes(
            file.get(..8)
                .ok_or("missing safetensors header")?
                .try_into()?,
        ) as usize;
        let header =
            serde_json::from_slice(file[8..].get(..len).ok_or("short safetensors header")?)?;
        Ok(Self {
            file,
            start: 8 + len,
            header,
        })
    }
    pub(super) fn bytes(&self, name: &str, shape: &[usize]) -> Result<&[u8]> {
        self.typed(name, shape, "BF16", 2)
    }
    pub(super) fn typed(
        &self,
        name: &str,
        shape: &[usize],
        dtype: &str,
        width: usize,
    ) -> Result<&[u8]> {
        let t = &self.header[name];
        if t["dtype"] != dtype || t["shape"] != serde_json::json!(shape) {
            return Err(format!("expected {dtype} {shape:?} for {name}").into());
        }
        let [a, b]: [usize; 2] = serde_json::from_value(t["data_offsets"].clone())?;
        self.file[self.start..]
            .get(a..b)
            .filter(|s| s.len() == shape.iter().product::<usize>() * width)
            .ok_or_else(|| format!("invalid offsets for {name}").into())
    }
    pub(super) fn get(&self, name: &str, shape: &[usize]) -> Result<Buf> {
        Buf::load(self.bytes(name, shape)?)
    }
}
