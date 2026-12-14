use memmap2::Mmap;
use std::{
    collections::HashMap,
    fs::File,
    io::{Cursor, Read, Seek},
    path::Path,
};
type Result<T> = super::Result<T>;
struct Reader<'a>(Cursor<&'a [u8]>);
impl Reader<'_> {
    fn u32(&mut self) -> Result<u32> {
        let mut b = [0; 4];
        self.0.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn size(&mut self) -> Result<usize> {
        let mut b = [0; 8];
        self.0.read_exact(&mut b)?;
        Ok(usize::try_from(u64::from_le_bytes(b))?)
    }
    fn string(&mut self) -> Result<String> {
        let n = self.size()?;
        let p = self.0.position() as usize;
        let end = p.checked_add(n).ok_or("string overflow")?;
        let s = std::str::from_utf8(self.0.get_ref().get(p..end).ok_or("truncated string")?)?
            .to_owned();
        self.0.set_position(end as u64);
        Ok(s)
    }
    fn skip(&mut self, t: u32) -> Result<()> {
        let n = match t {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => self.size()?,
            9 => {
                let ty = self.u32()?;
                if ty == 9 {
                    return Err("nested array".into());
                }
                for _ in 0..self.size()? {
                    self.skip(ty)?
                }
                return Ok(());
            }
            _ => return Err("unknown metadata type".into()),
        };
        self.0.seek_relative(n.try_into()?)?;
        Ok(())
    }
}
pub struct FileMap {
    data: Mmap,
    base: usize,
    pub architecture: Option<String>,
    pub name: Option<String>,
    entries: HashMap<String, (Vec<usize>, u32, usize)>,
}
impl FileMap {
    pub fn open(path: &Path) -> Result<Self> {
        let data = unsafe { Mmap::map(&File::open(path)?)? };
        let mut r = Reader(Cursor::new(&data));
        if r.u32()? != 0x46554747 || r.u32()? != 3 {
            return Err("expected GGUF v3".into());
        }
        let count = r.size()?;
        let mut align = 32;
        let mut name = None;
        let mut architecture = None;
        for _ in 0..r.size()? {
            let key = r.string()?;
            let ty = r.u32()?;
            if key == "general.alignment" && ty == 4 {
                align = r.u32()? as usize
            } else if key == "general.name" && ty == 8 {
                name = Some(r.string()?);
            } else if key == "general.architecture" && ty == 8 {
                architecture = Some(r.string()?);
            } else {
                r.skip(ty)?
            }
        }
        if !align.is_power_of_two() {
            return Err("bad alignment".into());
        }
        let mut entries = HashMap::new();
        for _ in 0..count {
            let name = r.string()?;
            let dims = (0..r.u32()?)
                .map(|_| r.size())
                .collect::<Result<Vec<_>>>()?;
            let ty = r.u32()?;
            let off = r.size()?;
            entries.insert(name, (dims, ty, off));
        }
        let base = (r.0.position() as usize).next_multiple_of(align);
        Ok(Self {
            data,
            base,
            architecture,
            name,
            entries,
        })
    }
    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(&format!("{name}.weight"))
    }
    pub fn tensor_type(&self, name: &str) -> Result<u32> {
        self.entries
            .get(&format!("{name}.weight"))
            .map(|entry| entry.1)
            .ok_or_else(|| format!("missing {name}").into())
    }
    pub fn tensor(&self, name: &str, shape: &[usize], ty: u32) -> Result<&[u8]> {
        let (dims, t, off) = self
            .entries
            .get(&format!("{name}.weight"))
            .ok_or_else(|| format!("missing {name}"))?;
        if dims != shape || *t != ty {
            return Err(format!("unexpected layout for {name}: {dims:?}, type {t}").into());
        }
        let n = shape.iter().product::<usize>();
        let bytes = match ty {
            0 => 4 * n,
            2 => 18 * (n / 32),
            8 => 34 * (n / 32),
            14 => 210 * (n / 256),
            27 => 8 * n,
            30 => 2 * n,
            _ => unreachable!(),
        };
        let start = self.base.checked_add(*off).ok_or("offset overflow")?;
        Ok(self
            .data
            .get(start..)
            .and_then(|s| s.get(..bytes))
            .ok_or("truncated weights")?)
    }
}
