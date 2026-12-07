use super::*;
extern "C" {
    fn host_table(p: *mut P, data: *const c_void, bytes: usize) -> i32;
    fn free_table(p: P);
    fn remember_ids(ids: P, pos: P, history: P, n: i32);
    fn ngram(
        x: P,
        emb: P,
        kv: P,
        ids: P,
        pos: P,
        history: P,
        hash: P,
        table: P,
        proj: P,
        weights: P,
        state: P,
        dim: i32,
        n: i32,
    ) -> i32;
}
enum Table {
    Gpu(Buf),
    Host(P),
}
impl Drop for Table {
    fn drop(&mut self) {
        if let Self::Host(p) = self {
            unsafe { free_table(*p) }
        }
    }
}
struct Bank {
    hash: Buf,
    table: Table,
    proj: Buf,
    gate: Buf,
    state: Buf,
    dim: usize,
}
pub(super) struct Voltron {
    history: Buf,
    banks: Vec<Bank>,
}
impl Voltron {
    pub(super) fn load(f: &FileMap) -> Result<Self> {
        let ram = std::env::var("VOLTRON_TABLES").as_deref() == Ok("ram");
        let mut banks = Vec::new();
        for i in (2..=22).step_by(4) {
            let key = |name: &str| format!("blk.{i}.ngram.{name}");
            let dim = if i % 8 == 2 { 1536 } else { 3072 };
            let hash = f.tensor(&key("hash"), &[52], 27)?;
            let values: Vec<_> = hash
                .chunks_exact(8)
                .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
                .collect();
            let mut rows = 0;
            for h in 0..24 {
                if values[4 + h] <= 0 || values[28 + h] != rows {
                    return Err("invalid n-gram offsets".into());
                }
                rows += values[4 + h];
            }
            let data = f.tensor(
                &key("table"),
                &[dim / 24, (rows as usize).next_multiple_of(128)],
                30,
            )?;
            let table = if ram {
                let mut p = null_mut();
                check(unsafe { host_table(&mut p, data.as_ptr().cast(), data.len()) })?;
                Table::Host(p)
            } else {
                Table::Gpu(Buf::load(data)?)
            };
            banks.push(Bank {
                hash: Buf::load(hash)?,
                table,
                dim,
                proj: Buf::load(f.tensor(&key("kv"), &[dim, 4096], 30)?)?,
                gate: Buf::load(f.tensor(&key("gate"), &[16385], 30)?)?,
                state: Buf::new(2048 * 4096)?,
            });
        }
        eprintln!(
            "Voltron 1.2 Mini: six n-gram tables in {}",
            if ram { "RAM" } else { "VRAM" }
        );
        Ok(Self {
            history: Buf::new(2048 * 4)?,
            banks,
        })
    }
    pub(super) fn windows(&self) -> impl Iterator<Item = (&Buf, usize, usize)> {
        std::iter::once((&self.history, 3, 4)).chain(self.banks.iter().map(|b| (&b.state, 6, 4096)))
    }
    pub(super) unsafe fn apply(
        &self,
        i: usize,
        w: &Workspace,
        ids: P,
        pos: P,
        n: i32,
    ) -> Result<()> {
        if i == 2 {
            remember_ids(ids, pos, self.history.0, n)
        }
        let b = &self.banks[(i - 2) / 4];
        let table = match &b.table {
            Table::Gpu(v) => v.0,
            Table::Host(p) => *p,
        };
        check(ngram(
            w.x.0,
            w.a.0,
            w.b.0,
            ids,
            pos,
            self.history.0,
            b.hash.0,
            table,
            b.proj.0,
            b.gate.0,
            b.state.0,
            b.dim as i32,
            n,
        ))
    }
}
