mod audio;
mod chat;
mod gguf;
mod gpu;
mod http;
use std::path::Path;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let usage = "usage: lfm3 MODEL.gguf TOKENIZER_DIR LISTEN_ADDRESS [--dspark DIR | --dflash2 DIR | --layer-loop [START END PASSES [SCALE]] | --loop-adapter FILE | --adapter FILE]";
    if args.len() < 4 {
        return Err(usage.into());
    }
    let mut draft = None;
    let mut dflash = None;
    let looping = match &args[4..] {
        [] => None,
        [flag, dir] if flag == "--dflash2" => {
            dflash = Some(Path::new(dir));
            None
        }
        [flag, dir] if flag == "--dspark" => {
            draft = Some(Path::new(dir));
            None
        }
        [flag, path] if flag == "--loop-adapter" || flag == "--adapter" => {
            let single = flag == "--adapter";
            Some(gpu::LayerLoop {
                start: 8,
                end: 11,
                passes: if single { 1 } else { 2 },
                scale: if single { 1.0 } else { 0.5 },
                adapter: Some(path.into()),
            })
        }
        [flag, rest @ ..] if flag == "--layer-loop" => {
            let (start, end, passes) = match rest {
                [] => (8, 11, 2),
                [a, b, k] | [a, b, k, _] => (
                    a.parse::<usize>()?,
                    b.parse::<usize>()?,
                    k.parse::<usize>()?,
                ),
                _ => return Err(usage.into()),
            };
            if start > end || end >= 23 || !(2..=8).contains(&passes) {
                return Err("expected 0 <= start <= end <= 22 and 2 <= passes <= 8".into());
            }
            let scale = match rest.get(3) {
                Some(s) => s.parse::<f32>()?,
                None => 1.0 / passes as f32,
            };
            if !(scale > 0.0 && scale <= 1.0) {
                return Err("expected 0 < scale <= 1".into());
            }
            Some(gpu::LayerLoop {
                start,
                end,
                passes,
                scale,
                adapter: None,
            })
        }
        _ => return Err(usage.into()),
    };
    chat::Chat::load(
        Path::new(&args[1]),
        Path::new(&args[2]),
        looping,
        draft,
        dflash,
    )?
    .serve(&args[3])
}
