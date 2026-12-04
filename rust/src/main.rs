mod chat;
mod gguf;
mod gpu;
use std::path::Path;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: lfm3 MODEL.gguf TOKENIZER_DIR LISTEN_ADDRESS".into());
    }
    chat::Chat::load(Path::new(&args[1]), Path::new(&args[2]))?.serve(&args[3])
}
