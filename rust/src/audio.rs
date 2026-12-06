mod signal;
use crate::{gpu::Engine, Result};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use half::bf16;
use ort::{session::Session, value::Tensor};
use rand::seq::SliceRandom;
use serde_json::Value;
use std::path::Path;

pub const MODEL: &str = "lfm3-audio-2b";
pub const LIMIT: usize = 32768;
const INPUT: u32 = 125031;
const OUTPUT: u32 = 125032;
const SPEECH: u32 = 125012;
const MIXED: u32 = 125015;
const TEXT_END: u32 = 125014;
const EOS: u32 = 124900;
type Codes = [i64; 12];
pub struct Audio {
    encoder: Session,
    depth: Session,
    codec: Session,
    table: Vec<bf16>,
}
pub struct Input {
    pub rows: Vec<bf16>,
    pub speech: bool,
}
pub enum Event<'a> {
    BetweenFrames(&'a mut Audio, &'a mut Engine),
    Text(u32),
    Pcm(&'a [i16]),
}
pub fn encode(pcm: &[i16], wav: bool) -> Result<String> {
    Ok(B64.encode(if wav {
        signal::wav(pcm)?
    } else {
        pcm.iter().flat_map(|v| v.to_le_bytes()).collect()
    }))
}
impl Audio {
    pub fn load(root: &Path) -> Result<Self> {
        ort::init_from(std::env::current_exe()?.with_file_name("libonnxruntime.so"))?.commit();
        let open = |name: &str| -> Result<Session> {
            let builder = Session::builder()?;
            #[cfg(target_arch = "x86_64")]
            let mut builder = builder
                .with_execution_providers([ort::ep::CUDA::default()
                    .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
                    .build()
                    .error_on_failure()])
                .map_err(|e| e.to_string())?
                .with_intra_threads(1)
                .map_err(|e| e.to_string())?;
            #[cfg(target_arch = "aarch64")]
            let mut builder = builder.with_intra_threads(4).map_err(|e| e.to_string())?;
            Ok(builder
                .commit_from_file(root.join("onnx").join(format!("{name}.onnx")))?)
        };
        let bytes = std::fs::read(root.join("codebook.bf16"))?;
        if bytes.len() != 12 * 2017 * 4096 {
            return Err("wrong speech codebook size".into());
        }
        Ok(Self {
            encoder: open("audio_encoder")?,
            depth: open("depth_decoder")?,
            codec: open("codec_decoder")?,
            table: bytes
                .chunks_exact(2)
                .map(|b| bf16::from_le_bytes([b[0], b[1]]))
                .collect(),
        })
    }
    fn features(&mut self, mel: Vec<f32>) -> Result<Vec<bf16>> {
        // Bound the exported attention graph's working set on long recordings.
        // Keep 256 preceding audio tokens, aligned to the encoder's stride.
        let frames = mel.len() / 128;
        if frames > 4096 {
            let mut out = vec![];
            for start in (0..frames).step_by(2048) {
                let left = start.saturating_sub(2048);
                let end = (start + 2048).min(frames);
                let chunk = mel
                    .chunks_exact(frames)
                    .flat_map(|band| band[left..end].iter().copied())
                    .collect();
                let rows = self.features(chunk)?;
                out.extend_from_slice(&rows[(start - left) / 8 * 2048..]);
            }
            return Ok(out);
        }
        let x = Tensor::from_array(([1, 128, mel.len() / 128], mel))?;
        let out = self.encoder.run(ort::inputs![x])?;
        Ok(out[0]
            .try_extract_tensor::<f32>()?
            .1
            .iter()
            .copied()
            .map(bf16::from_f32)
            .collect())
    }
    pub fn input(&mut self, messages: &[Value], ids: &mut Vec<u32>, speech: bool) -> Result<Input> {
        let mut clips = vec![];
        for part in messages
            .iter()
            .filter_map(|m| m["content"].as_array())
            .flatten()
        {
            if part["type"] != "input_audio" {
                continue;
            }
            let a = &part["input_audio"];
            let raw = match a["format"].as_str().unwrap_or("wav") {
                "wav" => false,
                "pcm16" => true,
                _ => return Err("expected wav or 16 kHz mono pcm16".into()),
            };
            let data = B64.decode(a["data"].as_str().ok_or("missing input_audio.data")?)?;
            let samples = signal::read(&data, raw)?;
            if samples.is_empty() || samples.len() > LIMIT * 1280 {
                return Err("invalid audio length".into());
            }
            clips.push(self.features(signal::mel(&samples))?);
        }
        let mut clips = clips.into_iter();
        let mut rows = vec![];
        for id in std::mem::take(ids) {
            if id == INPUT {
                let clip = clips.next().ok_or("missing input_audio")?;
                ids.extend(std::iter::repeat_n(INPUT, clip.len() / 2048));
                rows.extend(clip);
            } else if id == OUTPUT {
                return Err("use input_audio for recordings".into());
            } else {
                ids.push(id)
            }
        }
        if clips.next().is_some() {
            return Err("unmatched audio".into());
        }
        Ok(Input { rows, speech })
    }
    fn embedding(&self, codes: &Codes) -> Vec<bf16> {
        let mut v = vec![0f32; 2048];
        for (b, &code) in codes.iter().enumerate() {
            let off = (b * 2017 + code as usize) * 2048;
            for (x, y) in v.iter_mut().zip(&self.table[off..off + 2048]) {
                *x += y.to_f32()
            }
        }
        v.into_iter().map(bf16::from_f32).collect()
    }
    fn frame(&mut self, h: Vec<f32>, history: &[Codes]) -> Result<Codes> {
        let mut rng = rand::thread_rng();
        let mut order: [usize; 12] = std::array::from_fn(|i| i);
        order.shuffle(&mut rng);
        let mut codes = [0i64; 12];
        let mut masked = [true; 12];
        for group in order.chunks(4) {
            let out = self.depth.run(ort::inputs![
                Tensor::from_array(([1, 2048], h.clone()))?,
                Tensor::from_array(([1, 12], codes.to_vec()))?,
                Tensor::from_array(([1, 12], masked.to_vec()))?
            ])?;
            let logits = out[0].try_extract_tensor::<f32>()?.1;
            for &b in group {
                let mut seen = [false; 2017];
                for prev in history.iter().rev().take(4096) {
                    seen[prev[b] as usize] = true
                }
                let mut scores: Vec<_> = logits[b * 2017..(b + 1) * 2017]
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| {
                        (
                            i,
                            if !seen[i] {
                                x
                            } else if x < 0. {
                                x * 1.1
                            } else {
                                x / 1.1
                            },
                        )
                    })
                    .collect();
                scores.select_nth_unstable_by(128, |a, b| b.1.total_cmp(&a.1));
                let max = scores[..128]
                    .iter()
                    .map(|v| v.1)
                    .fold(f32::NEG_INFINITY, f32::max);
                let best = scores[..128].choose_weighted(&mut rng, |v| (v.1 - max).exp());
                codes[b] = best?.0 as i64;
                if codes[b] == 2016 {
                    return Ok([2016; 12]);
                }
                masked[b] = false;
            }
        }
        Ok(codes)
    }
    fn pcm(&mut self, frames: &[Codes], sent: &mut usize, finish: bool) -> Result<Vec<i16>> {
        if frames.is_empty() {
            return Ok(vec![]);
        }
        // Keep causal codec history and hold back the unfinished overlap-add tail.
        let start = (*sent / 1920).saturating_sub(64);
        let frames = &frames[start..];
        let codes: Vec<_> = (0..12)
            .flat_map(|b| frames.iter().map(move |f| f[b]))
            .collect();
        let out = self.codec.run(ort::inputs![Tensor::from_array((
            [1, 12, frames.len()],
            codes
        ))?])?;
        let pcm = signal::synth(out[0].try_extract_tensor::<f32>()?.1);
        let end = pcm.len() - if finish { 0 } else { 480 };
        let result = pcm[*sent - start * 1920..end].to_vec();
        *sent += result.len();
        Ok(result)
    }
    pub fn generate(
        &mut self,
        gpu: &mut Engine,
        ids: &[u32],
        input: &Input,
        limit: usize,
        emit: impl FnMut(Event) -> Result<()>,
    ) -> Result<usize> {
        gpu.start_audio(ids.len() + limit)?;
        let mask = if input.speech { 1 } else { 2 };
        let token = gpu.audio_step(ids, &input.rows, mask)?;
        self.finish(gpu, token, *ids.last().unwrap(), mask, limit, emit)
    }
    fn finish(
        &mut self,
        gpu: &mut Engine,
        mut token: u32,
        marker: u32,
        mask: i32,
        limit: usize,
        mut emit: impl FnMut(Event) -> Result<()>,
    ) -> Result<usize> {
        let mut mixed = marker == MIXED;
        let mut speaking = marker == SPEECH;
        let mut slots = 6;
        let mut frames = vec![];
        let mut sent = 0;
        let mut count = 0;
        while count < limit {
            let mut row = vec![];
            let alternate = mixed;
            if speaking {
                let codes = self.frame(gpu.hidden()?, &frames)?;
                if codes[0] == 2016 {
                    mixed = false;
                    speaking = false;
                } else {
                    frames.push(codes);
                    if frames.len() == 2 || frames.len() % 8 == 0 {
                        emit(Event::Pcm(&self.pcm(&frames, &mut sent, false)?))?;
                    }
                }
                row = self.embedding(&codes);
                token = OUTPUT;
            } else {
                match token {
                    EOS => break,
                    TEXT_END if mixed => {
                        mixed = false;
                        speaking = true
                    }
                    TEXT_END => break,
                    SPEECH => speaking = true,
                    MIXED => {
                        mixed = true;
                        slots = 6;
                    }
                    _ => emit(Event::Text(token))?,
                }
            }
            if alternate && mixed {
                slots -= 1;
                if slots == 0 {
                    speaking = !speaking;
                    slots = if speaking { 12 } else { 6 };
                }
            }
            count += 1;
            if count < limit {
                if token == OUTPUT {
                    emit(Event::BetweenFrames(self, gpu))?;
                }
                token = gpu.audio_step(&[token], &row, mask)?;
            }
        }
        if !frames.is_empty() {
            emit(Event::Pcm(&self.pcm(&frames, &mut sent, true)?))?;
        }
        Ok(count)
    }
}

impl Audio {
    // PCM16 mono, 16 kHz. Each request owns one turn. Only complete encoder
    // windows enter the language cache until the client closes the upload.
    pub fn live(
        &mut self,
        gpu: &mut Engine,
        tok: &fastokens::Tokenizer,
        mut rx: tokio::sync::mpsc::Receiver<Result<hyper::body::Bytes>>,
        voice: bool,
        mut emit: impl FnMut(Event) -> Result<()>,
    ) -> Result<()> {
        let prefix = if voice {
            "<|startoftext|><|im_start|>system\nRespond with interleaved text and audio.<|im_end|>\n<|im_start|>user\n"
        } else {
            "<|startoftext|><|im_start|>system\nPerform live ASR.<|im_end|>\n<|im_start|>assistant\n"
        };
        let mut pending = tok.encode(prefix)?;
        gpu.start_audio(LIMIT)?;
        let mut used = 0;
        let mut buf = Vec::new();
        let mut consumed = 0;
        let mut eof = false;
        let mut blocks = 0;
        const STEP: usize = 12 * 1280;
        loop {
            let need = (consumed + STEP + 240) * 2;
            if !eof && buf.len() < need {
                match rx.blocking_recv() {
                    Some(b) => buf.extend_from_slice(&b?),
                    None => eof = true,
                }
                continue;
            }
            let last = eof && buf.len() < need;
            if buf.is_empty() {
                return Err("empty PCM stream".into());
            }
            let end = if last { buf.len() } else { need };
            let samples = signal::read(&buf[..end], true)?;
            let features = self.features(signal::mel(&samples))?;
            let rows = &features[consumed / 1280 * 2048..];
            if !voice && blocks == 31 {
                gpu.start_audio(LIMIT)?;
                pending = tok.encode(prefix)?;
                used = 0;
                blocks = 0;
            }
            pending.extend(std::iter::repeat_n(INPUT, rows.len() / 2048));
            if voice && last {
                pending.extend(tok.encode("<|im_end|>\n<|im_start|>assistant\n<|mixed_start|>")?);
            }
            used += pending.len();
            if used >= LIMIT {
                return Err("audio context exhausted".into());
            }
            let mask = if voice {
                1
            } else if last {
                2
            } else {
                3
            };
            let mut next = if pending.is_empty() {
                EOS
            } else {
                gpu.audio_step(&pending, rows, mask)?
            };
            pending.clear();
            if voice && last {
                self.finish(gpu, next, MIXED, 1, (LIMIT - used).min(1024), emit)?;
                return Ok(());
            }
            if !voice {
                for _ in 0..128 {
                    if matches!(next, TEXT_END | EOS | 124895 | 124899) {
                        break;
                    }
                    if next != 125016 {
                        emit(Event::Text(next))?;
                    }
                    used += 1;
                    if used >= LIMIT {
                        return Err("audio context exhausted".into());
                    }
                    next = gpu.audio_step(&[next], &[], mask)?;
                }
                pending.push(TEXT_END);
            }
            if last {
                return Ok(());
            }
            consumed += STEP;
            blocks += 1;
            // The exported encoder has no cache input. Retain the receptive
            // field of its local attention and convolutions, aligned to stride 8.
            let discard = consumed.saturating_sub(256 * 1280);
            buf.drain(..discard * 2);
            consumed -= discard;
        }
    }
}
