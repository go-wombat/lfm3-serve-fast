mod signal;
use crate::{
    gpu::{audio_memory, AudioRows, Engine, SpeechSampler, SpeechTable},
    Result,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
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
    table: SpeechTable,
}
pub struct Input {
    pub rows: Vec<AudioRows>,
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
            Ok(builder.commit_from_file(root.join("onnx").join(format!("{name}.onnx")))?)
        };
        Ok(Self {
            encoder: open("audio_encoder")?,
            depth: open("depth_decoder")?,
            codec: open("codec_decoder")?,
            table: SpeechTable::load(&std::fs::read(root.join("codebook.bf16"))?)?,
        })
    }
    fn features(&mut self, samples: &[f32]) -> Result<Vec<AudioRows>> {
        let frames = 1 + samples.len().saturating_sub(400).div_ceil(160);
        if frames <= 4096 {
            return Ok(vec![crate::gpu::encode_audio(
                &mut self.encoder,
                samples,
                frames,
            )?]);
        }
        let mut out = vec![];
        for start in (0..frames).step_by(2048) {
            let left = start.saturating_sub(2048);
            let end = (start + 2048).min(frames);
            let clip = &samples[left * 160..((end - 1) * 160 + 400).min(samples.len())];
            let mut rows = crate::gpu::encode_audio(&mut self.encoder, clip, end - left)?;
            rows.skip((start - left) / 8);
            out.push(rows);
        }
        Ok(out)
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
            clips.push(self.features(&samples)?);
        }
        let mut clips = clips.into_iter();
        let mut rows = vec![];
        for id in std::mem::take(ids) {
            if id == INPUT {
                let clip = clips.next().ok_or("missing input_audio")?;
                ids.extend(std::iter::repeat_n(
                    INPUT,
                    clip.iter().map(AudioRows::len).sum(),
                ));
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
    fn frame(&mut self, gpu: &Engine, sampler: &mut SpeechSampler, frame: usize) -> Result<Codes> {
        let mut rng = rand::thread_rng();
        let mut order: [i32; 12] = std::array::from_fn(|i| i as i32);
        order.shuffle(&mut rng);
        let mut codes = [0i64; 12];
        let mut masked = [true; 12];
        let mut binding = self.depth.create_binding()?;
        sampler.bind_hidden(gpu, &mut binding, self.depth.inputs()[0].name())?;
        binding.bind_output_to_device(self.depth.outputs()[0].name(), &audio_memory()?)?;
        for group in order.chunks_exact(4) {
            binding.bind_input(
                self.depth.inputs()[1].name(),
                &Tensor::from_array(([1, 12], codes.to_vec()))?,
            )?;
            binding.bind_input(
                self.depth.inputs()[2].name(),
                &Tensor::from_array(([1, 12], masked.to_vec()))?,
            )?;
            let out = self.depth.run_binding(&binding)?;
            let drawn = sampler.draw(&out[0], frame, group.try_into()?)?;
            for (&b, id) in group.iter().zip(drawn) {
                let b = b as usize;
                codes[b] = id as i64;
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
        let mut binding = self.codec.create_binding()?;
        binding.bind_input(
            self.codec.inputs()[0].name(),
            &Tensor::from_array(([1, 12, frames.len()], codes))?,
        )?;
        binding.bind_output_to_device(self.codec.outputs()[0].name(), &audio_memory()?)?;
        let out = self.codec.run_binding(&binding)?;
        let result = crate::gpu::synth_audio(&out[0], *sent - start * 1920, finish)?;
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
        let mut sampler = SpeechSampler::new()?;
        let mut sent = 0;
        let mut count = 0;
        while count < limit {
            let mut speech_codes = None;
            let alternate = mixed;
            if speaking {
                let codes = self.frame(gpu, &mut sampler, frames.len())?;
                if codes[0] == 2016 {
                    mixed = false;
                    speaking = false;
                } else {
                    frames.push(codes);
                    if frames.len() == 2 || frames.len() % 8 == 0 {
                        emit(Event::Pcm(&self.pcm(&frames, &mut sent, false)?))?;
                    }
                }
                speech_codes = Some(codes);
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
                token = if let Some(codes) = speech_codes {
                    emit(Event::BetweenFrames(self, gpu))?;
                    gpu.speech_step(&self.table, &codes, mask)?
                } else {
                    gpu.audio_step(&[token], &[], mask)?
                };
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
            let mut rows = self.features(&samples)?;
            let mut skip = consumed / 1280;
            for r in &mut rows {
                let n = skip.min(r.len());
                r.skip(n);
                skip -= n;
            }
            if !voice && blocks == 31 {
                gpu.start_audio(LIMIT)?;
                pending = tok.encode(prefix)?;
                used = 0;
                blocks = 0;
            }
            pending.extend(std::iter::repeat_n(
                INPUT,
                rows.iter().map(AudioRows::len).sum(),
            ));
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
                gpu.audio_step(&pending, &rows, mask)?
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
