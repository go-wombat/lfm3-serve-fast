mod signal;
use crate::{
    gpu::{AudioRows, Codec, Depth, Encoder, Engine, SpeechSampler},
    Result,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use serde_json::Value;
use std::path::Path;

pub const MODEL: &str = "lfm3-audio-2b";
pub const LIMIT: usize = 32768;
pub const INPUT: u32 = 125031;
const OUTPUT: u32 = 125032;
const SPEECH: u32 = 125012;
const MIXED: u32 = 125015;
const TEXT_END: u32 = 125014;
pub const EOS: u32 = 124900;
const END_OF_TEXT: u32 = 124895;
const IM_START: u32 = 124899;
const MIXED_END: u32 = 125016;
pub const SPEECH_END: i64 = 2016;

// Each mode suppresses a longer prefix of this list in the vocabulary kernel.
pub const MASKED_IDS: [u32; 8] = [
    INPUT,
    OUTPUT,
    SPEECH,
    MIXED,
    EOS,
    MIXED_END,
    END_OF_TEXT,
    IM_START,
];
#[derive(Clone, Copy)]
pub enum Mask {
    Speech = 2,
    Text = 4,
    LiveAsr = 8,
}
pub struct Audio {
    encoder: Encoder,
    depth: Depth,
    codec: Codec,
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
        Ok(Self {
            encoder: Encoder::load(root)?,
            depth: Depth::load(root)?,
            codec: Codec::load(root)?,
        })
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
            if a["format"] != "wav" {
                return Err("input_audio.format must be wav".into());
            }
            let data = B64.decode(a["data"].as_str().ok_or("missing input_audio.data")?)?;
            let samples = signal::read(&data, false)?;
            if samples.is_empty() || samples.len() > LIMIT * 1280 {
                return Err("invalid audio length".into());
            }
            clips.push(self.encoder.encode(&samples)?);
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
    pub fn generate(
        &mut self,
        gpu: &mut Engine,
        ids: &[u32],
        input: &Input,
        sampling: Option<crate::gpu::Sampling>,
        limit: usize,
        emit: impl FnMut(Event) -> Result<bool>,
    ) -> Result<(usize, usize)> {
        gpu.start_audio(ids.len() + limit, sampling)?;
        let mask = if input.speech {
            Mask::Speech
        } else {
            Mask::Text
        };
        gpu.audio_step(ids, &input.rows)?;
        self.finish(gpu, *ids.last().unwrap(), mask, limit, emit)
    }
    fn finish(
        &mut self,
        gpu: &mut Engine,
        marker: u32,
        mask: Mask,
        limit: usize,
        mut emit: impl FnMut(Event) -> Result<bool>,
    ) -> Result<(usize, usize)> {
        let mut mixed = marker == MIXED;
        let mut speaking = marker == SPEECH;
        let mut slots = 6;
        let mut pending = Vec::with_capacity(8);
        let mut frames = 0;
        let mut codec = None;
        let mut sampler = None;

        let mut count = 0;
        while count < limit {
            let alternate = mixed;
            if speaking {
                let sampler = match &mut sampler {
                    Some(s) => s,
                    slot @ None => slot.insert(SpeechSampler::new()?),
                };
                let codes = self.depth.frame(gpu, sampler, frames)?;
                if codes[0] == SPEECH_END {
                    mixed = false;
                    speaking = false;
                } else {
                    pending.push(codes);
                    frames += 1;
                    let state = match &mut codec {
                        Some(state) => state,
                        slot @ None => slot.insert(self.codec.stream()?),
                    };
                    // Send the first playable audio immediately, then grow packets.
                    if frames == 1 || frames == 3 || frames % 8 == 0 {
                        emit(Event::Pcm(&self.codec.pcm(state, &pending, false)?))?;
                        pending.clear();
                    }
                }
                if count + 1 < limit {
                    emit(Event::BetweenFrames(self, gpu))?;
                    gpu.speech_step(&self.depth, &codes)?;
                }
            } else {
                let token = gpu.audio_token(mask)?;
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
                    _ => {
                        if !emit(Event::Text(token))? {
                            count += 1;
                            break;
                        }
                    }
                }
                if count + 1 < limit {
                    gpu.audio_step(&[token], &[])?;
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
        }
        if let Some(mut state) = codec {
            emit(Event::Pcm(&self.codec.pcm(&mut state, &pending, true)?))?;
        }
        Ok((count, frames))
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
        mut emit: impl FnMut(Event) -> Result<bool>,
    ) -> Result<()> {
        let prefix = if voice {
            "<|startoftext|><|im_start|>system\nRespond with interleaved text and audio.<|im_end|>\n<|im_start|>user\n"
        } else {
            "<|startoftext|><|im_start|>system\nPerform live ASR.<|im_end|>\n<|im_start|>assistant\n"
        };
        let mut pending = tok.encode(prefix)?;
        gpu.start_audio(LIMIT, None)?;
        let mut used = 0;
        let mut buf = Vec::new();
        let mut consumed = 0;
        let mut eof = false;
        let mut blocks = 0;
        const STEP: usize = 12 * 1280;
        let mut encoder = self.encoder.stream(12)?;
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
            let rows = self.encoder.chunk(&mut encoder, &samples)?;
            let rows = rows.as_slice();
            if !voice && blocks == 31 {
                gpu.start_audio(LIMIT, None)?;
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
            if !pending.is_empty() {
                gpu.audio_step(&pending, rows)?;
                if !voice {
                    let mask = if last { Mask::Text } else { Mask::LiveAsr };
                    for _ in 0..128 {
                        let next = gpu.audio_token(mask)?;
                        if matches!(next, TEXT_END | EOS | END_OF_TEXT | IM_START) {
                            break;
                        }
                        if next != MIXED_END {
                            emit(Event::Text(next))?;
                        }
                        used += 1;
                        if used >= LIMIT {
                            return Err("audio context exhausted".into());
                        }
                        gpu.audio_step(&[next], &[])?;
                    }
                }
            }
            if last {
                if voice {
                    self.finish(gpu, MIXED, Mask::Speech, (LIMIT - used).min(1024), emit)?;
                }
                return Ok(());
            }
            pending.clear();
            if !voice {
                pending.push(TEXT_END);
            }
            consumed += STEP;
            blocks += 1;
            let discard = consumed - 1280;
            buf.drain(..discard * 2);
            consumed -= discard;
        }
    }
}
