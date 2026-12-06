use crate::Result;
use std::{f32::consts::PI, io::Cursor};
pub fn read(data: &[u8], raw: bool) -> Result<Vec<f32>> {
    if raw {
        if data.len() % 2 != 0 {
            return Err("expected little-endian PCM16".into());
        }
        return Ok(data
            .chunks_exact(2)
            .map(|v| i16::from_le_bytes([v[0], v[1]]) as f32 / 32768.)
            .collect());
    }
    let mut r = hound::WavReader::new(Cursor::new(data))?;
    let s = r.spec();
    let samples = match s.sample_format {
        hound::SampleFormat::Float => r
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => r
            .samples::<i32>()
            .map(|x| x.map(|v| v as f32 / 2f32.powi(s.bits_per_sample as i32 - 1)))
            .collect::<std::result::Result<Vec<_>, _>>()?,
    };
    if s.channels == 0 || s.sample_rate == 0 {
        return Err("invalid WAV".into());
    }
    let mono: Vec<_> = samples
        .chunks_exact(s.channels as usize)
        .map(|c| c.iter().sum::<f32>() / c.len() as f32)
        .collect();
    if s.sample_rate == 16000 {
        return Ok(mono);
    }
    let ratio = s.sample_rate as f64 / 16000.;
    let cutoff = (1. / ratio).min(1.) as f32;
    let radius = (16. / cutoff).ceil() as isize;
    Ok((0..(mono.len() as f64 / ratio).round() as usize)
        .map(|i| {
            let t = i as f64 * ratio;
            let mut y = 0.;
            for j in (t as isize - radius + 1).max(0)
                ..=(t as isize + radius).min(mono.len() as isize - 1)
            {
                let d = (t - j as f64) as f32;
                let a = PI * d * cutoff;
                let sinc = if a.abs() < 1e-6 { 1. } else { a.sin() / a };
                y +=
                    mono[j as usize] * cutoff * sinc * (0.5 + 0.5 * (PI * d / radius as f32).cos());
            }
            y
        })
        .collect())
}

pub fn wav(pcm: &[i16]) -> Result<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    let mut w = hound::WavWriter::new(
        &mut out,
        hound::WavSpec {
            channels: 1,
            sample_rate: 24000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for &s in pcm {
        w.write_sample(s)?
    }
    w.finalize()?;
    Ok(out.into_inner())
}
