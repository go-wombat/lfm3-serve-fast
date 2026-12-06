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
    Ok(resample(&mono, s.sample_rate as usize))
}

fn resample(input: &[f32], rate: usize) -> Vec<f32> {
    const OUT: usize = 16000;
    let mut a = rate;
    let mut b = OUT;
    while b != 0 {
        (a, b) = (b, a % b);
    }
    // The fractional offset repeats every OUT/gcd(rate, OUT) samples.
    // Build one phase at a time, keeping the original filter and summation order.
    let phases = OUT / a;
    let cutoff = (OUT as f64 / rate as f64).min(1.) as f32;
    let radius = (16. / cutoff).ceil() as isize;
    let span = radius.min(input.len() as isize + 1);
    let mut out = vec![0.; (input.len() * OUT + rate / 2) / rate];
    let mut taps = Vec::new();
    for phase in 0..phases.min(out.len()) {
        let frac = (phase * rate % OUT) as f64 / OUT as f64;
        taps.clear();
        for j in 1 - span..=span {
            let d = (frac - j as f64) as f32;
            let a = PI * d * cutoff;
            let sinc = if a.abs() < 1e-6 { 1. } else { a.sin() / a };
            taps.push((sinc, 0.5 + 0.5 * (PI * d / radius as f32).cos()));
        }
        for i in (phase..out.len()).step_by(phases) {
            let first = (i * rate / OUT) as isize + 1 - span;
            let lo = first.max(0) as usize;
            let hi = (first + taps.len() as isize).min(input.len() as isize) as usize;
            let weights = &taps[(lo as isize - first) as usize..];
            let mut y = 0.;
            for (&x, &(sinc, window)) in input[lo..hi].iter().zip(weights) {
                y += x * cutoff * sinc * window;
            }
            out[i] = y;
        }
    }
    out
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
