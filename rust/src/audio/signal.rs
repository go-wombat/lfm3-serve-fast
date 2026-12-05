use crate::Result;
use rustfft::{num_complex::Complex32 as C, FftPlanner};
use std::{f32::consts::PI, io::Cursor};
fn hann(i: usize, n: usize) -> f32 {
    0.5 - 0.5 * (2. * PI * i as f32 / n as f32).cos()
}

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

// Slaney filters, 400-sample periodic Hann, no left padding.
pub fn mel(samples: &[f32]) -> Vec<f32> {
    let frames = 1 + samples.len().saturating_sub(400).div_ceil(160);
    let hz = |i: usize| {
        let m = i as f64 * (15. + 8f64.ln() * 27. / 6.4f64.ln()) / 129.;
        (if m < 15. {
            m * 200. / 3.
        } else {
            1000. * 6.4f64.powf((m - 15.) / 27.)
        }) as f32
    };
    let mut filters = vec![];
    for b in 0..128 {
        let (l, c, h) = (hz(b), hz(b + 1), hz(b + 2));
        for k in 0..201 {
            let f = k as f32 * 40.;
            let w = ((f - l) / (c - l)).min((h - f) / (h - c)) * 2. / (h - l);
            if w > 0. {
                filters.push((b, k, w))
            }
        }
    }
    let fft = FftPlanner::new().plan_fft_forward(400);
    let win: Vec<_> = (0..400).map(|i| hann(i, 400)).collect();
    let mut buf = vec![C::default(); 400];
    let mut out = vec![0f32; 128 * frames];
    for t in 0..frames {
        for i in 0..400 {
            buf[i] = C::new(
                samples.get(t * 160 + i).copied().unwrap_or_default() * win[i],
                0.,
            )
        }
        fft.process(&mut buf);
        for &(b, k, w) in &filters {
            out[b * frames + t] += buf[k].norm_sqr() * w
        }
    }
    for x in &mut out {
        *x = (x.max(1e-12).log10() + 4.) / 4.;
    }
    out
}

pub fn synth(features: &[f32]) -> Vec<i16> {
    let n = features.len() / 1282 * 320;
    let mut sum = vec![0.; n + 960];
    let mut norm = vec![0.; n + 960];
    let fft = FftPlanner::new().plan_fft_inverse(1280);
    let mut buf = vec![C::default(); 1280];
    let win: Vec<_> = (0..1280).map(|i| hann(i, 1280)).collect();
    for (t, v) in features.chunks_exact(1282).enumerate() {
        for i in 0..641 {
            buf[i] = C::from_polar(v[i].exp(), v[641 + i]);
        }
        for i in 1..640 {
            buf[1280 - i] = buf[i].conj();
        }
        fft.process(&mut buf);
        for i in 0..1280 {
            sum[t * 320 + i] += buf[i].re * win[i];
            norm[t * 320 + i] += win[i] * win[i];
        }
    }
    (480..480 + n)
        .map(|i| (sum[i] * 32768. / (1280. * norm[i])).round() as i16)
        .collect()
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
