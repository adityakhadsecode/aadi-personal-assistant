//! Microphone capture. Phase 1 exposes only a live level (RMS); Phase 4 feeds
//! the same callback into the VAD and the IPC bridge.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{Device, FromSample, SampleFormat, SizedSample, Stream, StreamConfig};

pub struct MicLevel {
    _stream: Stream,
    rms_bits: Arc<AtomicU32>,
    pub sample_rate: u32,
    pub channels: u16,
}

impl MicLevel {
    pub fn open(device: &Device) -> Result<Self> {
        let supported = device.default_input_config()?;
        let format = supported.sample_format();
        let config: StreamConfig = supported.config();
        let rms_bits = Arc::new(AtomicU32::new(0));

        let stream = match format {
            SampleFormat::F32 => build::<f32>(device, &config, rms_bits.clone())?,
            SampleFormat::I16 => build::<i16>(device, &config, rms_bits.clone())?,
            SampleFormat::I32 => build::<i32>(device, &config, rms_bits.clone())?,
            other => bail!("unsupported microphone sample format {other}"),
        };
        stream.play()?;
        Ok(Self { _stream: stream, rms_bits, sample_rate: config.sample_rate, channels: config.channels })
    }

    /// RMS of the most recent callback buffer, 0.0..=1.0.
    pub fn rms(&self) -> f32 {
        f32::from_bits(self.rms_bits.load(Ordering::Relaxed))
    }
}

fn build<T>(device: &Device, config: &StreamConfig, rms_bits: Arc<AtomicU32>) -> Result<Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream(
        *config,
        move |data: &[T], _| {
            if data.is_empty() {
                return;
            }
            let sum: f32 = data
                .iter()
                .map(|&s| {
                    let v: f32 = s.to_sample();
                    v * v
                })
                .sum();
            let rms = (sum / data.len() as f32).sqrt();
            rms_bits.store(rms.to_bits(), Ordering::Relaxed);
        },
        |err| tracing::warn!("microphone stream error: {err}"),
        None,
    )?;
    Ok(stream)
}

/// Convert an RMS level to dBFS, clamped to [-90, 0].
pub fn to_dbfs(rms: f32) -> f32 {
    if rms <= 0.0 {
        -90.0
    } else {
        (20.0 * rms.log10()).clamp(-90.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::to_dbfs;

    #[test]
    fn dbfs_conversion() {
        assert_eq!(to_dbfs(1.0), 0.0);
        assert!((to_dbfs(0.1) + 20.0).abs() < 1e-4);
        assert_eq!(to_dbfs(0.0), -90.0);
    }
}
