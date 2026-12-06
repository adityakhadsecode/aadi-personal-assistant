//! Microphone capture.
//!
//! * `MicLevel`: live RMS for `aadi-core meter`.
//! * `MicInput`: mono samples at the device rate in a lock-free ring, read by
//!   the engine thread (VAD + streaming to the brain). The source is the real
//!   microphone, or a scripted WAV timeline for tests (`serve --mic-script`).

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{Device, FromSample, SampleFormat, SizedSample, Stream, StreamConfig};
use ringbuf::traits::{Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};

use super::resample::Resampler;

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

/// Mono microphone samples at `sample_rate`, ready to be popped from `consumer`.
pub struct MicInput {
    pub consumer: HeapCons<f32>,
    pub sample_rate: u32,
    pub name: String,
    source: Source,
}

enum Source {
    Device(#[allow(dead_code)] Stream),
    Script(ScriptPlayer),
}

impl MicInput {
    /// Open a real microphone. The ring holds `ring_secs` of audio.
    pub fn open(device: &Device, name: String, ring_secs: f32) -> Result<Self> {
        let supported = device.default_input_config()?;
        let format = supported.sample_format();
        let config: StreamConfig = supported.config();
        let capacity = ((config.sample_rate as f32 * ring_secs) as usize).max(4096);
        let (producer, consumer) = HeapRb::<f32>::new(capacity).split();
        let stream = match format {
            SampleFormat::F32 => build_mono::<f32>(device, &config, producer)?,
            SampleFormat::I16 => build_mono::<i16>(device, &config, producer)?,
            SampleFormat::I32 => build_mono::<i32>(device, &config, producer)?,
            other => bail!("unsupported microphone sample format {other}"),
        };
        stream.play()?;
        Ok(Self { consumer, sample_rate: config.sample_rate, name, source: Source::Device(stream) })
    }

    /// A fake microphone that plays WAV files at set times (seconds after
    /// `start_script()`), with faint noise in between. Spec: "1.5:a.wav,9:b.wav".
    /// An empty spec is a silent fake mic that only plays what `inject` adds.
    pub fn script(spec: &str, ring_secs: f32) -> Result<Self> {
        let timeline = if spec.trim().is_empty() { Vec::new() } else { build_timeline(spec)? };
        let (producer, consumer) = HeapRb::<f32>::new((SCRIPT_RATE as f32 * ring_secs) as usize).split();
        let player = ScriptPlayer::spawn(timeline, producer);
        Ok(Self { consumer, sample_rate: SCRIPT_RATE, name: format!("script {spec}"), source: Source::Script(player) })
    }

    /// Scripted input only: start the timeline now (when the brain connects).
    pub fn start_script(&self) {
        if let Source::Script(player) = &self.source {
            player.start.store(true, Ordering::Release);
        }
    }

    pub fn is_scripted(&self) -> bool {
        matches!(self.source, Source::Script(_))
    }

    /// Scripted input only: play a WAV into the fake mic from now on (mixed
    /// over the timeline). Returns its length in seconds.
    pub fn inject_wav(&self, path: &Path) -> Result<f32> {
        let Source::Script(player) = &self.source else {
            bail!("only a scripted mic (--mic-script / --mic-feed) can play test audio");
        };
        let (pcm, rate) = read_wav_mono(path)?;
        let pcm = Resampler::convert(rate, SCRIPT_RATE, &pcm);
        let secs = pcm.len() as f32 / SCRIPT_RATE as f32;
        player.inject.lock().expect("inject lock").extend(pcm);
        Ok(secs)
    }
}

fn build_mono<T>(device: &Device, config: &StreamConfig, mut producer: HeapProd<f32>) -> Result<Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = config.channels as usize;
    let stream = device.build_input_stream(
        *config,
        move |data: &[T], _| {
            // Audio thread: downmix to mono straight into the ring, no allocation.
            for frame in data.chunks(channels) {
                let sum: f32 = frame.iter().map(|&s| -> f32 { s.to_sample() }).sum();
                let _ = producer.try_push(sum / channels as f32);
            }
        },
        |err| tracing::warn!("microphone stream error: {err}"),
        None,
    )?;
    Ok(stream)
}

const SCRIPT_RATE: u32 = 16_000;

struct ScriptPlayer {
    start: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    /// Audio added while running (the brain's `test_say`), played after what is already queued.
    inject: Arc<Mutex<VecDeque<f32>>>,
    thread: Option<JoinHandle<()>>,
}

impl ScriptPlayer {
    fn spawn(timeline: Vec<f32>, mut producer: HeapProd<f32>) -> Self {
        let start = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let inject = Arc::new(Mutex::new(VecDeque::<f32>::new()));
        let (start2, stop2, inject2) = (start.clone(), stop.clone(), inject.clone());
        let thread = std::thread::Builder::new()
            .name("mic-script".into())
            .spawn(move || {
                let mut noise = Noise(0x2545_F491);
                let mut t0: Option<Instant> = None;
                let mut sent = 0usize;
                while !stop2.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(10));
                    let started = start2.load(Ordering::Acquire);
                    if started && t0.is_none() {
                        t0 = Some(Instant::now());
                    }
                    let due = match t0 {
                        Some(t0) => (t0.elapsed().as_secs_f64() * SCRIPT_RATE as f64) as usize,
                        None => sent + SCRIPT_RATE as usize / 100,
                    };
                    let mut injected = inject2.lock().expect("inject lock");
                    while sent < due {
                        let idx = if t0.is_some() { sent } else { usize::MAX };
                        let extra = if t0.is_some() { injected.pop_front().unwrap_or(0.0) } else { 0.0 };
                        let v = timeline.get(idx).copied().unwrap_or(0.0) + extra + noise.next() * 3e-4;
                        let _ = producer.try_push(v);
                        sent += 1;
                    }
                    drop(injected);
                    if t0.is_none() {
                        sent = 0;
                    }
                }
            })
            .expect("spawn mic-script thread");
        Self { start, stop, inject, thread: Some(thread) }
    }
}

impl Drop for ScriptPlayer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct Noise(u32);

impl Noise {
    fn next(&mut self) -> f32 {
        // xorshift32: cheap, deterministic, good enough for a noise floor.
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

/// "1.5:a.wav,9:b.wav" -> one 16 kHz mono buffer with each file at its time.
fn build_timeline(spec: &str) -> Result<Vec<f32>> {
    let mut timeline = Vec::new();
    for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (at, path) = item.split_once(':').context("mic script items look like SECONDS:FILE.wav")?;
        let at: f64 = at.trim().parse().with_context(|| format!("bad time in mic script item {item:?}"))?;
        let path = PathBuf::from(path.trim());
        let (pcm, rate) = read_wav_mono(&path)?;
        let pcm = Resampler::convert(rate, SCRIPT_RATE, &pcm);
        let offset = (at * SCRIPT_RATE as f64) as usize;
        if timeline.len() < offset + pcm.len() {
            timeline.resize(offset + pcm.len(), 0.0);
        }
        for (slot, v) in timeline[offset..].iter_mut().zip(pcm) {
            *slot += v;
        }
    }
    if timeline.is_empty() {
        bail!("the mic script is empty");
    }
    Ok(timeline)
}

pub fn read_wav_mono(path: &std::path::Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("opening {}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
        }
    };
    let mono = samples.chunks(channels).map(|f| f.iter().sum::<f32>() / channels as f32).collect();
    Ok((mono, spec.sample_rate))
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
    use super::*;
    use ringbuf::traits::Consumer;

    #[test]
    fn dbfs_conversion() {
        assert_eq!(to_dbfs(1.0), 0.0);
        assert!((to_dbfs(0.1) + 20.0).abs() < 1e-4);
        assert_eq!(to_dbfs(0.0), -90.0);
    }

    #[test]
    fn a_fed_mic_plays_injected_audio_after_start() {
        let path = std::env::temp_dir().join(format!("aadi-feed-test-{}.wav", std::process::id()));
        let spec = hound::WavSpec { channels: 1, sample_rate: 8000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::create(&path, spec).unwrap();
        for _ in 0..800 {
            w.write_sample(16000i16).unwrap(); // 0.1 s at about half scale
        }
        w.finalize().unwrap();

        let mut mic = MicInput::script("", 2.0).unwrap();
        assert!(mic.is_scripted());
        let secs = mic.inject_wav(&path).unwrap();
        assert!((secs - 0.1).abs() < 0.01, "{secs}");
        mic.start_script();
        std::thread::sleep(Duration::from_millis(400));
        let mut buf = vec![0f32; 16000];
        let n = mic.consumer.pop_slice(&mut buf);
        let loud = buf[..n].iter().filter(|v| v.abs() > 0.3).count();
        // ~1,600 samples at 16 kHz (resampler edges aside); the rest is the noise floor.
        assert!((1400..=1700).contains(&loud), "{loud} loud samples of {n}");
        let _ = std::fs::remove_file(&path);
    }
}
