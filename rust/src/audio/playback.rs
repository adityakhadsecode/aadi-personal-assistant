//! Speaker playback through a lock-free ring buffer, with the two primitives
//! barge-in needs:
//!
//! * `flush()`: drop everything queued. The audio callback clears the ring on
//!   its next tick, so Aadi goes quiet within one device period (~10 ms).
//! * `played_frames()`: how many real (non-silence) frames reached the device.
//!   This is the raw input for the spoken cursor: the brain maps it back to
//!   text so history only keeps what the user actually heard.
//!
//! `Player::virtual_output` runs the same render loop on a timer instead of a
//! sound card (optionally recording to a WAV), for tests without speakers.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::{Device, FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig};
use ringbuf::traits::{Consumer, Observer, Producer, Split};
use ringbuf::{HeapCons, HeapProd, HeapRb};

#[derive(Default)]
struct PlaybackState {
    flush_requested: AtomicBool,
    played_frames: AtomicU64,
    /// RMS of the last device buffer (f32 bits), for the notch.
    level: AtomicU32,
}

pub struct Player {
    _output: Output,
    producer: HeapProd<f32>,
    ref_consumer: HeapCons<f32>,
    state: Arc<PlaybackState>,
    pub sample_rate: u32,
    pub channels: u16,
}

impl Player {
    /// Open the device at its default format with a mono ring buffer holding
    /// `buffer_secs` of audio.
    pub fn open(device: &Device, buffer_secs: f32) -> Result<Self> {
        let supported = device.default_output_config()?;
        let format = supported.sample_format();
        let config: StreamConfig = supported.config();
        let capacity = ((config.sample_rate as f32 * buffer_secs) as usize).max(1024);
        let (producer, consumer) = HeapRb::<f32>::new(capacity).split();
        let (ref_producer, ref_consumer) = HeapRb::<f32>::new((config.sample_rate as usize * 2).max(2048)).split();
        let state = Arc::new(PlaybackState::default());

        let stream = match format {
            SampleFormat::F32 => build::<f32>(device, &config, consumer, ref_producer, state.clone())?,
            SampleFormat::I16 => build::<i16>(device, &config, consumer, ref_producer, state.clone())?,
            SampleFormat::I32 => build::<i32>(device, &config, consumer, ref_producer, state.clone())?,
            other => bail!("unsupported speaker sample format {other}"),
        };
        stream.play()?;
        Ok(Self {
            _output: Output::Device(stream),
            producer,
            ref_consumer,
            state,
            sample_rate: config.sample_rate,
            channels: config.channels,
        })
    }

    /// A speaker that is only a clock: it consumes audio in real time in 10 ms
    /// ticks. With `record`, everything it "plays" (and the silence between)
    /// is written to that WAV file.
    pub fn virtual_output(sample_rate: u32, buffer_secs: f32, record: Option<PathBuf>) -> Result<Self> {
        let capacity = ((sample_rate as f32 * buffer_secs) as usize).max(1024);
        let (producer, consumer) = HeapRb::<f32>::new(capacity).split();
        let (ref_producer, ref_consumer) = HeapRb::<f32>::new((sample_rate as usize * 2).max(2048)).split();
        let state = Arc::new(PlaybackState::default());
        let clock = VirtualClock::spawn(sample_rate, consumer, ref_producer, state.clone(), record)?;
        Ok(Self { _output: Output::Virtual(clock), producer, ref_consumer, state, sample_rate, channels: 1 })
    }

    /// Queue mono samples at the device rate. Returns how many fit.
    pub fn push(&mut self, mono: &[f32]) -> usize {
        self.producer.push_slice(mono)
    }

    pub fn queued_frames(&self) -> usize {
        self.producer.occupied_len()
    }

    pub fn free_frames(&self) -> usize {
        self.producer.vacant_len()
    }

    /// Ask the audio callback to drop everything queued.
    pub fn flush(&self) {
        self.state.flush_requested.store(true, Ordering::Release);
    }

    pub fn flush_pending(&self) -> bool {
        self.state.flush_requested.load(Ordering::Acquire)
    }

    /// Flush and wait until the callback has actually cleared the ring.
    /// Returns how long that took.
    pub fn flush_and_wait(&self, timeout: Duration) -> Option<Duration> {
        let start = Instant::now();
        self.flush();
        while self.flush_pending() {
            if start.elapsed() > timeout {
                return None;
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        Some(start.elapsed())
    }

    pub fn played_frames(&self) -> u64 {
        self.state.played_frames.load(Ordering::Acquire)
    }

    /// Loudness (RMS) of what the speaker played in its last buffer.
    pub fn level(&self) -> f32 {
        f32::from_bits(self.state.level.load(Ordering::Relaxed))
    }

    /// Drain mono samples that actually left the speaker callback (for AEC).
    pub fn pop_reference(&mut self, dst: &mut [f32]) -> usize {
        self.ref_consumer.pop_slice(dst)
    }

    /// Drop unread speaker reference samples when AEC is turned off.
    pub fn discard_reference(&mut self) {
        self.ref_consumer.clear();
    }
}

enum Output {
    Device(#[allow(dead_code)] Stream),
    Virtual(#[allow(dead_code)] VirtualClock),
}

struct VirtualClock {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl VirtualClock {
    fn spawn(
        rate: u32,
        mut consumer: HeapCons<f32>,
        mut ref_producer: HeapProd<f32>,
        state: Arc<PlaybackState>,
        record: Option<PathBuf>,
    ) -> Result<Self> {
        let mut writer = match record {
            Some(path) => {
                let spec = hound::WavSpec {
                    channels: 1,
                    sample_rate: rate,
                    bits_per_sample: 16,
                    sample_format: hound::SampleFormat::Int,
                };
                Some(hound::WavWriter::create(&path, spec)?)
            }
            None => None,
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let thread = std::thread::Builder::new().name("virtual-speaker".into()).spawn(move || {
            let tick = (rate / 100) as usize;
            let mut buf = vec![0f32; tick];
            let t0 = Instant::now();
            let mut ticks = 0u64;
            while !stop2.load(Ordering::Acquire) {
                ticks += 1;
                render(&mut buf, 1, &mut consumer, Some(&mut ref_producer), &state);
                if let Some(w) = writer.as_mut() {
                    for &v in &buf {
                        let _ = w.write_sample((v.clamp(-1.0, 1.0) * i16::MAX as f32) as i16);
                    }
                    if ticks.is_multiple_of(100) {
                        let _ = w.flush(); // keeps the header valid if the process is killed
                    }
                }
                let next = t0 + Duration::from_millis(10 * ticks);
                if let Some(wait) = next.checked_duration_since(Instant::now()) {
                    std::thread::sleep(wait);
                }
            }
            if let Some(w) = writer {
                let _ = w.finalize();
            }
        })?;
        Ok(Self { stop, thread: Some(thread) })
    }
}

impl Drop for VirtualClock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn build<T>(
    device: &Device,
    config: &StreamConfig,
    mut consumer: HeapCons<f32>,
    mut ref_producer: HeapProd<f32>,
    state: Arc<PlaybackState>,
) -> Result<Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = config.channels as usize;
    let stream = device.build_output_stream(
        *config,
        move |data: &mut [T], _| render(data, channels, &mut consumer, Some(&mut ref_producer), &state),
        |err| tracing::warn!("speaker stream error: {err}"),
        None,
    )?;
    Ok(stream)
}

/// Fill one device buffer from the ring. Runs on the audio thread: no locks,
/// no allocation.
fn render<T, C>(
    data: &mut [T],
    channels: usize,
    consumer: &mut C,
    mut ref_producer: Option<&mut HeapProd<f32>>,
    state: &PlaybackState,
) where
    T: Sample + FromSample<f32>,
    C: Consumer<Item = f32>,
{
    if state.flush_requested.load(Ordering::Acquire) {
        consumer.clear();
        state.flush_requested.store(false, Ordering::Release);
    }
    let mut played = 0u64;
    let mut energy = 0.0f32;
    for frame in data.chunks_mut(channels) {
        let value = match consumer.try_pop() {
            Some(sample) => {
                played += 1;
                energy += sample * sample;
                sample
            }
            None => 0.0,
        };
        if let Some(prod) = ref_producer.as_deref_mut() {
            let _ = prod.try_push(value);
        }
        let out = T::from_sample(value);
        for slot in frame.iter_mut() {
            *slot = out;
        }
    }
    if played > 0 {
        state.played_frames.fetch_add(played, Ordering::Release);
    }
    let frames = (data.len() / channels.max(1)).max(1);
    state.level.store((energy / frames as f32).sqrt().to_bits(), Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_plays_queued_samples_to_every_channel_then_silence() {
        let (mut prod, mut cons) = HeapRb::<f32>::new(16).split();
        let state = PlaybackState::default();
        prod.push_slice(&[0.5, -0.5, 0.25]);

        let mut out = [9.0f32; 8]; // 4 stereo frames
        render(&mut out, 2, &mut cons, None, &state);

        assert_eq!(out, [0.5, 0.5, -0.5, -0.5, 0.25, 0.25, 0.0, 0.0]);
        assert_eq!(state.played_frames.load(Ordering::Acquire), 3);
        let level = f32::from_bits(state.level.load(Ordering::Relaxed));
        assert!((level - (0.5625f32 / 4.0).sqrt()).abs() < 1e-6, "RMS over the 4 frames: {level}");
    }

    #[test]
    fn flush_drops_queue_on_next_tick_and_does_not_count_as_played() {
        let (mut prod, mut cons) = HeapRb::<f32>::new(64).split();
        let state = PlaybackState::default();
        prod.push_slice(&[0.1; 40]);

        let mut out = [0.0f32; 10];
        render(&mut out, 1, &mut cons, None, &state);
        assert_eq!(state.played_frames.load(Ordering::Acquire), 10);

        state.flush_requested.store(true, Ordering::Release);
        render(&mut out, 1, &mut cons, None, &state);

        assert!(out.iter().all(|&s| s == 0.0), "flushed buffer must be silent");
        assert!(!state.flush_requested.load(Ordering::Acquire), "flag is acknowledged");
        assert_eq!(state.played_frames.load(Ordering::Acquire), 10, "cursor stops where the user stopped hearing");
        assert_eq!(prod.occupied_len(), 0);
    }

    #[test]
    fn render_converts_to_integer_formats() {
        let (mut prod, mut cons) = HeapRb::<f32>::new(4).split();
        let state = PlaybackState::default();
        prod.push_slice(&[1.0, -1.0]);
        let mut out = [0i16; 2];
        render(&mut out, 1, &mut cons, None, &state);
        assert_eq!(out[0], i16::MAX);
        assert_eq!(out[1], i16::MIN);
    }
}
