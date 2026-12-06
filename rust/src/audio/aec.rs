//! Acoustic Echo Cancellation (WebRTC AEC3 in pure Rust).
//!
//! Subtracting what left the speakers from what the microphone hears lets Aadi
//! stay full-duplex on open laptop speakers without cutting itself off.
//!
//! * Reference path: `Player` taps every mono sample leaving the speaker audio
//!   callback (speech and silence alike, and immediate zeros after a `flush()`).
//!   `EchoCanceller::feed_render` resamples that stream to 16 kHz and feeds
//!   10 ms (160-sample) frames to AEC3.
//! * Capture path: `EchoCanceller::process_capture` takes 16 kHz mono mic
//!   samples in 10 ms frames and writes the echo-cancelled stream for Silero
//!   VAD and Parakeet STT.
//! * Noise suppression and AGC2 are turned off on purpose: Silero and Parakeet
//!   are trained on natural speech and room tone, whereas spectral NS and AGC
//!   distort word onsets and pump background noise between phrases.

use aec3::api::config::EchoCanceller3Config;
use aec3::nodes::audio::AudioFormat;
use aec3::pipelines::linear::{self, LinearPipeline};
use anyhow::{anyhow, Result};

use crate::audio::resample::Resampler;
use crate::vad;

/// 10 ms at 16 kHz.
pub const FRAME_SAMPLES: usize = (vad::RATE / 100) as usize;

/// True when the output device name clearly names personal headphones/earbuds,
/// where speaker-to-mic echo cannot happen.
pub fn is_headphone_output(device_name: &str) -> bool {
    let lower = device_name.to_ascii_lowercase();
    ["headphone", "headset", "earbud", "earphone", "airpods", "buds"]
        .iter()
        .any(|kw| lower.contains(kw))
}

pub struct EchoCanceller {
    pipeline: LinearPipeline,
    ref_rs: Resampler,
    ref_buf: Vec<f32>,
    cap_buf: Vec<f32>,
    frame_out: [f32; FRAME_SAMPLES],
    logged_err: bool,
}

impl EchoCanceller {
    pub fn new(output_rate: u32) -> Result<Self> {
        let format = AudioFormat::ten_ms(vad::RATE, 1);
        let mut aec_cfg = EchoCanceller3Config::default();
        // Fast HMM classifier detects zero-echo setups (e.g. wired headphones on a
        // generic "Speakers" jack) after ~2 s of active render and enters transparent
        // pass-through mode. Note: WebRTC disables TransparentMode when bounded_erl=true.
        aec_cfg.transparent_mode.enabled = true;
        aec_cfg.transparent_mode.use_hmm = true;
        aec_cfg.ep_strength.bounded_erl = false;
        aec_cfg.filter.initial_state_seconds = 1.0;
        aec_cfg.ep_strength.default_gain = 0.25;
        aec_cfg.suppressor.dominant_nearend_detection.snr_threshold = 1.0;
        aec_cfg.suppressor.dominant_nearend_detection.trigger_threshold = 4;

        let pipeline = linear::builder(format, format)
            .aec3_config(aec_cfg)
            .enable_high_pass_filter(true)
            .enable_noise_suppression(false)
            .enable_gain_controller2(false)
            .enable_post_filter(false)
            .build()
            .map_err(|e| anyhow!("building AEC3 pipeline: {e}"))?;
        Ok(Self {
            pipeline,
            ref_rs: Resampler::new(output_rate, vad::RATE),
            ref_buf: Vec::with_capacity(FRAME_SAMPLES * 8),
            cap_buf: Vec::with_capacity(FRAME_SAMPLES * 8),
            frame_out: [0.0; FRAME_SAMPLES],
            logged_err: false,
        })
    }

    /// Feed mono speaker frames (at `output_rate`) that just left the speaker callback.
    pub fn feed_render(&mut self, speaker_mono: &[f32]) {
        if speaker_mono.is_empty() {
            return;
        }
        self.ref_rs.process(speaker_mono, &mut self.ref_buf);
        let mut offset = 0;
        while self.ref_buf.len() - offset >= FRAME_SAMPLES {
            let frame = &self.ref_buf[offset..offset + FRAME_SAMPLES];
            if let Err(e) = self.pipeline.handle_render_frame(frame)
                && !self.logged_err
            {
                tracing::warn!("AEC3 render failed: {e}");
                self.logged_err = true;
            }
            offset += FRAME_SAMPLES;
        }
        if offset > 0 {
            self.ref_buf.drain(..offset);
        }
    }

    /// Run 16 kHz mono microphone samples through AEC3 and append cleaned samples to `out`.
    pub fn process_capture(&mut self, mic_16k: &[f32], out: &mut Vec<f32>) {
        if mic_16k.is_empty() {
            return;
        }
        self.cap_buf.extend_from_slice(mic_16k);
        let mut offset = 0;
        while self.cap_buf.len() - offset >= FRAME_SAMPLES {
            let frame = &self.cap_buf[offset..offset + FRAME_SAMPLES];
            match self.pipeline.process_capture_frame(frame, &mut self.frame_out) {
                Ok(true) => out.extend_from_slice(&self.frame_out),
                Ok(false) => out.extend(std::iter::repeat_n(0.0, FRAME_SAMPLES)),
                Err(e) => {
                    if !self.logged_err {
                        tracing::warn!("AEC3 capture failed: {e}");
                        self.logged_err = true;
                    }
                    // Fall back to raw audio rather than dropping the user's voice.
                    out.extend_from_slice(frame);
                }
            }
            offset += FRAME_SAMPLES;
        }
        if offset > 0 {
            self.cap_buf.drain(..offset);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        (sum_sq / samples.len() as f64).sqrt() as f32
    }

    /// Synthetic broadband speech-like signal (harmonic stack with syllable envelope).
    fn fake_speech(samples: usize, f0: f32, rate: f32, amp: f32) -> Vec<f32> {
        (0..samples)
            .map(|i| {
                let t = i as f32 / rate;
                let env = 0.55 + 0.45 * (t * std::f32::consts::TAU * 3.5).sin();
                let mut v = 0.0f32;
                for h in 1..=7 {
                    let fh = f0 * h as f32;
                    v += (t * fh * std::f32::consts::TAU + h as f32 * 0.7).sin() / (h as f32).sqrt();
                }
                (v * 0.35 * amp * env).clamp(-0.95, 0.95)
            })
            .collect()
    }

    #[test]
    fn cancels_delayed_speaker_echo() {
        let mut aec = EchoCanceller::new(48_000).unwrap();
        let secs = 3;
        let render_48k = fake_speech(48_000 * secs, 175.0, 48_000.0, 0.6);
        let render_16k = Resampler::convert(48_000, 16_000, &render_48k);

        // Simulate open laptop speakers: 45 ms acoustic + buffer delay, -9 dB coupling.
        let delay = 16 * 45;
        let mut mic_16k = vec![0.0f32; render_16k.len()];
        for i in delay..mic_16k.len() {
            mic_16k[i] = render_16k[i - delay] * 0.35;
        }

        let mut cleaned = Vec::with_capacity(mic_16k.len());
        // Feed in realistic 10 ms ticks (480 samples @ 48k, 160 samples @ 16k).
        for (r, c) in render_48k.chunks(480).zip(mic_16k.chunks(160)) {
            aec.feed_render(r);
            aec.process_capture(c, &mut cleaned);
        }

        // Measure after 1.0 s so the delay estimator and adaptive filter have converged.
        let tail_in = &mic_16k[16_000..];
        let tail_out = &cleaned[16_000..];
        let db_reduction = 20.0 * (rms(tail_in) / rms(tail_out).max(1e-7)).log10();
        assert!(
            db_reduction >= 15.0,
            "expected >= 15 dB echo suppression after convergence, got {db_reduction:.1} dB (in={:.4}, out={:.4})",
            rms(tail_in),
            rms(tail_out),
        );
    }

    #[test]
    fn preserves_nearend_voice_on_headphones_with_loud_render() {
        let mut aec = EchoCanceller::new(48_000).unwrap();
        let render_48k = fake_speech(48_000 * 4, 160.0, 48_000.0, 0.7);
        // Wired headphones on a generic speaker jack: zero echo of render for 3 s
        // (lets HMM transparent mode engage), then the user speaks in the 4th second.
        let mut mic_16k = vec![0.0f32; 16_000 * 3];
        let user_voice = fake_speech(16_000, 230.0, 16_000.0, 0.5);
        mic_16k.extend_from_slice(&user_voice);

        let mut cleaned = Vec::with_capacity(mic_16k.len());
        for (r, c) in render_48k.chunks(480).zip(mic_16k.chunks(160)) {
            aec.feed_render(r);
            aec.process_capture(c, &mut cleaned);
        }

        let in_rms = rms(&user_voice[3_200..]);
        let out_rms = rms(&cleaned[16_000 * 3 + 3_200..]);
        let ratio = out_rms / in_rms;
        assert!(
            ratio > 0.6,
            "near-end voice with zero echo should pass through cleanly, got ratio {ratio:.2} (in={in_rms:.4}, out={out_rms:.4})",
        );
    }

    #[test]
    fn preserves_barge_in_over_speaker_echo() {
        let mut aec = EchoCanceller::new(48_000).unwrap();
        let render_48k = fake_speech(48_000 * 3, 175.0, 48_000.0, 0.6);
        let render_16k = Resampler::convert(48_000, 16_000, &render_48k);

        let delay = 16 * 45;
        let mut mic_16k = vec![0.0f32; render_16k.len()];
        for i in delay..mic_16k.len() {
            mic_16k[i] = render_16k[i - delay] * 0.30;
        }
        // User barges in during the final second at normal near-end speech level.
        let barge = fake_speech(16_000, 240.0, 16_000.0, 0.55);
        for (dst, &u) in mic_16k[32_000..].iter_mut().zip(barge.iter()) {
            *dst = (*dst + u).clamp(-0.99, 0.99);
        }

        let mut cleaned = Vec::with_capacity(mic_16k.len());
        for (r, c) in render_48k.chunks(480).zip(mic_16k.chunks(160)) {
            aec.feed_render(r);
            aec.process_capture(c, &mut cleaned);
        }

        let echo_only_rms = rms(&cleaned[16_000..32_000]);
        let barge_out_rms = rms(&cleaned[32_000 + 3_200..]);
        let barge_in_rms = rms(&barge[3_200..]);
        assert!(echo_only_rms < 0.015, "echo before barge-in should be suppressed, got {echo_only_rms:.4}");
        assert!(
            barge_out_rms > barge_in_rms * 0.45,
            "barge-in voice over echo must come through for VAD, got out={barge_out_rms:.4} vs user={barge_in_rms:.4}",
        );
    }

    #[test]
    fn detects_headphone_device_names() {
        assert!(is_headphone_output("Headphones (realme Buds Air7)"));
        assert!(is_headphone_output("Headset (realme Buds Air7 Hands-Free)"));
        assert!(!is_headphone_output("Speakers (Realtek(R) Audio)"));
        assert!(!is_headphone_output("BenQ EW270Q (2- HD Audio Driver for Display Audio)"));
    }
}
