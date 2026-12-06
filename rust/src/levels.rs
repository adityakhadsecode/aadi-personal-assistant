//! Live audio levels for the notch (mic waveform, speaking orb). The engine
//! thread writes them every pass; the notch reads them ~30 times a second.

use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Default)]
pub struct Levels {
    mic: AtomicU32,
    out: AtomicU32,
}

impl Levels {
    pub fn set_mic(&self, rms: f32) {
        self.mic.store(rms.to_bits(), Ordering::Relaxed);
    }

    pub fn set_out(&self, rms: f32) {
        self.out.store(rms.to_bits(), Ordering::Relaxed);
    }

    /// Mic level after the echo canceller, 0..1 (RMS).
    pub fn mic(&self) -> f32 {
        f32::from_bits(self.mic.load(Ordering::Relaxed))
    }

    /// What is reaching the speaker now, 0..1 (RMS).
    pub fn out(&self) -> f32 {
        f32::from_bits(self.out.load(Ordering::Relaxed))
    }
}

pub fn rms(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    (pcm.iter().map(|s| s * s).sum::<f32>() / pcm.len() as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_round_trip_and_rms() {
        let l = Levels::default();
        assert_eq!((l.mic(), l.out()), (0.0, 0.0));
        l.set_mic(0.25);
        l.set_out(0.5);
        assert_eq!((l.mic(), l.out()), (0.25, 0.5));
        assert_eq!(rms(&[]), 0.0);
        assert!((rms(&[0.5, -0.5, 0.5, -0.5]) - 0.5).abs() < 1e-6);
    }
}
