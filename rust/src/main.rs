//! aadi-core: Aadi's real-time audio engine.
//!
//! Phase 1 ships device listing, a mic level meter and a playback/flush test.
//! Phase 4 adds VAD, the barge-in controller and the IPC bridge to aadi-brain.

mod audio;
mod config;

use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::Result;
use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(name = "aadi-core", version, about = "Aadi's real-time audio core")]
struct Cli {
    /// Path to config.toml (default: search from the current folder upward)
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List microphones and speakers
    Devices,
    /// Show a live microphone level meter
    Meter {
        /// How long to run, in seconds
        #[arg(long, default_value_t = 5.0)]
        seconds: f32,
    },
    /// Play a test tone through the playback ring buffer; with --flush-after-ms,
    /// cut it off mid-way the way a barge-in would and report the latency
    Beep {
        #[arg(long, default_value_t = 440.0)]
        freq: f32,
        /// Tone length in milliseconds
        #[arg(long, default_value_t = 1500)]
        ms: u64,
        /// Flush the buffer this many ms after starting (simulated barge-in)
        #[arg(long)]
        flush_after_ms: Option<u64>,
        /// 0.0 to 1.0
        #[arg(long, default_value_t = 0.15)]
        volume: f32,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let (config, config_path) = config::load(cli.config.as_deref())?;

    let filter = EnvFilter::try_from_env("AADI_LOG").unwrap_or_else(|_| EnvFilter::new(&config.logging.level));
    tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr).init();
    tracing::debug!("config: {}", config_path.display());

    match cli.command {
        Command::Devices => audio::devices::print_devices(),
        Command::Meter { seconds } => meter(&config, seconds),
        Command::Beep { freq, ms, flush_after_ms, volume } => beep(&config, freq, ms, flush_after_ms, volume),
    }
}

fn meter(config: &config::Config, seconds: f32) -> Result<()> {
    let host = cpal::default_host();
    let device = audio::pick_input(&host, &config.audio.input_device)?;
    let mic = audio::capture::MicLevel::open(&device)?;
    println!(
        "Microphone: {} ({} Hz, {} ch). Speak to see the level; Ctrl+C to stop.",
        audio::device_name(&device),
        mic.sample_rate,
        mic.channels
    );

    let start = Instant::now();
    let mut peak_db = -90.0f32;
    while start.elapsed().as_secs_f32() < seconds {
        let db = audio::capture::to_dbfs(mic.rms());
        peak_db = peak_db.max(db);
        // Map -60..0 dBFS onto a 40-character bar.
        let filled = (((db + 60.0) / 60.0).clamp(0.0, 1.0) * 40.0) as usize;
        print!("\r  [{}{}] {:>6.1} dBFS", "#".repeat(filled), ".".repeat(40 - filled), db);
        std::io::stdout().flush().ok();
        std::thread::sleep(Duration::from_millis(80));
    }
    println!("\n  loudest: {peak_db:.1} dBFS");
    if peak_db <= -85.0 {
        println!("  The mic delivered pure silence. Check Windows privacy settings > Microphone.");
    }
    Ok(())
}

fn beep(config: &config::Config, freq: f32, ms: u64, flush_after_ms: Option<u64>, volume: f32) -> Result<()> {
    let host = cpal::default_host();
    let device = audio::pick_output(&host, &config.audio.output_device)?;
    let mut player = audio::playback::Player::open(&device, 2.0)?;
    let rate = player.sample_rate as f32;
    println!(
        "Speaker: {} ({} Hz, {} ch). Playing {freq} Hz for {ms} ms.",
        audio::device_name(&device),
        player.sample_rate,
        player.channels
    );

    let total = (rate * ms as f32 / 1000.0) as usize;
    let fade = (rate * 0.005) as usize; // 5 ms fade in/out avoids clicks
    let volume = volume.clamp(0.0, 1.0);
    let sample_at = |i: usize| {
        let env = if i < fade {
            i as f32 / fade as f32
        } else if i + fade > total {
            (total - i) as f32 / fade as f32
        } else {
            1.0
        };
        (i as f32 * freq * std::f32::consts::TAU / rate).sin() * volume * env
    };

    let start = Instant::now();
    let chunk = (rate * 0.01) as usize; // feed 10 ms at a time, like streamed TTS would
    let mut next = 0usize;
    let mut buf = Vec::with_capacity(chunk);
    let mut flushed = None;

    while next < total || player.queued_frames() > 0 {
        if let Some(after) = flush_after_ms
            && flushed.is_none()
            && start.elapsed() >= Duration::from_millis(after)
        {
            flushed = Some(player.flush_and_wait(Duration::from_millis(500)));
            break;
        }
        while next < total && player.free_frames() >= chunk {
            buf.clear();
            buf.extend((next..(next + chunk).min(total)).map(sample_at));
            next += player.push(&buf);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    // Let the device drain its own buffer before the stream is dropped.
    std::thread::sleep(Duration::from_millis(60));

    let played_ms = player.played_frames() as f32 * 1000.0 / rate;
    match flushed {
        Some(Some(latency)) => println!(
            "  Flushed after {} ms: ring cleared in {:.1} ms. Heard {:.0} of {} ms (spoken cursor).",
            flush_after_ms.unwrap_or(0),
            latency.as_secs_f64() * 1000.0,
            played_ms,
            ms
        ),
        Some(None) => println!("  Flush was not acknowledged within 500 ms. Is the audio device stalled?"),
        None => println!("  Played {played_ms:.0} ms."),
    }
    Ok(())
}
