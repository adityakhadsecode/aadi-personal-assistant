//! aadi-core: Aadi's real-time audio engine.
//!
//! `serve` runs the real-time loop: mic -> Silero VAD -> utterances to the brain,
//! TTS from the brain -> speaker, and barge-in (flush + spoken cursor). The other
//! subcommands are hardware and model checks.

mod audio;
mod config;
mod engine;
mod server;
mod vad;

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
    /// Run the audio engine and wait for aadi-brain on the [ipc] address
    Serve {
        /// Fake microphone for tests: "SECONDS:FILE.wav,..." (times count from
        /// when the brain connects)
        #[arg(long)]
        mic_script: Option<String>,
        /// Don't open the speakers; consume audio on a real-time clock instead
        #[arg(long)]
        null_output: bool,
        /// With --null-output: record what would have been played to this WAV
        #[arg(long, requires = "null_output")]
        record_output: Option<PathBuf>,
        /// Exit when the brain disconnects
        #[arg(long)]
        once: bool,
    },
    /// Run Silero VAD over a WAV file and print the utterances it finds
    Vad {
        wav: PathBuf,
    },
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

    // onnxruntime logs every session option at info level; keep it to warnings.
    let filter = EnvFilter::try_from_env("AADI_LOG")
        .unwrap_or_else(|_| EnvFilter::new(format!("{},ort=warn", config.logging.level)));
    tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr).init();
    tracing::debug!("config: {}", config_path.display());

    match cli.command {
        Command::Serve { mic_script, null_output, record_output, once } => {
            serve(&config, mic_script, null_output, record_output, once)
        }
        Command::Vad { wav } => vad_file(&config, &wav),
        Command::Devices => audio::devices::print_devices(),
        Command::Meter { seconds } => meter(&config, seconds),
        Command::Beep { freq, ms, flush_after_ms, volume } => beep(&config, freq, ms, flush_after_ms, volume),
    }
}

fn serve(
    config: &config::Config,
    mic_script: Option<String>,
    null_output: bool,
    record_output: Option<PathBuf>,
    once: bool,
) -> Result<()> {
    let segmenter = vad::SegmenterConfig::from_config(&config.vad);
    let opts = engine::EngineOptions {
        input: match mic_script {
            Some(spec) => engine::InputSpec::Script(spec),
            None => engine::InputSpec::Device(config.audio.input_device.clone()),
        },
        output: if null_output {
            engine::OutputSpec::Virtual { rate: 48_000, record: record_output }
        } else {
            engine::OutputSpec::Device(config.audio.output_device.clone())
        },
        model: vad::model_path(&config.vad),
        segmenter,
        tts_rate: config.audio.tts_sample_rate,
    };
    let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
    let (ev_tx, ev_rx) = tokio::sync::mpsc::unbounded_channel();
    let (info, engine_thread) = engine::spawn(opts, cmd_rx, ev_tx)?;
    println!("  mic:     {} ({} Hz)", info.input, info.input_rate);
    println!("  speaker: {} ({} Hz)", info.output, info.output_rate);
    println!("  barge-in: {}", if info.barge_in { "on" } else { "off (half duplex)" });

    let addr: std::net::SocketAddr = format!("{}:{}", config.ipc.host, config.ipc.port)
        .parse()
        .map_err(|e| anyhow::anyhow!("bad [ipc] host/port: {e}"))?;
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let result = runtime.block_on(server::serve(addr, info, cmd_tx.clone(), ev_rx, once));
    let _ = cmd_tx.send(engine::Command::Shutdown);
    let _ = engine_thread.join();
    result
}

fn vad_file(config: &config::Config, wav: &std::path::Path) -> Result<()> {
    let (pcm, rate) = audio::capture::read_wav_mono(wav)?;
    let pcm = audio::resample::Resampler::convert(rate, vad::RATE, &pcm);
    let mut silero = vad::Silero::load(&vad::model_path(&config.vad))?;
    let mut segmenter = vad::Segmenter::new(vad::SegmenterConfig::from_config(&config.vad));
    let mut events = Vec::new();
    let mut probs = String::new();
    let started = Instant::now();
    let frames = pcm.len() / vad::FRAME;
    let mut utterance_start = 0.0;
    for (i, frame) in pcm.as_chunks::<{ vad::FRAME }>().0.iter().enumerate() {
        let p = silero.prob(frame)?;
        probs.push(if p >= config.vad.threshold { '#' } else if p >= config.vad.threshold - 0.15 { '+' } else { '.' });
        segmenter.push(frame, p, false, &mut events);
        let t = (i + 1) as f32 * vad::FRAME_MS as f32 / 1000.0;
        for e in events.drain(..) {
            match e {
                vad::VadEvent::Start { preroll, .. } => {
                    utterance_start = t - preroll.len() as f32 / vad::RATE as f32;
                    println!("  {t:6.2}s  speech start (audio from {utterance_start:.2}s)");
                }
                vad::VadEvent::Pause => println!("  {t:6.2}s  pause (early transcription would start here)"),
                vad::VadEvent::Resume => println!("  {t:6.2}s  resume"),
                vad::VadEvent::End { speech_ms, forced, .. } => println!(
                    "  {t:6.2}s  speech end: {:.2}s of audio, {speech_ms} ms speech{}",
                    t - utterance_start,
                    if forced { " (cut at max length)" } else { "" }
                ),
                vad::VadEvent::Audio(_) => {}
            }
        }
    }
    let took = started.elapsed().as_secs_f64() * 1000.0;
    println!("  frames: {probs}");
    println!(
        "  {frames} frames of {} ms in {took:.0} ms ({:.2} ms per frame)",
        vad::FRAME_MS,
        took / frames.max(1) as f64
    );
    Ok(())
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
