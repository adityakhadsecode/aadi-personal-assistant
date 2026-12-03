//! WebSocket bridge between the engine and aadi-brain.
//!
//! One brain at a time (a new connection replaces the old one). Text frames are
//! JSON control messages, binary frames are raw little-endian f32 mono PCM:
//!
//! core -> brain
//!   {"type":"hello", protocol, input, input_rate, output, output_rate, mic_rate, tts_rate, barge_in}
//!   {"type":"speech_start","barge_in":bool}   then binary mic audio (mic_rate) until speech_end
//!   {"type":"pause"} / {"type":"resume"}      silence long enough to transcribe early / speech again
//!   {"type":"speech_end","speech_ms","total_ms","forced"}
//!   {"type":"barge_in","id","played","played_ms"}   speaker already flushed
//!   {"type":"play_done","id","played","played_ms"}  the whole reply was played
//!   {"type":"stopped","id","played","played_ms"}    answer to "stop"
//!   {"type":"error","message"} / {"type":"pong"}
//!
//! brain -> core
//!   {"type":"play_start","id":N}  then binary TTS audio (tts_rate)
//!   {"type":"play_end","id":N}
//!   {"type":"stop"}
//!   {"type":"ping"}
//!
//! Only loopback peers are accepted, and any handshake with an Origin header is
//! refused, so a web page in a browser cannot listen to the mic or make Aadi talk.

use std::net::SocketAddr;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::json;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::sync::Notify;
use tokio_tungstenite::tungstenite::handshake::server::{ErrorResponse, Request, Response};
use tokio_tungstenite::tungstenite::{http, Message};

use crate::engine::{Command, EngineInfo, Event};

pub const PROTOCOL: u32 = 1;

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientMsg {
    PlayStart { id: u64 },
    PlayEnd { id: u64 },
    Stop,
    Ping,
}

struct Bridge {
    current: Mutex<Option<(u64, UnboundedSender<Message>)>>,
    commands: Mutex<Sender<Command>>,
    info: EngineInfo,
    once: bool,
    shutdown: Notify,
}

impl Bridge {
    fn command(&self, cmd: Command) {
        let _ = self.commands.lock().expect("commands lock").send(cmd);
    }

    fn is_current(&self, id: u64) -> bool {
        self.current.lock().expect("client lock").as_ref().map(|c| c.0) == Some(id)
    }

    fn send(&self, msg: Message) {
        if let Some((_, tx)) = self.current.lock().expect("client lock").as_ref() {
            let _ = tx.send(msg);
        }
    }

    fn hello(&self) -> Message {
        let mut v = serde_json::to_value(&self.info).expect("info serializes");
        v["type"] = json!("hello");
        v["protocol"] = json!(PROTOCOL);
        v["core_version"] = json!(env!("CARGO_PKG_VERSION"));
        Message::text(v.to_string())
    }
}

fn encode(event: Event) -> Message {
    let v = match event {
        Event::MicAudio(pcm) => {
            let mut bytes = Vec::with_capacity(pcm.len() * 4);
            for s in pcm {
                bytes.extend_from_slice(&s.to_le_bytes());
            }
            return Message::binary(bytes);
        }
        Event::SpeechStart { barge_in } => json!({"type": "speech_start", "barge_in": barge_in}),
        Event::Pause => json!({"type": "pause"}),
        Event::Resume => json!({"type": "resume"}),
        Event::SpeechEnd { speech_ms, total_ms, forced } => {
            json!({"type": "speech_end", "speech_ms": speech_ms, "total_ms": total_ms, "forced": forced})
        }
        Event::BargeIn { id, played, played_ms } => {
            json!({"type": "barge_in", "id": id, "played": played, "played_ms": played_ms})
        }
        Event::PlayDone { id, played, played_ms } => {
            json!({"type": "play_done", "id": id, "played": played, "played_ms": played_ms})
        }
        Event::Stopped { id, played, played_ms } => {
            json!({"type": "stopped", "id": id, "played": played, "played_ms": played_ms})
        }
    };
    Message::text(v.to_string())
}

fn error_msg(message: impl Into<String>) -> Message {
    Message::text(json!({"type": "error", "message": message.into()}).to_string())
}

pub async fn serve(
    addr: SocketAddr,
    info: EngineInfo,
    commands: Sender<Command>,
    events: UnboundedReceiver<Event>,
    once: bool,
) -> Result<()> {
    let listener = TcpListener::bind(addr).await.with_context(|| format!("listening on {addr} (is aadi-core already running?)"))?;
    println!("aadi-core listening on ws://{addr}");
    tracing::info!("listening on ws://{addr}");
    run(listener, info, commands, events, once).await
}

async fn run(
    listener: TcpListener,
    info: EngineInfo,
    commands: Sender<Command>,
    mut events: UnboundedReceiver<Event>,
    once: bool,
) -> Result<()> {
    let bridge = Arc::new(Bridge { current: Mutex::new(None), commands: Mutex::new(commands), info, once, shutdown: Notify::new() });

    let router = {
        let bridge = bridge.clone();
        tokio::spawn(async move {
            while let Some(event) = events.recv().await {
                bridge.send(encode(event));
            }
        })
    };

    let mut next_id = 0u64;
    loop {
        tokio::select! {
            accepted = listener.accept() => {
                let (stream, peer) = match accepted {
                    Ok(a) => a,
                    Err(e) => { tracing::warn!("accept failed: {e}"); continue; }
                };
                next_id += 1;
                let (bridge, id) = (bridge.clone(), next_id);
                tokio::spawn(async move {
                    if let Err(e) = handle(bridge, stream, peer, id).await {
                        tracing::warn!("client {id} ({peer}): {e:#}");
                    }
                });
            }
            _ = bridge.shutdown.notified() => break,
        }
    }
    router.abort();
    Ok(())
}

async fn handle(bridge: Arc<Bridge>, stream: TcpStream, peer: SocketAddr, id: u64) -> Result<()> {
    if !peer.ip().is_loopback() {
        tracing::warn!("refused a connection from {peer}: only this computer may connect");
        return Ok(());
    }
    let ws = tokio_tungstenite::accept_hdr_async(stream, |req: &Request, resp: Response| {
        if req.headers().contains_key(http::header::ORIGIN) {
            let mut refusal = ErrorResponse::new(Some("browsers may not connect to aadi-core".into()));
            *refusal.status_mut() = http::StatusCode::FORBIDDEN;
            return Err(refusal);
        }
        Ok(resp)
    })
    .await
    .context("websocket handshake")?;
    let (mut sink, mut incoming) = ws.split();

    let (tx, mut rx) = unbounded_channel::<Message>();
    let _ = tx.send(bridge.hello());
    let replaced = bridge.current.lock().expect("client lock").replace((id, tx.clone()));
    if let Some((old, old_tx)) = replaced {
        tracing::info!("client {id} replaces client {old}");
        let _ = old_tx.send(Message::Close(None));
    }
    tracing::info!("brain connected (client {id}, {peer})");
    bridge.command(Command::ClientConnected);

    let writer = tokio::spawn(async move {
        while let Some(msg) = rx.recv().await {
            let closing = matches!(msg, Message::Close(_));
            if sink.send(msg).await.is_err() || closing {
                break;
            }
        }
        let _ = sink.close().await;
    });

    while let Some(msg) = incoming.next().await {
        let msg = match msg {
            Ok(m) => m,
            Err(e) => {
                tracing::debug!("client {id} read error: {e}");
                break;
            }
        };
        if !bridge.is_current(id) {
            break;
        }
        match msg {
            Message::Text(text) => match serde_json::from_str::<ClientMsg>(text.as_str()) {
                Ok(ClientMsg::PlayStart { id }) => bridge.command(Command::PlayStart { id }),
                Ok(ClientMsg::PlayEnd { id }) => bridge.command(Command::PlayEnd { id }),
                Ok(ClientMsg::Stop) => bridge.command(Command::Stop),
                Ok(ClientMsg::Ping) => {
                    let _ = tx.send(Message::text(r#"{"type":"pong"}"#));
                }
                Err(e) => {
                    let _ = tx.send(error_msg(format!("bad message: {e}")));
                }
            },
            Message::Binary(bytes) => {
                if bytes.len() % 4 != 0 {
                    let _ = tx.send(error_msg("binary audio must be little-endian f32 samples"));
                    continue;
                }
                let pcm = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                bridge.command(Command::PlayAudio(pcm));
            }
            Message::Close(_) => break,
            _ => {}
        }
    }

    let was_current = {
        let mut current = bridge.current.lock().expect("client lock");
        if current.as_ref().map(|c| c.0) == Some(id) {
            *current = None;
            true
        } else {
            false
        }
    };
    if was_current {
        tracing::info!("brain disconnected (client {id})");
        bridge.command(Command::ClientGone);
        if bridge.once {
            bridge.shutdown.notify_one();
        }
    }
    drop(tx);
    let _ = writer.await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio_tungstenite::connect_async;
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;

    fn info() -> EngineInfo {
        EngineInfo {
            input: "test mic".into(),
            input_rate: 48_000,
            output: "test speaker".into(),
            output_rate: 48_000,
            mic_rate: 16_000,
            tts_rate: 24_000,
            barge_in: true,
        }
    }

    async fn start() -> (String, std::sync::mpsc::Receiver<Command>, UnboundedSender<Event>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
        let (ev_tx, ev_rx) = unbounded_channel();
        tokio::spawn(run(listener, info(), cmd_tx, ev_rx, false));
        (url, cmd_rx, ev_tx)
    }

    fn next_command(rx: &std::sync::mpsc::Receiver<Command>) -> Command {
        rx.recv_timeout(Duration::from_secs(2)).expect("a command")
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)] // the std receiver blocks a thread
    async fn hello_commands_audio_and_events_round_trip() {
        let (url, cmd_rx, ev_tx) = start().await;
        let (mut ws, _) = connect_async(&url).await.unwrap();

        let hello: serde_json::Value = serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
        assert_eq!(hello["type"], "hello");
        assert_eq!(hello["protocol"], PROTOCOL);
        assert_eq!(hello["tts_rate"], 24_000);
        assert!(matches!(next_command(&cmd_rx), Command::ClientConnected));

        ws.send(Message::text(r#"{"type":"play_start","id":7}"#)).await.unwrap();
        let samples = [0.5f32, -0.25];
        let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        ws.send(Message::binary(bytes)).await.unwrap();
        ws.send(Message::text(r#"{"type":"play_end","id":7}"#)).await.unwrap();
        assert!(matches!(next_command(&cmd_rx), Command::PlayStart { id: 7 }));
        match next_command(&cmd_rx) {
            Command::PlayAudio(pcm) => assert_eq!(pcm, samples),
            _ => panic!("expected audio"),
        }
        assert!(matches!(next_command(&cmd_rx), Command::PlayEnd { id: 7 }));

        ev_tx.send(Event::BargeIn { id: 7, played: 4800, played_ms: 200 }).unwrap();
        ev_tx.send(Event::MicAudio(vec![1.0, 0.0])).unwrap();
        let barge: serde_json::Value = serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
        assert_eq!((barge["type"].as_str(), barge["played"].as_u64()), (Some("barge_in"), Some(4800)));
        let audio = ws.next().await.unwrap().unwrap().into_data();
        assert_eq!(&audio[..], &[0, 0, 128, 63, 0, 0, 0, 0]);

        ws.send(Message::text(r#"{"type":"nonsense"}"#)).await.unwrap();
        let err: serde_json::Value = serde_json::from_str(ws.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
        assert_eq!(err["type"], "error");

        ws.close(None).await.unwrap();
        assert!(matches!(next_command(&cmd_rx), Command::ClientGone));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)] // the std receiver blocks a thread
    async fn browsers_are_refused() {
        let (url, cmd_rx, _ev_tx) = start().await;
        let mut request = url.into_client_request().unwrap();
        request.headers_mut().insert("Origin", "https://example.com".parse().unwrap());
        let refused = connect_async(request).await;
        assert!(refused.is_err(), "a handshake with an Origin header must fail");
        assert!(cmd_rx.recv_timeout(Duration::from_millis(200)).is_err(), "the engine never hears about it");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)] // the std receiver blocks a thread
    async fn a_new_brain_replaces_the_old_one() {
        let (url, cmd_rx, ev_tx) = start().await;
        let (mut first, _) = connect_async(&url).await.unwrap();
        first.next().await.unwrap().unwrap(); // hello
        assert!(matches!(next_command(&cmd_rx), Command::ClientConnected));
        let (mut second, _) = connect_async(&url).await.unwrap();
        second.next().await.unwrap().unwrap(); // hello
        assert!(matches!(next_command(&cmd_rx), Command::ClientConnected));

        // The old connection is closed; events go to the new one only.
        let closed = tokio::time::timeout(Duration::from_secs(2), first.next()).await.unwrap();
        assert!(matches!(closed, Some(Ok(Message::Close(_))) | None | Some(Err(_))));
        ev_tx.send(Event::Pause).unwrap();
        let msg = second.next().await.unwrap().unwrap();
        assert!(msg.to_text().unwrap().contains("pause"));
    }
}
