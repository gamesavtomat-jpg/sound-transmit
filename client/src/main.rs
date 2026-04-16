#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use atomic_float::AtomicF32;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use eframe::egui;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::net::UdpSocket;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

const HS_HELLO: u8 = 0x01;
const HS_ACK: u8 = 0x02;

// port   — sender mic → receiver
// port+1 — handshake
// port+2 — receiver loopback → sender playback
// port+3 — receiver video → sender video UI
// port+4 — sender mouse control → receiver
const JITTER_BUFFER_SAMPLES: usize = 4800;
const REFILL_THRESHOLD: usize = JITTER_BUFFER_SAMPLES / 2;

// --- Config ---

#[derive(Serialize, Deserialize, Default)]
struct AppConfig {
    ip: String,
    port: String,
    input_device_name: Option<String>,
    output_device_name: Option<String>,
}

fn config_path() -> Option<std::path::PathBuf> {
    directories::ProjectDirs::from("com", "yourname", "MicStreamer")
        .map(|dirs| dirs.config_dir().join("config.json"))
}

fn load_config() -> AppConfig {
    let path = match config_path() {
        Some(p) => p,
        None => return AppConfig::default(),
    };
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| AppConfig {
            ip: "127.0.0.1".to_string(),
            port: "6767".to_string(),
            input_device_name: None,
            output_device_name: None,
        })
}

fn save_config(cfg: &AppConfig) {
    if let Some(path) = config_path() {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(cfg) {
            let _ = std::fs::write(path, json);
        }
    }
}

struct SharedAudio {
    buffer: Mutex<VecDeque<f32>>,
    filling: AtomicBool,
}

impl SharedAudio {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            buffer: Mutex::new(VecDeque::new()),
            filling: AtomicBool::new(true),
        })
    }
}

// --- App ---

struct AudioStreamApp {
    ip: String,
    port: String,
    input_devices: Vec<cpal::Device>,
    selected_input_idx: usize,
    output_devices: Vec<cpal::Device>,
    selected_output_idx: usize,
    capture_stream: Option<cpal::Stream>,
    playback_stream: Option<cpal::Stream>,
    error_msg: Option<String>,
    mic_volume: Arc<AtomicF32>,
    pb_volume: Arc<AtomicF32>,
    smoothed_mic: f32,
    smoothed_pb: f32,
    connected: Arc<AtomicBool>,
    run_flag: Arc<AtomicBool>,

    // Video & Control specific
    new_video_image: Arc<Mutex<Option<egui::ColorImage>>>,
    video_texture: Option<egui::TextureHandle>,
    last_left_down: bool,
    ctrl_socket: Option<Arc<UdpSocket>>,
    ctrl_target: Option<String>,
}

impl AudioStreamApp {
    fn new() -> Self {
        let host = cpal::default_host();
        let cfg = load_config();

        let input_devices: Vec<cpal::Device> = host.input_devices().map(|d| d.collect()).unwrap_or_default();
        let output_devices: Vec<cpal::Device> = host.output_devices().map(|d| d.collect()).unwrap_or_default();

        let selected_input_idx = cfg.input_device_name.as_deref()
            .and_then(|n| input_devices.iter().position(|d| d.name().ok().as_deref() == Some(n)))
            .or_else(|| {
                host.default_input_device().and_then(|def| {
                    let name = def.name().ok()?;
                    input_devices.iter().position(|d| d.name().ok().as_deref() == Some(&name))
                })
            }).unwrap_or(0);

        let selected_output_idx = cfg.output_device_name.as_deref()
            .and_then(|n| output_devices.iter().position(|d| d.name().ok().as_deref() == Some(n)))
            .or_else(|| {
                host.default_output_device().and_then(|def| {
                    let name = def.name().ok()?;
                    output_devices.iter().position(|d| d.name().ok().as_deref() == Some(&name))
                })
            }).unwrap_or(0);

        Self {
            ip: cfg.ip,
            port: cfg.port,
            input_devices,
            selected_input_idx,
            output_devices,
            selected_output_idx,
            capture_stream: None,
            playback_stream: None,
            error_msg: None,
            mic_volume: Arc::new(AtomicF32::new(0.0)),
            pb_volume: Arc::new(AtomicF32::new(0.0)),
            smoothed_mic: 0.0,
            smoothed_pb: 0.0,
            connected: Arc::new(AtomicBool::new(false)),
            run_flag: Arc::new(AtomicBool::new(false)),

            new_video_image: Arc::new(Mutex::new(None)),
            video_texture: None,
            last_left_down: false,
            ctrl_socket: None,
            ctrl_target: None,
        }
    }

    fn is_streaming(&self) -> bool {
        self.capture_stream.is_some()
    }

    fn save_current_config(&self) {
        save_config(&AppConfig {
            ip: self.ip.clone(),
            port: self.port.clone(),
            input_device_name: self.input_devices.get(self.selected_input_idx).and_then(|d| d.name().ok()),
            output_device_name: self.output_devices.get(self.selected_output_idx).and_then(|d| d.name().ok()),
        });
    }

    fn start_stream(&mut self) -> anyhow::Result<()> {
        self.stop_stream();
        let run_flag = Arc::new(AtomicBool::new(true));
        self.run_flag = Arc::clone(&run_flag);

        let audio_port: u16 = self.port.trim().parse().map_err(|_| anyhow::anyhow!("Invalid port"))?;
        let hs_port = audio_port + 1;
        let pb_port = audio_port + 2;
        let video_port = audio_port + 3;
        let ctrl_port = audio_port + 4;

        // Mic → receiver
        let mic_socket = Arc::new(UdpSocket::bind("0.0.0.0:0")?);
        mic_socket.connect(format!("{}:{}", self.ip, audio_port))?;

        // Mouse Control socket
        let ctrl_socket = Arc::new(UdpSocket::bind("0.0.0.0:0")?);
        self.ctrl_socket = Some(ctrl_socket.clone());
        self.ctrl_target = Some(format!("{}:{}", self.ip, ctrl_port));

        // Handshake
        let hs_socket = Arc::new(UdpSocket::bind("0.0.0.0:0")?);
        hs_socket.set_read_timeout(Some(Duration::from_millis(500)))?;
        let hs_target = format!("{}:{}", self.ip, hs_port);

        // Incoming audio
        let pb_socket = UdpSocket::bind(format!("0.0.0.0:{}", pb_port))?;
        pb_socket.set_nonblocking(true)?;

        // Incoming video
        let video_socket = UdpSocket::bind(format!("0.0.0.0:{}", video_port))?;
        video_socket.set_nonblocking(true)?;

        // ── Handshake thread ──────────────────────────────────────────────────
        {
            let hs_socket = Arc::clone(&hs_socket);
            let connected = Arc::clone(&self.connected);
            let run_flag = Arc::clone(&run_flag);
            std::thread::spawn(move || {
                let mut last_hello = Instant::now() - Duration::from_secs(2);
                let mut last_ack = Instant::now();
                let mut buf = [0u8; 1];
                loop {
                    if !run_flag.load(Ordering::Relaxed) { break; }
                    if last_hello.elapsed() >= Duration::from_secs(1) {
                        let _ = hs_socket.send_to(&[HS_HELLO], &hs_target);
                        last_hello = Instant::now();
                    }
                    if let Ok((1, _)) = hs_socket.recv_from(&mut buf) {
                        if buf[0] == HS_ACK {
                            connected.store(true, Ordering::Relaxed);
                            last_ack = Instant::now();
                        }
                    }
                    if connected.load(Ordering::Relaxed) && last_ack.elapsed() > Duration::from_secs(4) {
                        connected.store(false, Ordering::Relaxed);
                    }
                }
            });
        }

        // ── Video recv thread ─────────────────────────────────────────────────
        {
            let video_socket = video_socket;
            let run_flag = Arc::clone(&run_flag);
            let new_img_ref = Arc::clone(&self.new_video_image);

            std::thread::spawn(move || {
                let mut current_frame_id = 0u32;
                let mut chunks_map: HashMap<u16, Vec<u8>> = HashMap::new();
                let mut expected_chunks = 0u16;
                let mut buf = [0u8; 65500];

                loop {
                    if !run_flag.load(Ordering::Relaxed) { break; }
                    match video_socket.recv_from(&mut buf) {
                        Ok((size, _)) => {
                            if size < 10 { continue; }
                            if buf[0] != 0x56 || buf[1] != 0x49 { continue; } // Header "VI"

                            let frame_id = u32::from_be_bytes(buf[2..6].try_into().unwrap());
                            let chunk_idx = u16::from_be_bytes(buf[6..8].try_into().unwrap());
                            let total_chunks = u16::from_be_bytes(buf[8..10].try_into().unwrap());

                            if frame_id > current_frame_id {
                                current_frame_id = frame_id;
                                chunks_map.clear();
                                expected_chunks = total_chunks;
                            }

                            if frame_id == current_frame_id {
                                chunks_map.insert(chunk_idx, buf[10..size].to_vec());
                                if chunks_map.len() as u16 == expected_chunks {
                                    let mut jpeg_data = Vec::with_capacity(expected_chunks as usize * 60000);
                                    for i in 0..expected_chunks {
                                        if let Some(chunk) = chunks_map.get(&i) {
                                            jpeg_data.extend_from_slice(chunk);
                                        }
                                    }
                                    if let Ok(img) = image::load_from_memory(&jpeg_data) {
                                        let rgba = img.to_rgba8();
                                        let size = [rgba.width() as _, rgba.height() as _];
                                        let color_image = egui::ColorImage::from_rgba_unmultiplied(size, rgba.as_flat_samples().as_slice());
                                        *new_img_ref.lock().unwrap() = Some(color_image);
                                    }
                                }
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        _ => {}
                    }
                }
            });
        }

        // ── Playback recv thread ──────────────────────────────────────────────
        let pb_audio = SharedAudio::new();
        {
            let pb_audio = pb_audio.clone();
            let run_flag = Arc::clone(&run_flag);
            std::thread::spawn(move || {
                let mut packet = [0u8; 65536];
                loop {
                    if !run_flag.load(Ordering::Relaxed) { break; }
                    match pb_socket.recv_from(&mut packet) {
                        Ok((size, _)) => {
                            let raw: &[i16] = bytemuck::cast_slice(&packet[..size]);
                            let mut buf = pb_audio.buffer.lock().unwrap();
                            for &s in raw {
                                buf.push_back(s as f32 / i16::MAX as f32);
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        _ => {}
                    }
                }
            });
        }

        // ── Mic capture stream ────────────────────────────────────────────────
        if self.input_devices.is_empty() { anyhow::bail!("No input devices"); }
        let in_dev = &self.input_devices[self.selected_input_idx];
        let in_cfg = in_dev.default_input_config()?;
        let device_rate = in_cfg.sample_rate().0;
        let device_channels = in_cfg.channels() as usize;
        let in_stream_cfg: cpal::StreamConfig = in_cfg.clone().into();
        let in_fmt = in_cfg.sample_format();
        let mic_vol = Arc::clone(&self.mic_volume);

        macro_rules! make_capture {
            ($to_f32:expr) => {{
                let mut resample_pos = 0f64;
                let ratio = device_rate as f64 / 48000f64;
                let mut last_mono = 0f32;
                let socket = Arc::clone(&mic_socket);
                let mic_vol = Arc::clone(&mic_vol);
                move |data: &[_], _: &_| {
                    let mono: Vec<f32> = data.chunks(device_channels).map(|frame| {
                        let sum: f32 = frame.iter().map(|s| $to_f32(s)).sum();
                        sum / device_channels as f32
                    }).collect();
                    if mono.is_empty() { return; }

                    let mut resampled = Vec::new();
                    while resample_pos < mono.len() as f64 {
                        let idx = resample_pos as usize;
                        let frac = resample_pos - idx as f64;
                        let a = if idx == 0 { last_mono } else { mono[idx - 1] };
                        let b = mono.get(idx).copied().unwrap_or(a);
                        resampled.push(a + (b - a) * frac as f32);
                        resample_pos += ratio;
                    }
                    resample_pos -= mono.len() as f64;
                    last_mono = *mono.last().unwrap();

                    let sq: f32 = resampled.iter().map(|&s| s * s).sum();
                    mic_vol.store((sq / resampled.len() as f32).sqrt(), Ordering::Relaxed);

                    let mut out = Vec::with_capacity(resampled.len() * 2);
                    for s in resampled {
                        let i = (s * i16::MAX as f32).clamp(i16::MIN as f32, i16::MAX as f32) as i16;
                        out.extend_from_slice(&i.to_le_bytes());
                    }
                    let _ = socket.send(&out);
                }
            }};
        }

        let capture_stream = match in_fmt {
            SampleFormat::I16 => in_dev.build_input_stream(&in_stream_cfg, make_capture!(|s: &i16| *s as f32 / i16::MAX as f32), |e| eprintln!("Capture: {e}"), None)?,
            SampleFormat::F32 => in_dev.build_input_stream(&in_stream_cfg, make_capture!(|s: &f32| *s), |e| eprintln!("Capture: {e}"), None)?,
            _ => anyhow::bail!("Unsupported input format"),
        };
        capture_stream.play()?;

        // ── Playback stream (incoming loopback → speakers) ────────────────────
        if self.output_devices.is_empty() { anyhow::bail!("No output devices"); }
        let out_dev = &self.output_devices[self.selected_output_idx];
        let out_cfg = out_dev.default_output_config()?;
        let out_channels = out_cfg.channels() as usize;
        let out_fmt = out_cfg.sample_format();
        let out_stream_cfg = cpal::StreamConfig {
            channels: out_channels as u16,
            sample_rate: cpal::SampleRate(48000),
            buffer_size: cpal::BufferSize::Default,
        };
        let pb_vol = Arc::clone(&self.pb_volume);

        macro_rules! make_playback {
            ($silence:expr, $scale:expr) => {{
                let pb = pb_audio.clone();
                let pb_vol = Arc::clone(&pb_vol);
                move |output: &mut [_], _: &_| {
                    let mut buf = pb.buffer.lock().unwrap();
                    if buf.len() < REFILL_THRESHOLD { pb.filling.store(true, Ordering::Relaxed); }
                    if pb.filling.load(Ordering::Relaxed) {
                        for s in output.iter_mut() { *s = $silence; }
                        if buf.len() >= JITTER_BUFFER_SAMPLES { pb.filling.store(false, Ordering::Relaxed); }
                        return;
                    }
                    let frames = output.len() / out_channels;
                    let mut sq = 0f32;
                    let mut it = output.iter_mut();
                    for _ in 0..frames {
                        let f = buf.pop_front().unwrap_or(0.0);
                        sq += f * f;
                        for _ in 0..out_channels {
                            if let Some(s) = it.next() { *s = $scale(f); }
                        }
                    }
                    pb_vol.store((sq / frames as f32).sqrt(), Ordering::Relaxed);
                }
            }};
        }

        let playback_stream = match out_fmt {
            SampleFormat::F32 => out_dev.build_output_stream(&out_stream_cfg, make_playback!(0.0f32, |f: f32| f), |e| eprintln!("Playback: {e}"), None)?,
            SampleFormat::I16 => out_dev.build_output_stream(&out_stream_cfg, make_playback!(0i16, |f: f32| (f * i16::MAX as f32) as i16), |e| eprintln!("Playback: {e}"), None)?,
            SampleFormat::U16 => out_dev.build_output_stream(&out_stream_cfg, make_playback!(32768u16, |f: f32| ((f * i16::MAX as f32) as i32 + 32768) as u16), |e| eprintln!("Playback: {e}"), None)?,
            _ => anyhow::bail!("Unsupported output format"),
        };
        playback_stream.play()?;

        self.capture_stream = Some(capture_stream);
        self.playback_stream = Some(playback_stream);
        self.error_msg = None;
        self.save_current_config();
        Ok(())
    }

    fn stop_stream(&mut self) {
        self.capture_stream = None;
        self.playback_stream = None;
        self.smoothed_mic = 0.0;
        self.smoothed_pb = 0.0;
        self.mic_volume.store(0.0, Ordering::Relaxed);
        self.pb_volume.store(0.0, Ordering::Relaxed);
        self.connected.store(false, Ordering::Relaxed);
        self.run_flag.store(false, Ordering::Relaxed);
        self.ctrl_socket = None;
        self.ctrl_target = None;
        self.video_texture = None;
    }
}

impl eframe::App for AudioStreamApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.is_streaming() {
            ctx.request_repaint();
            self.smoothed_mic += (self.mic_volume.load(Ordering::Relaxed) - self.smoothed_mic) * 0.2;
            self.smoothed_pb += (self.pb_volume.load(Ordering::Relaxed) - self.smoothed_pb) * 0.2;
        }

        // Загрузка нового кадра видео в текстуру
        if let Some(img) = self.new_video_image.lock().unwrap().take() {
            self.video_texture = Some(ctx.load_texture("video", img, Default::default()));
        }

        let is_connected = self.connected.load(Ordering::Relaxed);

        // Главное окно настроек
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("Клиент (Звук, Видео и Управление)");
            ui.add_space(10.0);

            ui.add_enabled_ui(!self.is_streaming(), |ui| {
                ui.horizontal(|ui| {
                    ui.label("IP:"); ui.text_edit_singleline(&mut self.ip);
                    ui.label("Порт:"); ui.text_edit_singleline(&mut self.port);
                });
                ui.add_space(10.0);

                let in_name = self.input_devices.get(self.selected_input_idx).and_then(|d| d.name().ok()).unwrap_or_else(|| "Нет устройства".to_string());
                egui::ComboBox::from_label("Микрофон").selected_text(in_name).show_ui(ui, |ui| {
                    for (idx, d) in self.input_devices.iter().enumerate() {
                        ui.selectable_value(&mut self.selected_input_idx, idx, d.name().unwrap_or_default());
                    }
                });

                let out_name = self.output_devices.get(self.selected_output_idx).and_then(|d| d.name().ok()).unwrap_or_else(|| "Нет устройства".to_string());
                egui::ComboBox::from_label("Динамики").selected_text(out_name).show_ui(ui, |ui| {
                    for (idx, d) in self.output_devices.iter().enumerate() {
                        ui.selectable_value(&mut self.selected_output_idx, idx, d.name().unwrap_or_default());
                    }
                });
            });

            ui.add_space(20.0);

            if self.is_streaming() {
                if ui.button("⏹ Отключиться").clicked() { self.stop_stream(); }
            } else {
                if ui.button("▶ Подключиться").clicked() {
                    if let Err(e) = self.start_stream() { self.error_msg = Some(e.to_string()); }
                }
            }

            ui.add_space(15.0);

            if self.is_streaming() {
                ui.horizontal(|ui| {
                    let time = ui.input(|i| i.time);
                    let (dot_color, label) = if is_connected {
                        let p = ((time * 5.0).sin() as f32 * 102.0 + 153.0) as u8;
                        (egui::Color32::from_rgba_unmultiplied(255, 0, 0, p), format!("Подключено к {}:{}", self.ip, self.port))
                    } else {
                        (egui::Color32::from_rgba_unmultiplied(160, 160, 160, 180), "Установка соединения...".to_string())
                    };
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                    ui.painter().circle_filled(rect.center(), 5.0, dot_color);
                    ui.label(label);
                });

                ui.add_space(8.0);
                ui.label("Микрофон:");
                let a = ((self.smoothed_mic * 6.0).clamp(0.0, 1.0) * 255.0) as u8;
                let (r, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 20.0), egui::Sense::hover());
                ui.painter().rect_filled(r, 3.0, egui::Color32::from_rgba_unmultiplied(0, 200, 100, a));

                ui.add_space(6.0);
                ui.label("Входящее аудио:");
                let a2 = ((self.smoothed_pb * 6.0).clamp(0.0, 1.0) * 255.0) as u8;
                let (r2, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 20.0), egui::Sense::hover());
                ui.painter().rect_filled(r2, 3.0, egui::Color32::from_rgba_unmultiplied(0, 140, 255, a2));
            }

            if let Some(err) = &self.error_msg {
                ui.add_space(10.0);
                ui.colored_label(egui::Color32::RED, format!("Ошибка: {}", err));
            }
        });

        // Второе окно: Видеопоток и Управление
        if let Some(tex) = &self.video_texture {
            let mut open = true;
            egui::Window::new("Удаленный экран")
                .open(&mut open)
                .default_size([800.0, 600.0])
                .show(ctx, |ui| {
                    let avail = ui.available_size();
                    if avail.x <= 0.0 || avail.y <= 0.0 { return; }
                    let aspect = tex.size()[0] as f32 / tex.size()[1] as f32;
                    let mut w = avail.x;
                    let mut h = w / aspect;
                    if h > avail.y { h = avail.y; w = h * aspect; }

                    let rect = ui.allocate_exact_size(egui::vec2(w, h), egui::Sense::click_and_drag()).0;
                    ui.painter().image(
                        tex.id(),
                        rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE
                    );

                    let response = ui.interact(rect, ui.id().with("video_interact"), egui::Sense::click_and_drag());

                    if response.hovered() {
                        if let Some(pos) = response.hover_pos() {
                            let x_ratio = (pos.x - rect.min.x) / rect.width();
                            let y_ratio = (pos.y - rect.min.y) / rect.height();

                            let left_down = ui.input(|i| i.pointer.primary_down());
                            let mut action = 0u8; // Move
                            if left_down && !self.last_left_down { action = 1; } // Down
                            else if !left_down && self.last_left_down { action = 2; } // Up
                            self.last_left_down = left_down;

                            if let (Some(sock), Some(tgt)) = (&self.ctrl_socket, &self.ctrl_target) {
                                let mut buf = [0u8; 10];
                                buf[0] = 0x03; // Header control
                                buf[1] = action;
                                buf[2..6].copy_from_slice(&x_ratio.to_be_bytes());
                                buf[6..10].copy_from_slice(&y_ratio.to_be_bytes());
                                let _ = sock.send_to(&buf, tgt);
                            }
                        }
                    } else {
                        self.last_left_down = false;
                    }
                });
            if !open { self.video_texture = None; }
        }
    }
}

fn main() -> eframe::Result<()> {
    eframe::run_native("Mic & Remote Control Streamer", eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([420.0, 380.0]),
        ..Default::default()
    }, Box::new(|_cc| Ok(Box::new(AudioStreamApp::new()))))
}