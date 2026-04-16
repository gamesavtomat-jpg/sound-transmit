#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use atomic_float::AtomicF32;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use eframe::egui;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::net::{SocketAddr, UdpSocket};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::Duration;
use enigo::{Enigo, MouseControllable, MouseButton};

const HS_HELLO: u8 = 0x01;
const HS_ACK: u8 = 0x02;

const JITTER_BUFFER_SAMPLES: usize = 4800;
const REFILL_THRESHOLD: usize = JITTER_BUFFER_SAMPLES / 2;

// --- Config ---

#[derive(Serialize, Deserialize, Default)]
struct AppConfig {
    port: String,
    playback_device_name: Option<String>,
    loopback_device_name: Option<String>,
}

fn config_path() -> Option<std::path::PathBuf> {
    directories::ProjectDirs::from("com", "yourname", "MicStreamerRecv")
        .map(|d| d.config_dir().join("config.json"))
}

fn load_config() -> AppConfig {
    config_path()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| AppConfig { 
            port: "6767".to_string(), 
            playback_device_name: None,
            loopback_device_name: None,
        })
}

fn save_config(cfg: &AppConfig) {
    if let Some(path) = config_path() {
        if let Some(parent) = path.parent() { let _ = std::fs::create_dir_all(parent); }
        if let Ok(json) = serde_json::to_string_pretty(cfg) { let _ = std::fs::write(path, json); }
    }
}

#[derive(Default)]
struct ConnectionState {
    hs_addr: Option<SocketAddr>,
    audio_addr: Option<SocketAddr>,
}

struct SharedAudio {
    buffer: Mutex<VecDeque<f32>>,
    filling: AtomicBool,
}

impl SharedAudio {
    fn new() -> Arc<Self> {
        Arc::new(Self { buffer: Mutex::new(VecDeque::new()), filling: AtomicBool::new(true) })
    }
}

// --- App ---

struct RecvApp {
    port: String,
    output_devices: Vec<cpal::Device>,
    selected_playback_idx: usize,
    selected_loopback_idx: usize,
    playback_stream: Option<cpal::Stream>,
    loopback_stream: Option<cpal::Stream>,
    error_msg: Option<String>,
    stream_error: Arc<Mutex<Option<String>>>, // Tracking sudden device disconnects
    pb_volume: Arc<AtomicF32>,
    lb_volume: Arc<AtomicF32>,
    smoothed_pb: f32,
    smoothed_lb: f32,
    connected: Arc<AtomicBool>,
    run_flag: Arc<AtomicBool>,
}

impl RecvApp {
    fn new() -> Self {
        let host = cpal::default_host();
        let cfg = load_config();

        let output_devices: Vec<cpal::Device> = host.output_devices().map(|d| d.collect()).unwrap_or_default();
        
        let get_device_idx = |device_name: Option<&str>| -> usize {
            device_name
                .and_then(|n| output_devices.iter().position(|d| d.name().ok().as_deref() == Some(n)))
                .or_else(|| {
                    host.default_output_device().and_then(|def| {
                        let name = def.name().ok()?;
                        output_devices.iter().position(|d| d.name().ok().as_deref() == Some(&name))
                    })
                })
                .unwrap_or(0)
        };

        let selected_playback_idx = get_device_idx(cfg.playback_device_name.as_deref());
        let selected_loopback_idx = get_device_idx(cfg.loopback_device_name.as_deref());

        let mut app = Self {
            port: cfg.port,
            output_devices,
            selected_playback_idx,
            selected_loopback_idx,
            playback_stream: None,
            loopback_stream: None,
            error_msg: None,
            stream_error: Arc::new(Mutex::new(None)),
            pb_volume: Arc::new(AtomicF32::new(0.0)),
            lb_volume: Arc::new(AtomicF32::new(0.0)),
            smoothed_pb: 0.0,
            smoothed_lb: 0.0,
            connected: Arc::new(AtomicBool::new(false)),
            run_flag: Arc::new(AtomicBool::new(false)),
        };

        if let Err(e) = app.start_stream() { app.error_msg = Some(e.to_string()); }
        app
    }

    fn save_current_config(&self) {
        save_config(&AppConfig {
            port: self.port.clone(),
            playback_device_name: self.output_devices.get(self.selected_playback_idx).and_then(|d| d.name().ok()),
            loopback_device_name: self.output_devices.get(self.selected_loopback_idx).and_then(|d| d.name().ok()),
        });
    }

    fn is_streaming(&self) -> bool { self.playback_stream.is_some() }

    fn start_stream(&mut self) -> anyhow::Result<()> {
        self.stop_stream();
        
        let run_flag = Arc::new(AtomicBool::new(true));
        self.run_flag = Arc::clone(&run_flag);

        if self.output_devices.is_empty() { anyhow::bail!("Нет устройств вывода"); }

        let audio_port: u16 = self.port.trim().parse().map_err(|_| anyhow::anyhow!("Неверный порт"))?;
        let hs_port = audio_port + 1;
        let lb_port = audio_port + 2; 
        let video_port = audio_port + 3;
        let ctrl_port = audio_port + 4;

        // ── Sockets ───────────────────────────────────────────────────────────
        let audio_socket = UdpSocket::bind(format!("0.0.0.0:{}", audio_port))?;
        audio_socket.set_nonblocking(true)?;

        let hs_socket = UdpSocket::bind(format!("0.0.0.0:{}", hs_port))?;
        hs_socket.set_nonblocking(true)?;

        let lb_socket = Arc::new(UdpSocket::bind("0.0.0.0:0")?);
        let video_socket = Arc::new(UdpSocket::bind("0.0.0.0:0")?);

        let ctrl_socket = UdpSocket::bind(format!("0.0.0.0:{}", ctrl_port))?;
        ctrl_socket.set_nonblocking(true)?;

        let connected = Arc::clone(&self.connected);
        let run_flag_hs = Arc::clone(&run_flag);
        let conn_state = Arc::new(Mutex::new(ConnectionState::default()));
        let conn_state_hs = Arc::clone(&conn_state);

        let sender_lb_target: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let sender_vid_target: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

        let sender_lb_target_hs = Arc::clone(&sender_lb_target);
        let sender_vid_target_hs = Arc::clone(&sender_vid_target);

        // ── Handshake thread ──────────────────────────────────────────────────
        {
            let connected = Arc::clone(&connected);
            std::thread::spawn(move || {
                let mut buf = [0u8; 1];
                let mut last_hello = std::time::Instant::now();
                loop {
                    if !run_flag_hs.load(Ordering::Relaxed) { break; }
                    match hs_socket.recv_from(&mut buf) {
                        Ok((1, src)) if buf[0] == HS_HELLO => {
                            let mut state = conn_state_hs.lock().unwrap();
                            let is_active = match state.hs_addr { Some(a) => a == src, None => { state.hs_addr = Some(src); true }};
                            if is_active {
                                let _ = hs_socket.send_to(&[HS_ACK], src);
                                connected.store(true, Ordering::Relaxed);
                                last_hello = std::time::Instant::now();
                                *sender_lb_target_hs.lock().unwrap() = Some(format!("{}:{}", src.ip(), lb_port));
                                *sender_vid_target_hs.lock().unwrap() = Some(format!("{}:{}", src.ip(), video_port));
                            }
                        }
                        _ => { std::thread::sleep(Duration::from_millis(10)); }
                    }
                    if connected.load(Ordering::Relaxed) && last_hello.elapsed() > Duration::from_secs(4) {
                        connected.store(false, Ordering::Relaxed);
                        let mut state = conn_state_hs.lock().unwrap();
                        state.hs_addr = None;
                        state.audio_addr = None;
                    }
                }
            });
        }

        // ── Control (Mouse) Thread ────────────────────────────────────────────
        {
            let run_flag = Arc::clone(&run_flag);
            std::thread::spawn(move || {
                let mut enigo = Enigo::new();
                let mut buf = [0u8; 32];
                
                let mut screen_w = 1920.0;
                let mut screen_h = 1080.0;
                if let Ok(monitors) = xcap::Monitor::all() {
                    if let Some(m) = monitors.first() {
                        screen_w = m.width().unwrap() as f32;
                        screen_h = m.height().unwrap() as f32;
                    }
                }

                loop {
                    if !run_flag.load(Ordering::Relaxed) { break; }
                    match ctrl_socket.recv_from(&mut buf) {
                        Ok((size, _)) if size >= 10 => {
                            if buf[0] == 0x03 {
                                let action = buf[1];
                                let x_ratio = f32::from_be_bytes(buf[2..6].try_into().unwrap());
                                let y_ratio = f32::from_be_bytes(buf[6..10].try_into().unwrap());

                                let x = (x_ratio * screen_w) as i32;
                                let y = (y_ratio * screen_h) as i32;

                                enigo.mouse_move_to(x, y);
                                match action {
                                    1 => enigo.mouse_down(MouseButton::Left),
                                    2 => enigo.mouse_up(MouseButton::Left),
                                    _ => {} 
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

        // ── Video Sending Thread (10 FPS) ─────────────────────────────────────
        {
            let run_flag = Arc::clone(&run_flag);
            let target_arc = Arc::clone(&sender_vid_target);
            std::thread::spawn(move || {
                let mut frame_id = 0u32;
                loop {
                    if !run_flag.load(Ordering::Relaxed) { break; }
                    let target_ip = target_arc.lock().unwrap().clone();
                    
                    if let Some(tgt) = target_ip {
                        if let Ok(monitors) = xcap::Monitor::all() {
                            if let Some(monitor) = monitors.first() {
                                if let Ok(image) = monitor.capture_image() {
                                    let dyn_img = image::DynamicImage::ImageRgba8(image);
                                    let resized = dyn_img.resize(1280, 720, image::imageops::FilterType::Nearest);

                                    let mut buf = Vec::new();
                                    let mut cursor = std::io::Cursor::new(&mut buf);
                                    
                                    if image::codecs::jpeg::JpegEncoder::new_with_quality(&mut cursor, 40).encode_image(&resized).is_ok() {
                                        frame_id += 1;
                                        let chunks: Vec<&[u8]> = buf.chunks(60000).collect();
                                        let total = chunks.len() as u16;

                                        for (i, chunk) in chunks.into_iter().enumerate() {
                                            let mut packet = Vec::with_capacity(10 + chunk.len());
                                            packet.extend_from_slice(&[0x56, 0x49]); // VI
                                            packet.extend_from_slice(&frame_id.to_be_bytes());
                                            packet.extend_from_slice(&(i as u16).to_be_bytes());
                                            packet.extend_from_slice(&total.to_be_bytes());
                                            packet.extend_from_slice(chunk);
                                            let _ = video_socket.send_to(&packet, &tgt);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    std::thread::sleep(Duration::from_millis(100)); // 10 FPS
                }
            });
        }

        // ── Audio recv thread ─────────────────────────────────────────────────
        let pb_audio = SharedAudio::new();
        {
            let pb_audio = pb_audio.clone();
            let run_flag = Arc::clone(&run_flag);
            let connected = Arc::clone(&connected);
            let conn_state = Arc::clone(&conn_state);
            std::thread::spawn(move || {
                let mut packet = [0u8; 65536];
                loop {
                    if !run_flag.load(Ordering::Relaxed) { break; }
                    match audio_socket.recv_from(&mut packet) {
                        Ok((size, src)) => {
                            if !connected.load(Ordering::Relaxed) { continue; }
                            let ok = {
                                let mut state = conn_state.lock().unwrap();
                                if let Some(hs) = state.hs_addr {
                                    if hs.ip() == src.ip() {
                                        match state.audio_addr { Some(a) => a == src, None => { state.audio_addr = Some(src); true } }
                                    } else { false }
                                } else { false }
                            };
                            if ok {
                                let raw: &[i16] = bytemuck::cast_slice(&packet[..size]);
                                let mut buf = pb_audio.buffer.lock().unwrap();
                                for &s in raw { buf.push_back(s as f32 / i16::MAX as f32); }
                            }
                        }
                        _ => { std::thread::sleep(Duration::from_millis(1)); }
                    }
                }
            });
        }

        // ── Playback stream ───────────────────────────────────────────────────
        let pb_dev = &self.output_devices[self.selected_playback_idx];
        let out_cfg = pb_dev.default_output_config()?;
        let pb_rate = out_cfg.sample_rate().0;
        let out_channels = out_cfg.channels() as usize;
        let out_fmt = out_cfg.sample_format();
        
        // We now use exactly the configuration the OS expects, dynamically!
        let pb_stream_cfg: cpal::StreamConfig = out_cfg.into();
        let pb_vol = Arc::clone(&self.pb_volume);

        macro_rules! make_playback {
            ($silence:expr, $scale:expr) => {{
                let pb = pb_audio.clone();
                let pb_vol = Arc::clone(&pb_vol);
                
                let mut resample_frac = 1.0f64;
                let mut last_f = 0.0f32;
                let mut next_f = 0.0f32;
                let ratio = 48000.0 / pb_rate as f64; // Scale 48kHz client input to ANY OS format
                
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
                        while resample_frac >= 1.0 {
                            last_f = next_f;
                            next_f = buf.pop_front().unwrap_or(0.0);
                            resample_frac -= 1.0;
                        }
                        
                        let f = last_f + (next_f - last_f) * resample_frac as f32;
                        resample_frac += ratio;
                        
                        sq += f * f;
                        for _ in 0..out_channels { if let Some(s) = it.next() { *s = $scale(f); } }
                    }
                    pb_vol.store((sq / frames as f32).sqrt(), Ordering::Relaxed);
                }
            }};
        }

        let err_cb_pb = {
            let stream_err = Arc::clone(&self.stream_error);
            move |e: cpal::StreamError| {
                *stream_err.lock().unwrap() = Some(format!("Устройство воспроизведения отключено: {}", e));
            }
        };

        let playback_stream = match out_fmt {
            SampleFormat::F32 => pb_dev.build_output_stream(&pb_stream_cfg, make_playback!(0.0f32, |f: f32| f), err_cb_pb, None)?,
            SampleFormat::I16 => pb_dev.build_output_stream(&pb_stream_cfg, make_playback!(0i16, |f: f32| (f * i16::MAX as f32) as i16), err_cb_pb, None)?,
            SampleFormat::U16 => pb_dev.build_output_stream(&pb_stream_cfg, make_playback!(32768u16, |f: f32| ((f * i16::MAX as f32) as i32 + 32768) as u16), err_cb_pb, None)?,
            _ => anyhow::bail!("Unsupported output format"),
        };
        playback_stream.play()?;

        // ── Loopback capture ──────────────────────────────────────────────────
        let lb_dev = &self.output_devices[self.selected_loopback_idx];
        let lb_vol = Arc::clone(&self.lb_volume);
        let stream_error_arc = Arc::clone(&self.stream_error);
        let loopback_stream = self.build_loopback_stream(lb_dev, lb_socket, sender_lb_target, lb_vol, stream_error_arc);

        match loopback_stream {
            Ok(s) => { s.play()?; self.loopback_stream = Some(s); }
            Err(e) => { eprintln!("Loopback capture unavailable: {e}"); }
        }

        self.playback_stream = Some(playback_stream);
        self.error_msg = None;
        self.save_current_config();
        Ok(())
    }

    fn build_loopback_stream(
        &self, loopback_dev: &cpal::Device, lb_socket: Arc<UdpSocket>, sender_target: Arc<Mutex<Option<String>>>, lb_vol: Arc<AtomicF32>, stream_error: Arc<Mutex<Option<String>>>
    ) -> anyhow::Result<cpal::Stream> {
        #[cfg(target_os = "windows")]
        let host = cpal::host_from_id(cpal::HostId::Wasapi).map_err(|e| anyhow::anyhow!("WASAPI host unavailable: {e}"))?;
        #[cfg(not(target_os = "windows"))]
        let host = cpal::default_host();

        let device_name = loopback_dev.name()?;
        let lb_dev = host.output_devices()?.find(|d| d.name().ok().as_deref() == Some(&device_name))
            .ok_or_else(|| anyhow::anyhow!("Loopback device '{}' not found", device_name))?;

        let lb_cfg = lb_dev.default_output_config()?;
        let lb_rate = lb_cfg.sample_rate().0;
        let lb_channels = lb_cfg.channels() as usize;
        let lb_fmt = lb_cfg.sample_format();
        let lb_stream_cfg: cpal::StreamConfig = lb_cfg.into();

        macro_rules! make_loopback_callback {
            ($to_f32:expr) => {{
                let mut resample_pos = 0f64;
                let ratio = lb_rate as f64 / 48000f64;
                let mut last_mono = 0f32;
                let socket = Arc::clone(&lb_socket);
                let target = Arc::clone(&sender_target);
                let lb_vol = Arc::clone(&lb_vol);
                move |data: &[_], _: &_| {
                    let tgt = target.lock().unwrap().clone();
                    let Some(tgt_addr) = tgt else { return; };

                    let mono: Vec<f32> = data.chunks(lb_channels).map(|frame| {
                        let sum: f32 = frame.iter().map(|s| $to_f32(s)).sum();
                        sum / lb_channels as f32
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
                    lb_vol.store((sq / resampled.len() as f32).sqrt(), Ordering::Relaxed);

                    let mut out = Vec::with_capacity(resampled.len() * 2);
                    for s in resampled {
                        let i = (s * i16::MAX as f32).clamp(i16::MIN as f32, i16::MAX as f32) as i16;
                        out.extend_from_slice(&i.to_le_bytes());
                    }
                    let _ = socket.send_to(&out, &tgt_addr);
                }
            }};
        }

        let err_cb_lb = move |e: cpal::StreamError| {
            *stream_error.lock().unwrap() = Some(format!("Захват аудио отключен: {}", e));
        };

        let stream = match lb_fmt {
            SampleFormat::F32 => lb_dev.build_input_stream(&lb_stream_cfg, make_loopback_callback!(|s: &f32| *s), err_cb_lb, None)?,
            SampleFormat::I16 => lb_dev.build_input_stream(&lb_stream_cfg, make_loopback_callback!(|s: &i16| *s as f32 / i16::MAX as f32), err_cb_lb, None)?,
            _ => anyhow::bail!("Unsupported loopback format"),
        };
        Ok(stream)
    }

    fn stop_stream(&mut self) {
        self.playback_stream = None;
        self.loopback_stream = None;
        self.smoothed_pb = 0.0;
        self.smoothed_lb = 0.0;
        self.pb_volume.store(0.0, Ordering::Relaxed);
        self.lb_volume.store(0.0, Ordering::Relaxed);
        self.connected.store(false, Ordering::Relaxed);
        self.run_flag.store(false, Ordering::Relaxed);
        *self.stream_error.lock().unwrap() = None;
    }
}

impl eframe::App for RecvApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Automatic Error Detection (Phone Link hijacking audio streams)
        let async_err = self.stream_error.lock().unwrap().take();
        if let Some(e) = async_err {
            self.stop_stream();
            self.error_msg = Some(e);
        }

        if self.is_streaming() {
            ctx.request_repaint();
            self.smoothed_pb += (self.pb_volume.load(Ordering::Relaxed) - self.smoothed_pb) * 0.2;
            self.smoothed_lb += (self.lb_volume.load(Ordering::Relaxed) - self.smoothed_lb) * 0.2;
        }

        let is_connected = self.connected.load(Ordering::Relaxed);

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("Сервер (Звук, Экран и Управление)");
            ui.add_space(10.0);

            ui.add_enabled_ui(!self.is_streaming(), |ui| {
                ui.horizontal(|ui| { ui.label("Порт:"); ui.text_edit_singleline(&mut self.port); });
                ui.add_space(6.0);

                let pb_name = self.output_devices.get(self.selected_playback_idx).and_then(|d| d.name().ok()).unwrap_or_else(|| "Нет устройства".to_string());
                egui::ComboBox::from_label("Воспроизведение (Микрофон клиента)").selected_text(pb_name).show_ui(ui, |ui| {
                    for (idx, d) in self.output_devices.iter().enumerate() {
                        ui.selectable_value(&mut self.selected_playback_idx, idx, d.name().unwrap_or_default());
                    }
                });

                ui.add_space(4.0);

                let lb_name = self.output_devices.get(self.selected_loopback_idx).and_then(|d| d.name().ok()).unwrap_or_else(|| "Нет устройства".to_string());
                egui::ComboBox::from_label("Захват (Системный звук)").selected_text(lb_name).show_ui(ui, |ui| {
                    for (idx, d) in self.output_devices.iter().enumerate() {
                        ui.selectable_value(&mut self.selected_loopback_idx, idx, d.name().unwrap_or_default());
                    }
                });
            });

            ui.add_space(16.0);

            if self.is_streaming() {
                if ui.button("⏹ Остановить").clicked() { self.stop_stream(); }
            } else {
                if ui.button("▶ Запустить").clicked() {
                    if let Err(e) = self.start_stream() { self.error_msg = Some(e.to_string()); }
                }
            }

            ui.add_space(15.0);

            if self.is_streaming() {
                ui.horizontal(|ui| {
                    let time = ui.input(|i| i.time);
                    let (dot_color, label) = if is_connected {
                        let p = ((time * 5.0).sin() as f32 * 102.0 + 153.0) as u8;
                        (egui::Color32::from_rgba_unmultiplied(0, 200, 100, p), format!("Подключено — порт {}", self.port))
                    } else {
                        (egui::Color32::from_rgba_unmultiplied(160, 160, 160, 180), format!("Ждем подключения на порту {}...", self.port))
                    };
                    let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                    ui.painter().circle_filled(rect.center(), 5.0, dot_color);
                    ui.label(label);
                });

                ui.add_space(8.0);
                ui.label("Входящее аудио (микрофон клиента):");
                let a = ((self.smoothed_pb * 6.0).clamp(0.0, 1.0) * 255.0) as u8;
                let (r, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 20.0), egui::Sense::hover());
                ui.painter().rect_filled(r, 3.0, egui::Color32::from_rgba_unmultiplied(0, 200, 100, a));

                ui.add_space(6.0);
                ui.label(if self.loopback_stream.is_some() { "Отправляемое аудио (loopback):" } else { "Отправляемое аудио (loopback недоступен):" });
                let a2 = ((self.smoothed_lb * 6.0).clamp(0.0, 1.0) * 255.0) as u8;
                let (r2, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 20.0), egui::Sense::hover());
                ui.painter().rect_filled(r2, 3.0, egui::Color32::from_rgba_unmultiplied(0, 140, 255, a2));
            }

            if let Some(err) = &self.error_msg {
                ui.add_space(10.0);
                ui.colored_label(egui::Color32::RED, err);
            }
        });
    }
}

fn main() -> eframe::Result<()> {
    eframe::run_native("Receiver Server App", eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([460.0, 380.0]),
        ..Default::default()
    }, Box::new(|_cc| Box::new(RecvApp::new())))
}