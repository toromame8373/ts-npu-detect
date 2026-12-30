//! ts-npu-detect — 録画TSを NPU (OpenVINO) で顔検出・場面転換検出する試作。
//!
//! - フレーム抽出: ffmpeg (exe の隣 or PATH)。無ければ画像フォルダ/画像1枚入力で動作。
//! - 場面転換: グレースケールヒストグラム差分 (CPU、軽量)。
//! - 顔検出: face-detection-retail-0004 (Apache-2.0) を OpenVINO で実行。
//!   デバイスは NPU → GPU → CPU の順に自動フォールバックし、使用デバイスを表示する。
//! - 出力: index.html (サムネイル+タイムスタンプ一覧) と result.json。
//! 映像はローカル処理のみ。外部送信しない (OpenVINO テレメトリも無効化)。

mod ov;

use serde::Serialize;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::Instant;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const MODEL_XML: &str = "face-detection-retail-0004.xml";

// ---------- ログ (コンソール + ファイル) ----------

static LOG: Mutex<Option<std::fs::File>> = Mutex::new(None);

fn log_init(path: &Path) {
    if let Ok(f) = std::fs::File::create(path) {
        *LOG.lock().unwrap() = Some(f);
    }
}

fn log_line(msg: &str) {
    println!("{msg}");
    if let Some(f) = LOG.lock().unwrap().as_mut() {
        let _ = writeln!(f, "{msg}");
        let _ = f.flush();
    }
}

macro_rules! logf {
    ($($a:tt)*) => { log_line(&format!($($a)*)) };
}

// ---------- オプション ----------

struct Opts {
    input: Option<PathBuf>,
    interval: f64,
    scene_threshold: f64,
    face_threshold: f32,
    device: String,
    out: Option<PathBuf>,
    width: u32,
    max_frames: usize,
    no_face: bool,
    keep_frames: bool,
    no_pause: bool,
    bare_single_arg: bool,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            input: None,
            interval: 2.0,
            scene_threshold: 0.35,
            face_threshold: 0.5,
            device: "auto".into(),
            out: None,
            width: 640,
            max_frames: 0,
            no_face: false,
            keep_frames: false,
            no_pause: false,
            bare_single_arg: false,
        }
    }
}

fn usage() -> String {
    format!(
        "ts-npu-detect v{VERSION} — 録画TSの顔・場面検出 (試作)\n\
         \n\
         使い方:\n\
         \x20 ts-npu-detect.exe <録画TSファイル>          (ドラッグ&ドロップでも可)\n\
         \x20 ts-npu-detect.exe <画像フォルダ|画像ファイル>  (ffmpeg無しでも可)\n\
         \x20 ts-npu-detect.exe devices                  (OpenVINOデバイス確認)\n\
         \n\
         オプション:\n\
         \x20 --interval <秒>        フレーム抽出間隔 (既定 2)\n\
         \x20 --scene-threshold <値> 場面転換しきい値 0-1 (既定 0.35、小さいほど敏感)\n\
         \x20 --face-threshold <値>  顔検出信頼度しきい値 (既定 0.5)\n\
         \x20 --device auto|NPU|GPU|CPU (既定 auto = NPU→GPU→CPU)\n\
         \x20 --out <フォルダ>       出力先 (既定 <入力名>_detect)\n\
         \x20 --width <px>           抽出フレーム幅 (既定 640)\n\
         \x20 --max-frames <数>      最大フレーム数 (既定 無制限)\n\
         \x20 --no-face              顔検出をしない (場面転換のみ)\n\
         \x20 --keep-frames          抽出フレームを出力フォルダに残す\n\
         \x20 --no-pause             終了時にEnter待ちしない\n"
    )
}

fn parse_args(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts::default();
    o.bare_single_arg = args.len() == 1 && !args[0].starts_with('-');
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let mut next = |name: &str| -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("{name} の値がありません"))
        };
        match a.as_str() {
            "--interval" => o.interval = next(a)?.parse().map_err(|_| "interval が数値でない")?,
            "--scene-threshold" => {
                o.scene_threshold = next(a)?.parse().map_err(|_| "scene-threshold が数値でない")?
            }
            "--face-threshold" => {
                o.face_threshold = next(a)?.parse().map_err(|_| "face-threshold が数値でない")?
            }
            "--device" => o.device = next(a)?,
            "--out" => o.out = Some(PathBuf::from(next(a)?)),
            "--width" => o.width = next(a)?.parse().map_err(|_| "width が数値でない")?,
            "--max-frames" => {
                o.max_frames = next(a)?.parse().map_err(|_| "max-frames が数値でない")?
            }
            "--no-face" => o.no_face = true,
            "--keep-frames" => o.keep_frames = true,
            "--no-pause" => o.no_pause = true,
            "--help" | "-h" => return Err(usage()),
            "--version" => return Err(format!("ts-npu-detect v{VERSION}")),
            s if s.starts_with('-') => return Err(format!("不明なオプション: {s}\n{}", usage())),
            s => {
                if o.input.is_some() {
                    return Err("入力は1つだけ指定してください".into());
                }
                o.input = Some(PathBuf::from(s));
            }
        }
        i += 1;
    }
    if o.interval <= 0.0 {
        return Err("--interval は正の数にしてください".into());
    }
    Ok(o)
}

// ---------- 結果データ ----------

#[derive(Serialize, Clone)]
struct Face {
    confidence: f32,
    x_min: f32,
    y_min: f32,
    x_max: f32,
    y_max: f32,
}

#[derive(Serialize)]
struct FrameResult {
    index: usize,
    time_sec: f64,
    timestamp: String,
    scene_change: bool,
    scene_score: f64,
    faces: Vec<Face>,
    thumbnail: Option<String>,
}

#[derive(Serialize)]
struct Report {
    tool: String,
    version: String,
    input: String,
    interval_sec: f64,
    scene_threshold: f64,
    face_threshold: f32,
    face_device: Option<String>,
    frames: Vec<FrameResult>,
}

fn fmt_ts(sec: f64) -> String {
    let s = sec.round() as u64;
    format!("{:02}:{:02}:{:02}", s / 3600, (s % 3600) / 60, s % 60)
}

// ---------- フレーム取得 ----------

fn find_ffmpeg() -> Option<PathBuf> {
    let exe_name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join(exe_name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    // PATH 探索
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            let p = dir.join(exe_name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

fn extract_frames(
    ffmpeg: &Path,
    input: &Path,
    dir: &Path,
    interval: f64,
    width: u32,
    max_frames: usize,
) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("フレーム用フォルダ作成失敗: {e}"))?;
    let fps = 1.0 / interval;
    let vf = format!("fps={fps:.6},scale='min({width},iw)':-2");
    let pattern = dir.join("frame_%06d.jpg");
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(input)
        .args(["-vf", &vf, "-q:v", "3"]);
    if max_frames > 0 {
        cmd.args(["-frames:v", &max_frames.to_string()]);
    }
    cmd.arg(&pattern);
    logf!("ffmpeg でフレーム抽出中... ({} 秒間隔)", interval);
    let out = cmd
        .output()
        .map_err(|e| format!("ffmpeg 起動失敗: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg 失敗 ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let mut frames: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().map(|x| x == "jpg").unwrap_or(false))
        .collect();
    frames.sort();
    Ok(frames)
}

fn is_image(p: &Path) -> bool {
    p.extension()
        .map(|e| {
            let e = e.to_string_lossy().to_lowercase();
            e == "jpg" || e == "jpeg" || e == "png"
        })
        .unwrap_or(false)
}

fn collect_input_frames(
    input: &Path,
    work_dir: &Path,
    opts: &Opts,
) -> Result<Vec<PathBuf>, String> {
    if input.is_dir() {
        let mut v: Vec<PathBuf> = std::fs::read_dir(input)
            .map_err(|e| e.to_string())?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| is_image(p))
            .collect();
        v.sort();
        if v.is_empty() {
            return Err("フォルダに jpg/png がありません".into());
        }
        logf!("画像フォルダ入力: {} 枚", v.len());
        return Ok(v);
    }
    if is_image(input) {
        return Ok(vec![input.to_path_buf()]);
    }
    // 動画 (TS等) は ffmpeg が必要
    let ffmpeg = find_ffmpeg().ok_or_else(|| {
        "ffmpeg が見つかりません。ffmpeg.exe を exe と同じフォルダに置くか、PATH に入れてください。\n\
         (入手先: https://www.gyan.dev/ffmpeg/builds/ の release essentials 等)\n\
         画像フォルダを入力すれば ffmpeg 無しでも試せます。"
            .to_string()
    })?;
    logf!("ffmpeg: {}", ffmpeg.display());
    extract_frames(&ffmpeg, input, work_dir, opts.interval, opts.width, opts.max_frames)
}

// ---------- 場面転換検出 ----------

/// 64x36 グレースケールの32binヒストグラム (正規化済み)
fn histogram(img: &image::RgbImage) -> [f64; 32] {
    let small = image::imageops::resize(img, 64, 36, image::imageops::FilterType::Triangle);
    let mut hist = [0f64; 32];
    for p in small.pixels() {
        let g = (0.299 * p[0] as f64 + 0.587 * p[1] as f64 + 0.114 * p[2] as f64) as usize;
        hist[(g / 8).min(31)] += 1.0;
    }
    let n = (64 * 36) as f64;
    for h in hist.iter_mut() {
        *h /= n;
    }
    hist
}

/// 0=同一, 1=全く違う
fn scene_score(a: &[f64; 32], b: &[f64; 32]) -> f64 {
    let inter: f64 = a.iter().zip(b.iter()).map(|(x, y)| x.min(*y)).sum();
    (1.0 - inter).clamp(0.0, 1.0)
}

// ---------- 顔検出 (OpenVINO) ----------

struct FaceDetector {
    model: ov::CompiledModel,
    pub device: String,
}

fn model_path() -> Option<PathBuf> {
    let mut cands = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            cands.push(dir.join("models").join(MODEL_XML));
            cands.push(dir.join(MODEL_XML));
        }
    }
    cands.push(PathBuf::from("models").join(MODEL_XML));
    cands.into_iter().find(|p| p.is_file())
}

impl FaceDetector {
    fn new(device_pref: &str) -> Result<Self, String> {
        let path = model_path()
            .ok_or_else(|| format!("顔検出モデル {MODEL_XML} が models フォルダにありません"))?;
        let core = ov::Core::new()?;
        let devices = core.available_devices().unwrap_or_default();
        logf!("OpenVINO 利用可能デバイス: {}", devices.join(", "));
        let order: Vec<&str> = if device_pref.eq_ignore_ascii_case("auto") {
            vec!["NPU", "GPU", "CPU"]
        } else {
            vec![match device_pref.to_uppercase().as_str() {
                "NPU" => "NPU",
                "GPU" => "GPU",
                "CPU" => "CPU",
                _ => return Err(format!("--device は auto|NPU|GPU|CPU です: {device_pref}")),
            }]
        };
        let mut last_err = String::new();
        for dev in order {
            if !devices.iter().any(|d| d == dev || d.starts_with(&format!("{dev}."))) {
                logf!("デバイス {dev} は見えていません。次を試します");
                continue;
            }
            match core.compile(&path, dev, &[vec![1, 3, 300, 300]]) {
                Ok(model) => {
                    logf!("顔検出モデルを {dev} で compile しました");
                    return Ok(Self {
                        model,
                        device: dev.to_string(),
                    });
                }
                Err(e) => {
                    logf!("{dev} で compile 失敗、フォールバックします: {e}");
                    last_err = e;
                }
            }
        }
        Err(format!("顔検出モデルをどのデバイスでも compile できませんでした: {last_err}"))
    }

    fn detect(&self, img: &image::RgbImage, threshold: f32) -> Result<Vec<Face>, String> {
        let resized =
            image::imageops::resize(img, 300, 300, image::imageops::FilterType::Triangle);
        // NCHW, BGR, 0-255 (前処理の scale/add はモデル内蔵)
        let mut data = vec![0f32; 3 * 300 * 300];
        for (x, y, p) in resized.enumerate_pixels() {
            let idx = (y as usize) * 300 + x as usize;
            data[idx] = p[2] as f32; // B
            data[300 * 300 + idx] = p[1] as f32; // G
            data[2 * 300 * 300 + idx] = p[0] as f32; // R
        }
        let out = self.model.run(&[ov::Input::F32 {
            shape: vec![1, 3, 300, 300],
            data: &data,
        }])?;
        Ok(parse_detections(&out, threshold))
    }
}

/// 出力 [1,1,N,7] = [image_id, label, conf, x_min, y_min, x_max, y_max] (座標は0-1)
fn parse_detections(out: &[f32], threshold: f32) -> Vec<Face> {
    let mut faces = Vec::new();
    for det in out.chunks_exact(7) {
        let conf = det[2];
        if conf < threshold || det[0] < 0.0 {
            continue;
        }
        faces.push(Face {
            confidence: conf,
            x_min: det[3].clamp(0.0, 1.0),
            y_min: det[4].clamp(0.0, 1.0),
            x_max: det[5].clamp(0.0, 1.0),
            y_max: det[6].clamp(0.0, 1.0),
        });
    }
    faces
}

// ---------- サムネイル ----------

fn draw_faces(img: &image::RgbImage, faces: &[Face]) -> image::RgbImage {
    let mut out = img.clone();
    let (w, h) = (out.width() as f32, out.height() as f32);
    for f in faces {
        let x0 = (f.x_min * w) as i32;
        let y0 = (f.y_min * h) as i32;
        let x1 = (f.x_max * w) as i32;
        let y1 = (f.y_max * h) as i32;
        for t in 0..3 {
            for x in x0..=x1 {
                for y in [y0 + t, y1 - t] {
                    if x >= 0 && y >= 0 && (x as u32) < out.width() && (y as u32) < out.height() {
                        out.put_pixel(x as u32, y as u32, image::Rgb([255, 64, 64]));
                    }
                }
            }
            for y in y0..=y1 {
                for x in [x0 + t, x1 - t] {
                    if x >= 0 && y >= 0 && (x as u32) < out.width() && (y as u32) < out.height() {
                        out.put_pixel(x as u32, y as u32, image::Rgb([255, 64, 64]));
                    }
                }
            }
        }
    }
    out
}

fn save_thumbnail(
    img: &image::RgbImage,
    faces: &[Face],
    path: &Path,
) -> Result<(), String> {
    let drawn = if faces.is_empty() {
        img.clone()
    } else {
        draw_faces(img, faces)
    };
    let thumb = if drawn.width() > 320 {
        let h = (drawn.height() as f64 * 320.0 / drawn.width() as f64).round() as u32;
        image::imageops::resize(&drawn, 320, h.max(1), image::imageops::FilterType::Triangle)
    } else {
        drawn
    };
    thumb
        .save_with_format(path, image::ImageFormat::Jpeg)
        .map_err(|e| format!("サムネイル保存失敗: {e}"))
}

// ---------- HTML出力 ----------

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn write_html(report: &Report, path: &Path) -> Result<(), String> {
    let scenes = report.frames.iter().filter(|f| f.scene_change).count();
    let face_frames = report.frames.iter().filter(|f| !f.faces.is_empty()).count();
    let mut cards = String::new();
    for f in &report.frames {
        if !f.scene_change && f.faces.is_empty() {
            continue;
        }
        let kind = match (f.scene_change, !f.faces.is_empty()) {
            (true, true) => "scene face",
            (true, false) => "scene",
            _ => "face",
        };
        let label = match (f.scene_change, f.faces.len()) {
            (true, 0) => "場面転換".to_string(),
            (true, n) => format!("場面転換 / 顔{n}件"),
            (false, n) => format!("顔{n}件"),
        };
        let img = match &f.thumbnail {
            Some(t) => format!("<img src=\"{}\" loading=\"lazy\">", html_escape(t)),
            None => String::new(),
        };
        cards.push_str(&format!(
            "<div class=\"card {kind}\">{img}<div class=\"ts\">{}</div><div class=\"lb\">{}</div></div>\n",
            f.timestamp,
            html_escape(&label)
        ));
    }
    let device = report.face_device.as_deref().unwrap_or("(顔検出なし)");
    let html = format!(
        "<!DOCTYPE html>\n<html lang=\"ja\"><head><meta charset=\"utf-8\">\n\
         <title>顔・場面検出結果</title>\n<style>\n\
         body{{font-family:sans-serif;background:#111;color:#eee;margin:16px}}\n\
         .bar button{{margin-right:8px;padding:6px 14px;font-size:15px;cursor:pointer}}\n\
         .grid{{display:flex;flex-wrap:wrap;gap:10px;margin-top:12px}}\n\
         .card{{width:320px;background:#222;border-radius:8px;overflow:hidden}}\n\
         .card img{{width:100%;display:block}}\n\
         .ts{{font-size:20px;font-weight:bold;padding:6px 10px 0}}\n\
         .lb{{padding:2px 10px 8px;color:#9cf}}\n</style></head><body>\n\
         <h2>{input}</h2>\n\
         <p>抽出間隔 {interval}秒 / フレーム {total}枚 / 場面転換 {scenes}件 / 顔あり {face_frames}枚 / 顔検出デバイス: {device}</p>\n\
         <div class=\"bar\">\n\
         <button onclick=\"flt('all')\">全部</button>\n\
         <button onclick=\"flt('scene')\">場面転換のみ</button>\n\
         <button onclick=\"flt('face')\">顔ありのみ</button></div>\n\
         <div class=\"grid\">\n{cards}</div>\n\
         <script>function flt(k){{document.querySelectorAll('.card').forEach(c=>{{\
         c.style.display=(k==='all'||c.classList.contains(k))?'':'none'}})}}</script>\n\
         </body></html>\n",
        input = html_escape(&report.input),
        interval = report.interval_sec,
        total = report.frames.len(),
    );
    std::fs::write(path, html).map_err(|e| format!("HTML書き込み失敗: {e}"))
}

// ---------- メイン処理 ----------

fn run(opts: &Opts) -> Result<PathBuf, String> {
    let input = opts.input.clone().ok_or_else(usage)?;
    if !input.exists() {
        return Err(format!("入力が見つかりません: {}", input.display()));
    }
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "input".into());
    let out_dir = opts.out.clone().unwrap_or_else(|| {
        input
            .parent()
            .map(|p| p.join(format!("{stem}_detect")))
            .unwrap_or_else(|| PathBuf::from(format!("{stem}_detect")))
    });
    std::fs::create_dir_all(out_dir.join("thumbs"))
        .map_err(|e| format!("出力フォルダ作成失敗: {e}"))?;
    log_init(&out_dir.join("detect.log"));
    logf!("ts-npu-detect v{VERSION}");
    logf!("入力: {}", input.display());
    logf!("出力: {}", out_dir.display());

    let work_dir = if opts.keep_frames {
        out_dir.join("frames")
    } else {
        std::env::temp_dir().join(format!("ts-npu-detect-{}", std::process::id()))
    };
    let frame_paths = collect_input_frames(&input, &work_dir, opts)?;
    if frame_paths.is_empty() {
        return Err("フレームを1枚も抽出できませんでした (TSが壊れている/映像なし?)".into());
    }
    logf!("フレーム {} 枚を解析します", frame_paths.len());

    // 顔検出器 (失敗したら場面転換のみで続行)
    let detector = if opts.no_face {
        logf!("--no-face 指定のため顔検出はしません");
        None
    } else {
        match FaceDetector::new(&opts.device) {
            Ok(d) => Some(d),
            Err(e) => {
                logf!("警告: 顔検出を使えません。場面転換のみで続けます。理由: {e}");
                None
            }
        }
    };
    let face_device = detector.as_ref().map(|d| d.device.clone());

    let started = Instant::now();
    let mut results: Vec<FrameResult> = Vec::new();
    let mut prev_hist: Option<[f64; 32]> = None;
    let mut face_time = std::time::Duration::ZERO;
    for (i, fp) in frame_paths.iter().enumerate() {
        let img = match image::open(fp) {
            Ok(im) => im.to_rgb8(),
            Err(e) => {
                logf!("警告: フレーム読み込み失敗 {}: {e}", fp.display());
                continue;
            }
        };
        let hist = histogram(&img);
        let (score, scene) = match &prev_hist {
            None => (1.0, true),
            Some(prev) => {
                let s = scene_score(prev, &hist);
                (s, s >= opts.scene_threshold)
            }
        };
        prev_hist = Some(hist);

        let mut faces = Vec::new();
        if let Some(det) = &detector {
            let t = Instant::now();
            match det.detect(&img, opts.face_threshold) {
                Ok(f) => faces = f,
                Err(e) => logf!("警告: 顔検出失敗 (frame {i}): {e}"),
            }
            face_time += t.elapsed();
        }

        let time_sec = i as f64 * opts.interval;
        let thumbnail = if scene || !faces.is_empty() {
            let name = format!("thumbs/{:06}.jpg", i);
            match save_thumbnail(&img, &faces, &out_dir.join(&name)) {
                Ok(()) => Some(name),
                Err(e) => {
                    logf!("警告: {e}");
                    None
                }
            }
        } else {
            None
        };
        if scene || !faces.is_empty() {
            logf!(
                "{} scene={} (score {:.2}) faces={}",
                fmt_ts(time_sec),
                scene,
                score,
                faces.len()
            );
        }
        results.push(FrameResult {
            index: i,
            time_sec,
            timestamp: fmt_ts(time_sec),
            scene_change: scene,
            scene_score: (score * 1000.0).round() / 1000.0,
            faces,
            thumbnail,
        });
        if (i + 1) % 100 == 0 {
            logf!("... {}/{} 枚", i + 1, frame_paths.len());
        }
    }

    let report = Report {
        tool: "ts-npu-detect".into(),
        version: VERSION.into(),
        input: input.display().to_string(),
        interval_sec: opts.interval,
        scene_threshold: opts.scene_threshold,
        face_threshold: opts.face_threshold,
        face_device: face_device.clone(),
        frames: results,
    };
    let json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    std::fs::write(out_dir.join("result.json"), json)
        .map_err(|e| format!("JSON書き込み失敗: {e}"))?;
    write_html(&report, &out_dir.join("index.html"))?;

    if !opts.keep_frames && work_dir.starts_with(std::env::temp_dir()) {
        let _ = std::fs::remove_dir_all(&work_dir);
    }

    let scenes = report.frames.iter().filter(|f| f.scene_change).count();
    let face_frames = report.frames.iter().filter(|f| !f.faces.is_empty()).count();
    logf!(
        "完了: フレーム{}枚 / 場面転換{}件 / 顔あり{}枚 / 顔検出デバイス {} / 所要 {:.1}秒 (顔検出 {:.1}秒)",
        report.frames.len(),
        scenes,
        face_frames,
        face_device.as_deref().unwrap_or("(なし)"),
        started.elapsed().as_secs_f64(),
        face_time.as_secs_f64()
    );
    logf!("結果: {}", out_dir.join("index.html").display());
    Ok(out_dir)
}

fn cmd_devices() -> Result<(), String> {
    let core = ov::Core::new()?;
    let devices = core.available_devices()?;
    println!("OpenVINO 利用可能デバイス: {}", devices.join(", "));
    if devices.iter().any(|d| d == "NPU" || d.starts_with("NPU.")) {
        println!("NPU が見えています。顔検出は NPU で実行されます。");
    } else {
        println!("NPU が見えていません。GPU/CPU にフォールバックします。");
        println!("(Intel NPU ドライバーと、exe と同じフォルダの OpenVINO DLL 一式を確認してください)");
    }
    Ok(())
}

fn pause() {
    println!("Enterキーで終了します");
    let mut s = String::new();
    let _ = std::io::stdin().read_line(&mut s);
}

fn main() {
    // OpenVINO のテレメトリ送信を無効化 (ローカル処理のみ)
    std::env::set_var("OPENVINO_TELEMETRY_OPTOUT", "1");
    let args: Vec<String> = std::env::args().skip(1).collect();

    if args.first().map(|s| s.as_str()) == Some("devices") {
        match cmd_devices() {
            Ok(()) => {}
            Err(e) => {
                eprintln!("エラー: {e}");
                std::process::exit(1);
            }
        }
        return;
    }
    if args.is_empty() {
        println!("{}", usage());
        println!("TSファイルをこの exe にドラッグ&ドロップしてください。");
        pause();
        return;
    }

    let opts = match parse_args(&args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let should_pause = opts.bare_single_arg && !opts.no_pause;
    match run(&opts) {
        Ok(_) => {
            if should_pause {
                pause();
            }
        }
        Err(e) => {
            log_line(&format!("エラー: {e}"));
            if should_pause {
                pause();
            }
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_det() {
        let out = vec![
            0.0, 1.0, 0.99, 0.1, 0.2, 0.3, 0.4, // 顔
            0.0, 1.0, 0.30, 0.5, 0.5, 0.6, 0.6, // しきい値未満
            -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // padding
        ];
        let faces = parse_detections(&out, 0.5);
        assert_eq!(faces.len(), 1);
        assert!((faces[0].confidence - 0.99).abs() < 1e-6);
    }

    #[test]
    fn scene() {
        let black = image::RgbImage::from_pixel(64, 36, image::Rgb([0, 0, 0]));
        let white = image::RgbImage::from_pixel(64, 36, image::Rgb([255, 255, 255]));
        assert!(scene_score(&histogram(&black), &histogram(&black)) < 0.01);
        assert!(scene_score(&histogram(&black), &histogram(&white)) > 0.9);
    }

    #[test]
    fn ts_fmt() {
        assert_eq!(fmt_ts(0.0), "00:00:00");
        assert_eq!(fmt_ts(3725.0), "01:02:05");
    }
}
