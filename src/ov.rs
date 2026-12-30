//! OpenVINO C API への最小 FFI（動的ロード）。
//!
//! NPU 経路: OpenVINO のデバイス名 "NPU" で compile_model する。
//! Intel AI Boost NPU は OpenVINO の NPU プラグイン経由でのみ使える
//! （DirectML は通常 GPU に行くため使わない）。
//! ライブラリは実行時に探すので、exe 単体でも起動して案内を出せる。

use std::ffi::{c_char, c_void, CString};
use std::path::PathBuf;
use std::sync::OnceLock;

type Status = i32;
const OK: Status = 0;
// ov_element_type_e (ov_common.h): F32=4, I64=10
const ELEM_F32: u32 = 4;
const ELEM_I64: u32 = 10; // ov_common.h: UNDEFINED=0,BOOLEAN=1,BF16=2,F16=3,F32=4,F64=5,I4=6,I8=7,I16=8,I32=9,I64=10

#[repr(C)]
struct OvAvailableDevices {
    devices: *mut *mut c_char,
    size: usize,
}

#[repr(C)]
struct OvShape {
    rank: i64,
    dims: *mut i64,
}

#[repr(C)]
struct OvDimension {
    min: i64,
    max: i64,
}

#[repr(C)]
struct OvRank {
    min: i64,
    max: i64,
}

#[repr(C)]
struct OvPartialShape {
    rank: OvRank,
    dims: *mut OvDimension,
}

struct Api {
    core_create: unsafe extern "C" fn(*mut *mut c_void) -> Status,
    core_free: unsafe extern "C" fn(*mut c_void),
    get_available_devices: unsafe extern "C" fn(*const c_void, *mut OvAvailableDevices) -> Status,
    available_devices_free: unsafe extern "C" fn(*mut OvAvailableDevices),
    read_model:
        unsafe extern "C" fn(*const c_void, *const c_char, *const c_char, *mut *mut c_void) -> Status,
    model_free: unsafe extern "C" fn(*mut c_void),
    model_reshape_by_port_indexes: unsafe extern "C" fn(
        *const c_void,
        *const usize,
        *const OvPartialShape,
        usize,
    ) -> Status,
    partial_shape_create_static:
        unsafe extern "C" fn(i64, *const i64, *mut OvPartialShape) -> Status,
    partial_shape_free: unsafe extern "C" fn(*mut OvPartialShape),
    compile_model: unsafe extern "C" fn(
        *const c_void,
        *const c_void,
        *const c_char,
        usize,
        *mut *mut c_void,
        ...
    ) -> Status,
    compiled_model_free: unsafe extern "C" fn(*mut c_void),
    create_infer_request:
        unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> Status,
    infer_request_free: unsafe extern "C" fn(*mut c_void),
    infer: unsafe extern "C" fn(*mut c_void) -> Status,
    set_input_tensor_by_index:
        unsafe extern "C" fn(*mut c_void, usize, *const c_void) -> Status,
    get_output_tensor_by_index:
        unsafe extern "C" fn(*const c_void, usize, *mut *mut c_void) -> Status,
    tensor_create: unsafe extern "C" fn(u32, OvShape, *mut *mut c_void) -> Status,
    tensor_free: unsafe extern "C" fn(*mut c_void),
    tensor_data: unsafe extern "C" fn(*const c_void, *mut *mut c_void) -> Status,
    tensor_get_shape: unsafe extern "C" fn(*const c_void, *mut OvShape) -> Status,
    shape_free: unsafe extern "C" fn(*mut OvShape) -> Status,
    get_last_err_msg: unsafe extern "C" fn() -> *const c_char,
}

static API: OnceLock<Result<&'static Api, String>> = OnceLock::new();

fn library_candidates() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("OPENVINO_C_LIB") {
        v.push(PathBuf::from(p));
    }
    let lib_name = if cfg!(windows) {
        "openvino_c.dll"
    } else {
        "libopenvino_c.so"
    };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            v.push(dir.join(lib_name));
            v.push(dir.join("runtime").join(lib_name));
        }
    }
    v.push(PathBuf::from(lib_name));
    v
}

fn api() -> Result<&'static Api, String> {
    API.get_or_init(|| {
        let mut last_err = String::new();
        for cand in library_candidates() {
            match unsafe { libloading::Library::new(&cand) } {
                Ok(lib) => {
                    let lib: &'static libloading::Library = Box::leak(Box::new(lib));
                    macro_rules! sym {
                        ($name:literal) => {
                            unsafe {
                                *lib.get($name.as_bytes())
                                    .map_err(|e| format!("{}: {e}", $name))?
                            }
                        };
                    }
                    let api = Api {
                        core_create: sym!("ov_core_create"),
                        core_free: sym!("ov_core_free"),
                        get_available_devices: sym!("ov_core_get_available_devices"),
                        available_devices_free: sym!("ov_available_devices_free"),
                        read_model: sym!("ov_core_read_model"),
                        model_free: sym!("ov_model_free"),
                        model_reshape_by_port_indexes: sym!("ov_model_reshape_by_port_indexes"),
                        partial_shape_create_static: sym!("ov_partial_shape_create_static"),
                        partial_shape_free: sym!("ov_partial_shape_free"),
                        compile_model: sym!("ov_core_compile_model"),
                        compiled_model_free: sym!("ov_compiled_model_free"),
                        create_infer_request: sym!("ov_compiled_model_create_infer_request"),
                        infer_request_free: sym!("ov_infer_request_free"),
                        infer: sym!("ov_infer_request_infer"),
                        set_input_tensor_by_index: sym!("ov_infer_request_set_input_tensor_by_index"),
                        get_output_tensor_by_index: sym!("ov_infer_request_get_output_tensor_by_index"),
                        tensor_create: sym!("ov_tensor_create"),
                        tensor_free: sym!("ov_tensor_free"),
                        tensor_data: sym!("ov_tensor_data"),
                        tensor_get_shape: sym!("ov_tensor_get_shape"),
                        shape_free: sym!("ov_shape_free"),
                        get_last_err_msg: sym!("ov_get_last_err_msg"),
                    };
                    return Ok(Box::leak(Box::new(api)) as &'static Api);
                }
                Err(e) => last_err = format!("{}: {e}", cand.display()),
            }
        }
        Err(format!(
            "OpenVINO ランタイム (openvino_c.dll) が見つかりません。exe と同じフォルダに DLL 一式を置くか、OPENVINO_C_LIB で指定してください。({last_err})"
        ))
    })
    .clone()
}

fn check(status: Status, what: &str) -> Result<(), String> {
    if status == OK {
        return Ok(());
    }
    let msg = api()
        .ok()
        .and_then(|a| unsafe {
            let p = (a.get_last_err_msg)();
            if p.is_null() {
                None
            } else {
                Some(std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned())
            }
        })
        .unwrap_or_default();
    Err(format!("{what} 失敗 (status {status}): {msg}"))
}

pub struct Core {
    ptr: *mut c_void,
}

impl Core {
    pub fn new() -> Result<Self, String> {
        let a = api()?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe { (a.core_create)(&mut ptr) }, "ov_core_create")?;
        Ok(Self { ptr })
    }

    pub fn available_devices(&self) -> Result<Vec<String>, String> {
        let a = api()?;
        let mut devs = OvAvailableDevices {
            devices: std::ptr::null_mut(),
            size: 0,
        };
        check(
            unsafe { (a.get_available_devices)(self.ptr, &mut devs) },
            "ov_core_get_available_devices",
        )?;
        let mut out = Vec::new();
        for i in 0..devs.size {
            let p = unsafe { *devs.devices.add(i) };
            if !p.is_null() {
                out.push(unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned());
            }
        }
        unsafe { (a.available_devices_free)(&mut devs) };
        Ok(out)
    }

    /// ONNX モデルを読み、入力を静的形状に reshape して指定デバイスへ compile する。
    /// NPU は静的形状が前提のため、入力形状は呼び出し側で固定する。
    pub fn compile(
        &self,
        model_path: &std::path::Path,
        device: &str,
        input_shapes: &[Vec<i64>],
    ) -> Result<CompiledModel, String> {
        let a = api()?;
        let cpath = CString::new(model_path.to_string_lossy().as_bytes())
            .map_err(|_| "モデルパスに NUL が含まれています".to_string())?;
        let mut model: *mut c_void = std::ptr::null_mut();
        check(
            unsafe { (a.read_model)(self.ptr, cpath.as_ptr(), std::ptr::null(), &mut model) },
            &format!("モデル読み込み {}", model_path.display()),
        )?;

        // 入力を静的形状へ reshape（NPU 必須、CPU でも無害）
        let mut partials: Vec<OvPartialShape> = Vec::new();
        let mut indexes: Vec<usize> = Vec::new();
        let mut reshape_err: Option<String> = None;
        for (i, shape) in input_shapes.iter().enumerate() {
            let mut ps = OvPartialShape {
                rank: OvRank { min: 0, max: 0 },
                dims: std::ptr::null_mut(),
            };
            let st = unsafe {
                (a.partial_shape_create_static)(shape.len() as i64, shape.as_ptr(), &mut ps)
            };
            if st != OK {
                reshape_err = Some(format!("partial shape 作成失敗 (status {st})"));
                break;
            }
            partials.push(ps);
            indexes.push(i);
        }
        if reshape_err.is_none() && !partials.is_empty() {
            let st = unsafe {
                (a.model_reshape_by_port_indexes)(
                    model,
                    indexes.as_ptr(),
                    partials.as_ptr(),
                    partials.len(),
                )
            };
            if st != OK {
                reshape_err = Some(format!("reshape 失敗 (status {st})"));
            }
        }
        for ps in partials.iter_mut() {
            unsafe { (a.partial_shape_free)(ps) };
        }
        if let Some(e) = reshape_err {
            unsafe { (a.model_free)(model) };
            return Err(e);
        }

        let cache_dir = std::env::temp_dir().join("ts-npu-detect-ov-cache");
        let _ = std::fs::create_dir_all(&cache_dir);
        let cdevice = CString::new(device).unwrap();
        let ckey = CString::new("CACHE_DIR").unwrap();
        let cval = CString::new(cache_dir.to_string_lossy().as_bytes()).unwrap();
        let mut compiled: *mut c_void = std::ptr::null_mut();
        let st = unsafe {
            (a.compile_model)(
                self.ptr,
                model,
                cdevice.as_ptr(),
                2usize,
                &mut compiled,
                ckey.as_ptr(),
                cval.as_ptr(),
            )
        };
        unsafe { (a.model_free)(model) };
        check(st, &format!("compile_model ({device})"))?;

        let mut request: *mut c_void = std::ptr::null_mut();
        let st = unsafe { (a.create_infer_request)(compiled, &mut request) };
        if st != OK {
            unsafe { (a.compiled_model_free)(compiled) };
            return Err(format!("infer request 作成失敗 (status {st})"));
        }
        Ok(CompiledModel {
            compiled,
            request,
            device: device.to_string(),
        })
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        if let Ok(a) = api() {
            unsafe { (a.core_free)(self.ptr) };
        }
    }
}

pub struct CompiledModel {
    compiled: *mut c_void,
    request: *mut c_void,
    pub device: String,
}

/// 推論入力テンソル（f32 または i64）
pub enum Input<'a> {
    F32 { shape: Vec<i64>, data: &'a [f32] },
    I64 { shape: Vec<i64>, data: &'a [i64] },
}

impl CompiledModel {
    /// 推論を実行し、先頭出力テンソルを f32 列で返す。
    pub fn run(&self, inputs: &[Input]) -> Result<Vec<f32>, String> {
        let a = api()?;
        let mut tensors: Vec<*mut c_void> = Vec::new();
        let result = (|| -> Result<Vec<f32>, String> {
            for (i, input) in inputs.iter().enumerate() {
                let (elem, shape_dims, byte_len, src): (u32, &Vec<i64>, usize, *const c_void) =
                    match input {
                        Input::F32 { shape, data } => (
                            ELEM_F32,
                            shape,
                            data.len() * 4,
                            data.as_ptr() as *const c_void,
                        ),
                        Input::I64 { shape, data } => (
                            ELEM_I64,
                            shape,
                            data.len() * 8,
                            data.as_ptr() as *const c_void,
                        ),
                    };
                let mut dims = shape_dims.clone();
                let shape = OvShape {
                    rank: dims.len() as i64,
                    dims: dims.as_mut_ptr(),
                };
                let mut tensor: *mut c_void = std::ptr::null_mut();
                check(
                    unsafe { (a.tensor_create)(elem, shape, &mut tensor) },
                    "ov_tensor_create",
                )?;
                tensors.push(tensor);
                let mut data_ptr: *mut c_void = std::ptr::null_mut();
                check(
                    unsafe { (a.tensor_data)(tensor, &mut data_ptr) },
                    "ov_tensor_data",
                )?;
                unsafe { std::ptr::copy_nonoverlapping(src, data_ptr, byte_len) };
                check(
                    unsafe { (a.set_input_tensor_by_index)(self.request, i, tensor) },
                    "set_input_tensor",
                )?;
            }
            check(unsafe { (a.infer)(self.request) }, "infer")?;
            let mut out_tensor: *mut c_void = std::ptr::null_mut();
            check(
                unsafe { (a.get_output_tensor_by_index)(self.request, 0, &mut out_tensor) },
                "get_output_tensor",
            )?;
            tensors.push(out_tensor);
            let mut shape = OvShape {
                rank: 0,
                dims: std::ptr::null_mut(),
            };
            check(
                unsafe { (a.tensor_get_shape)(out_tensor, &mut shape) },
                "ov_tensor_get_shape",
            )?;
            let count: i64 = if shape.rank <= 0 {
                1
            } else {
                (0..shape.rank).map(|i| unsafe { *shape.dims.add(i as usize) }).product()
            };
            unsafe { (a.shape_free)(&mut shape) };
            let mut data_ptr: *mut c_void = std::ptr::null_mut();
            check(
                unsafe { (a.tensor_data)(out_tensor, &mut data_ptr) },
                "ov_tensor_data (output)",
            )?;
            let out = unsafe {
                std::slice::from_raw_parts(data_ptr as *const f32, count.max(0) as usize)
            }
            .to_vec();
            Ok(out)
        })();
        for t in tensors {
            unsafe { (a.tensor_free)(t) };
        }
        result
    }
}

impl Drop for CompiledModel {
    fn drop(&mut self) {
        if let Ok(a) = api() {
            unsafe {
                (a.infer_request_free)(self.request);
                (a.compiled_model_free)(self.compiled);
            }
        }
    }
}
