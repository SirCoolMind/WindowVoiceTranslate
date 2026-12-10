use std::io::{self, Write};
use std::mem::size_of;
use std::ptr::null_mut;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use windows::Win32::Media::Audio::{
    ActivateAudioInterfaceAsync, IActivateAudioInterfaceAsyncOperation,
    IActivateAudioInterfaceCompletionHandler, IActivateAudioInterfaceCompletionHandler_Impl,
    IAudioCaptureClient, IAudioClient, AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED,
    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_LOOPBACK,
    AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, AUDIOCLIENT_ACTIVATION_PARAMS,
    AUDIOCLIENT_ACTIVATION_PARAMS_0, AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
    AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS, PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
    VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, WAVEFORMATEX,
};
use windows::Win32::System::Com::{CoInitializeEx, CoUninitialize, COINIT_MULTITHREADED};
use windows_core::{implement, Error, Interface, Result, HRESULT, PROPVARIANT};

const WAVE_FORMAT_IEEE_FLOAT_TAG: u16 = 0x0003;
const VT_BLOB_TAG: u16 = 65;
const TARGET_SAMPLE_RATE: u32 = 16000;

#[repr(C)]
struct RawPropVariantBlob {
    vt: u16,
    w_reserved1: u16,
    w_reserved2: u16,
    w_reserved3: u16,
    cb_size: u32,
    p_blob_data: *mut u8,
}

#[derive(Clone)]
struct CompletionSignal {
    pair: Arc<(Mutex<bool>, Condvar)>,
}

impl CompletionSignal {
    fn new() -> Self {
        Self {
            pair: Arc::new((Mutex::new(false), Condvar::new())),
        }
    }

    fn notify(&self) {
        let (lock, cvar) = &*self.pair;
        if let Ok(mut done) = lock.lock() {
            *done = true;
            cvar.notify_all();
        }
    }

    fn wait_timeout(&self, timeout: Duration) -> bool {
        let (lock, cvar) = &*self.pair;
        let Ok(guard) = lock.lock() else {
            return false;
        };
        if *guard {
            return true;
        }
        let Ok((guard, _)) = cvar.wait_timeout(guard, timeout) else {
            return false;
        };
        *guard
    }
}

#[implement(IActivateAudioInterfaceCompletionHandler)]
struct ActivationHandler {
    signal: CompletionSignal,
}

impl IActivateAudioInterfaceCompletionHandler_Impl for ActivationHandler_Impl {
    fn ActivateCompleted(
        &self,
        _activateoperation: Option<&IActivateAudioInterfaceAsyncOperation>,
    ) -> Result<()> {
        self.signal.notify();
        Ok(())
    }
}

fn make_float_waveformat(sample_rate: u32, channels: u16) -> WAVEFORMATEX {
    let block_align = channels * 4;
    WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_IEEE_FLOAT_TAG,
        nChannels: channels,
        nSamplesPerSec: sample_rate,
        nAvgBytesPerSec: sample_rate * block_align as u32,
        nBlockAlign: block_align,
        wBitsPerSample: 32,
        cbSize: 0,
    }
}

fn activate_process_loopback(pid: u32) -> Result<IAudioClient> {
    assert_eq!(size_of::<RawPropVariantBlob>(), size_of::<PROPVARIANT>());

    let mut activation_params = AUDIOCLIENT_ACTIVATION_PARAMS {
        ActivationType: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
        Anonymous: AUDIOCLIENT_ACTIVATION_PARAMS_0 {
            ProcessLoopbackParams: AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS {
                TargetProcessId: pid,
                ProcessLoopbackMode: PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
            },
        },
    };

    let raw_pv = RawPropVariantBlob {
        vt: VT_BLOB_TAG,
        w_reserved1: 0,
        w_reserved2: 0,
        w_reserved3: 0,
        cb_size: size_of::<AUDIOCLIENT_ACTIVATION_PARAMS>() as u32,
        p_blob_data: (&mut activation_params as *mut AUDIOCLIENT_ACTIVATION_PARAMS) as *mut u8,
    };

    let signal = CompletionSignal::new();
    let handler: IActivateAudioInterfaceCompletionHandler = ActivationHandler {
        signal: signal.clone(),
    }
    .into();

    let pv_ptr = (&raw_pv as *const RawPropVariantBlob) as *const PROPVARIANT;
    let op = unsafe {
        ActivateAudioInterfaceAsync(
            VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
            &IAudioClient::IID,
            Some(pv_ptr),
            &handler,
        )?
    };

    if !signal.wait_timeout(Duration::from_secs(5)) {
        return Err(Error::new(
            HRESULT(-1),
            "Timed out waiting for ActivateAudioInterfaceAsync",
        ));
    }

    let mut activate_hr = HRESULT(0);
    let mut activated_unknown = None;
    unsafe {
        op.GetActivateResult(&mut activate_hr, &mut activated_unknown)?;
    }
    activate_hr.ok()?;

    let unknown = activated_unknown
        .ok_or_else(|| Error::new(HRESULT(-1), "Missing activated IAudioClient"))?;
    unknown.cast::<IAudioClient>()
}

fn run_capture(pid: u32) -> Result<()> {
    let audio_client = activate_process_loopback(pid)?;

    let flags = AUDCLNT_STREAMFLAGS_LOOPBACK
        | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
        | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;

    let mut sample_rate = TARGET_SAMPLE_RATE;
    let mut channels: u16 = 1;
    let wfx_16k = make_float_waveformat(TARGET_SAMPLE_RATE, 1);

    let init_16k = unsafe {
        audio_client.Initialize(
            AUDCLNT_SHAREMODE_SHARED,
            flags,
            2_000_000, // 200ms in 100ns units
            0,
            &wfx_16k,
            None,
        )
    };

    if init_16k.is_err() {
        sample_rate = 48000;
        channels = 2;
        let wfx_48k = make_float_waveformat(sample_rate, channels);
        unsafe {
            audio_client.Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                flags,
                2_000_000,
                0,
                &wfx_48k,
                None,
            )?;
        }
    }

    let capture_client: IAudioCaptureClient = unsafe { audio_client.GetService()? };
    unsafe {
        audio_client.Start()?;
    }

    let mut stdout = io::BufWriter::with_capacity(16384, io::stdout().lock());
    let mut resample_accum: Vec<f32> = Vec::with_capacity(4096);
    let ratio = sample_rate as f64 / TARGET_SAMPLE_RATE as f64;
    let mut out_bytes: Vec<u8> = Vec::with_capacity(8192);

    'capture: loop {
        let mut packet_frames = unsafe { capture_client.GetNextPacketSize().unwrap_or(0) };
        if packet_frames == 0 {
            thread::sleep(Duration::from_millis(8));
            continue;
        }

        while packet_frames > 0 {
            let mut data_ptr: *mut u8 = null_mut();
            let mut num_frames: u32 = 0;
            let mut buf_flags: u32 = 0;

            let hr = unsafe {
                capture_client.GetBuffer(
                    &mut data_ptr,
                    &mut num_frames,
                    &mut buf_flags,
                    None,
                    None,
                )
            };
            if hr.is_err() {
                break 'capture;
            }

            if num_frames > 0 {
                let is_silent = (buf_flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) != 0;
                if is_silent || data_ptr.is_null() {
                    let out_count = if sample_rate == TARGET_SAMPLE_RATE && channels == 1 {
                        num_frames as usize
                    } else {
                        ((num_frames as f64) / ratio).round() as usize
                    };
                    out_bytes.clear();
                    out_bytes.resize(out_count * 4, 0);
                    if stdout.write_all(&out_bytes).is_err() {
                        unsafe {
                            let _ = capture_client.ReleaseBuffer(num_frames);
                        }
                        break 'capture;
                    }
                } else {
                    let total_samples = num_frames as usize * channels as usize;
                    let slice =
                        unsafe { std::slice::from_raw_parts(data_ptr as *const f32, total_samples) };

                    if sample_rate == TARGET_SAMPLE_RATE && channels == 1 {
                        out_bytes.clear();
                        out_bytes.reserve(slice.len() * 4);
                        for &s in slice {
                            out_bytes.extend_from_slice(&s.to_le_bytes());
                        }
                        if stdout.write_all(&out_bytes).is_err() {
                            unsafe {
                                let _ = capture_client.ReleaseBuffer(num_frames);
                            }
                            break 'capture;
                        }
                    } else {
                        resample_accum.clear();
                        let ch = channels as usize;
                        for frame in slice.chunks_exact(ch) {
                            let mut sum = 0.0f32;
                            for &c in frame {
                                sum += c;
                            }
                            resample_accum.push(sum / ch as f32);
                        }

                        out_bytes.clear();
                        let out_len = ((resample_accum.len() as f64) / ratio).floor() as usize;
                        out_bytes.reserve(out_len * 4);
                        for i in 0..out_len {
                            let src_pos = i as f64 * ratio;
                            let idx = src_pos.floor() as usize;
                            let frac = (src_pos - idx as f64) as f32;
                            let s0 = resample_accum[idx];
                            let s1 = *resample_accum.get(idx + 1).unwrap_or(&s0);
                            let val = s0 + (s1 - s0) * frac;
                            out_bytes.extend_from_slice(&val.to_le_bytes());
                        }
                        if stdout.write_all(&out_bytes).is_err() {
                            unsafe {
                                let _ = capture_client.ReleaseBuffer(num_frames);
                            }
                            break 'capture;
                        }
                    }
                }
                let _ = stdout.flush();
            }

            unsafe {
                let _ = capture_client.ReleaseBuffer(num_frames);
            }
            packet_frames = unsafe { capture_client.GetNextPacketSize().unwrap_or(0) };
        }
    }

    unsafe {
        let _ = audio_client.Stop();
    }
    Ok(())
}

fn print_help() {
    eprintln!("wasapi-proc-loopback - Windows 11 per-process WASAPI loopback audio capturer");
    eprintln!("Usage: wasapi-proc-loopback.exe --pid <PID>");
    eprintln!("Outputs raw 16kHz mono little-endian f32 PCM samples to stdout.");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_help();
        std::process::exit(0);
    }

    let mut pid: Option<u32> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--pid" && i + 1 < args.len() {
            pid = args[i + 1].parse::<u32>().ok();
            i += 2;
        } else {
            i += 1;
        }
    }

    let Some(target_pid) = pid else {
        print_help();
        std::process::exit(2);
    };

    unsafe {
        let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
        if hr.is_err() {
            eprintln!("CoInitializeEx failed: {:?}", hr);
            std::process::exit(1);
        }
    }

    let res = run_capture(target_pid);
    unsafe {
        CoUninitialize();
    }

    if let Err(err) = res {
        eprintln!("WASAPI process loopback error: {}", err);
        std::process::exit(1);
    }
}
