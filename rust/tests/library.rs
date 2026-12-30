//! Those with a model need the directory of one: TSPLASH_MODEL=DIR cargo test, with TSPLASH_DRAFT=DIR for a draft.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::{
    env,
    ffi::{CStr, CString, c_char},
    fs, ptr, thread,
};

use tsplash_sys::*;

unsafe fn take(error: *mut c_char) -> String {
    assert!(!error.is_null());
    let text = unsafe { CStr::from_ptr(error) }.to_str().unwrap().to_owned();
    unsafe { tsplash_free_string(error) };
    text
}

#[test]
fn a_missing_model_is_an_error() {
    let mut error = ptr::null_mut();
    let model = unsafe { tsplash_load(c"/nonexistent".as_ptr(), ptr::null(), &mut error) };
    assert!(model.is_null());
    assert!(!unsafe { take(error) }.is_empty());
    // The message is optional.
    assert!(unsafe { tsplash_load(c"/nonexistent".as_ptr(), ptr::null(), ptr::null_mut()) }.is_null());
}

#[test]
fn transcribes_from_memory() {
    let Ok(directory) = env::var("TSPLASH_MODEL") else {
        eprintln!("skipped without TSPLASH_MODEL");
        return;
    };
    assert!(tsplash_supported());
    let draft = env::var("TSPLASH_DRAFT").ok().map(|path| CString::new(path).unwrap());
    let draft = draft.as_ref().map_or(ptr::null(), |path| path.as_ptr());
    // 16 kHz mono, 16 bits, after a header of 44 bytes.
    let wav = fs::read(format!("{directory}/tests/audio/en_us-1671__row_000110.wav")).unwrap();
    let samples: Vec<f32> = wav[44..]
        .chunks_exact(2)
        .map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32768.0)
        .collect();
    let directory = CString::new(directory).unwrap();
    let mut error = ptr::null_mut();
    unsafe {
        let model = tsplash_load(directory.as_ptr(), draft, &mut error);
        assert!(!model.is_null(), "{}", take(error));

        let none = tsplash_transcribe(model, samples.as_ptr(), samples.len(), c"xx".as_ptr(), &mut error);
        assert!(none.is_null());
        assert!(take(error).contains("xx"));

        // It still works after an error, and on another thread.
        let model = model as usize;
        let transcribe = move || {
            let mut error = ptr::null_mut();
            let model = model as *mut tsplash_model;
            let out = tsplash_transcribe(model, samples.as_ptr(), samples.len(), ptr::null(), &mut error);
            assert!(!out.is_null(), "{}", take(error));
            let transcript = &*out;
            let text = CStr::from_ptr(transcript.text).to_str().unwrap();
            assert!(text.starts_with("Congress began funding"), "{text}");
            assert!(!transcript.truncated && transcript.untimed_chunks == 0);
            let words = std::slice::from_raw_parts(transcript.words, transcript.word_count);
            assert_eq!(CStr::from_ptr(words[0].text), c"Congress");
            assert!(words.iter().all(|word| word.start <= word.end));
            tsplash_free_transcript(out);
            tsplash_free_model(model);
        };
        thread::spawn(transcribe).join().unwrap();
    }
}
