//! The C interface of tsplash. See `include/tsplash.h`. Empty except on Macs with Apple silicon.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_float};

/// A loaded model.
#[repr(C)]
pub struct tsplash_model {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct tsplash_word {
    pub text: *const c_char,
    pub start: f64,
    pub end: f64,
}

#[repr(C)]
#[derive(Debug)]
pub struct tsplash_transcript {
    pub text: *const c_char,
    pub words: *const tsplash_word,
    pub word_count: usize,
    pub truncated: bool,
    pub untimed_chunks: usize,
}

unsafe extern "C" {
    pub safe fn tsplash_supported() -> bool;
    pub fn tsplash_load(
        directory: *const c_char,
        draft: *const c_char,
        error: *mut *mut c_char,
    ) -> *mut tsplash_model;
    pub fn tsplash_transcribe(
        model: *mut tsplash_model,
        samples: *const c_float,
        count: usize,
        language: *const c_char,
        error: *mut *mut c_char,
    ) -> *mut tsplash_transcript;
    pub fn tsplash_free_model(model: *mut tsplash_model);
    pub fn tsplash_free_transcript(transcript: *mut tsplash_transcript);
    pub fn tsplash_free_string(string: *mut c_char);
}
