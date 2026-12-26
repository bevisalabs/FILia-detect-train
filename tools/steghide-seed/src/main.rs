//! steghide-seed: find the Steghide seeds whose first embedded bits form a valid header.
//!
//! Own implementation from the published description of Steghide 0.5.1's embedding (the
//! 32-bit seed weakness, CVE-2021-27211) and the format as documented in
//! docs/STEGO-EXTRACTION.md. stegseek (GPL-2.0) attacks the same weakness and may be used for
//! comparison (licences never block, AGENTS rule 8).
//!
//! Steghide derives a 32-bit seed from the passphrase (MD5, the four 32-bit words XORed) and
//! uses it for a linear congruential generator (A = 1367208549, C = 1) that drives a lazy
//! Fisher-Yates permutation of the cover's samples (non-zero DCT coefficients). Each embedded
//! bit is the parity of three consecutive selected samples. The first 25 bits of every
//! embedding are the magic 0x73688D (24 bits, LSB first) and a version bit 0; they do not
//! depend on the passphrase beyond the seed, so all 2^32 seeds can be tried.
//!
//! Input: a file with one byte per sample (the sample's |coefficient| mod 2, 0 or 1), in
//! Steghide's sample order. Output: one candidate seed per line (decimal). Usage:
//!
//!     steghide-seed PARITY_FILE [THREADS] [SEED_FIRST SEED_LAST]
//!
//! Exit 0 when the search ran (with or without candidates), 2 on bad input.

use std::env;
use std::fs;
use std::io::Write;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

const A: u32 = 1_367_208_549;
const C: u32 = 1;
const MAGIC: u32 = 0x73_68_8D;
const HEADER_BITS: usize = 25; // 24 magic bits + version bit (0)
const SAMPLES_PER_BIT: usize = 3;
const MAX_POS: usize = HEADER_BITS * SAMPLES_PER_BIT;

fn target_bit(i: usize) -> u32 {
    if i < 24 {
        (MAGIC >> i) & 1
    } else {
        0
    }
}

#[inline(always)]
fn parity(bits: &[u64], i: u32) -> u32 {
    ((bits[(i >> 6) as usize] >> (i & 63)) & 1) as u32
}


/// floor(m * v / 2^32) as Steghide computes it in double precision. Below 2^21 the product
/// fits into the 53-bit mantissa, so the exact integer formula gives the same result.
#[inline(always)]
fn draw(m: u32, v: u32) -> u32 {
    if m < (1 << 21) {
        ((m as u64 * v as u64) >> 32) as u32
    } else {
        (m as f64 * (v as f64 / 4294967296.0)) as u32
    }
}


const LANES: usize = 64;
const LANE_BITS: usize = 2;

/// Branch-free first stage over LANES consecutive seeds: the first LANE_BITS bits, without
/// swap bookkeeping. Returns a mask of the seeds that pass, or whose positions might collide
/// (those always go on to the exact check). Mispredicted branches dominate a per-seed loop.
#[inline(always)]
fn lane_stage(first: u32, bits: &[u64], n: u32) -> u64 {
    let mut mask = 0u64;
    for l in 0..LANES {
        let mut v = first.wrapping_add(l as u32);
        let mut bad = 0u32;
        let mut odd = 0u32;
        let mut ks = [0u32; LANE_BITS * SAMPLES_PER_BIT];
        for b in 0..LANE_BITS {
            let mut p = 0u32;
            for s in 0..SAMPLES_PER_BIT {
                let j = (b * SAMPLES_PER_BIT + s) as u32;
                v = v.wrapping_mul(A).wrapping_add(C);
                let k = j + draw(n - j, v);
                ks[j as usize] = k;
                odd |= (k < MAX_POS as u32) as u32;
                p ^= parity(bits, k);
            }
            bad |= p ^ target_bit(b);
        }
        for a in 0..ks.len() {
            for c in 0..a {
                odd |= (ks[a] == ks[c]) as u32;
            }
        }
        mask |= (((bad == 0) as u64) | (odd as u64)) << l;
    }
    mask
}

const FAST_BITS: usize = 4;

/// Cheap pre-filter for the first FAST_BITS bits: no swap bookkeeping. Returns false only when
/// the seed certainly fails; a seed whose first positions collide (or touch the first slots)
/// falls through to the exact check.
#[inline(always)]
fn prefilter(seed: u32, bits: &[u64], n: u32) -> bool {
    let mut v = seed;
    let mut ks = [0u32; FAST_BITS * SAMPLES_PER_BIT];
    let mut j: u32 = 0;
    for b in 0..FAST_BITS {
        let mut p = 0u32;
        for _ in 0..SAMPLES_PER_BIT {
            v = v.wrapping_mul(A).wrapping_add(C);
            let k = j + draw(n - j, v);
            if k < MAX_POS as u32 || ks[..j as usize].contains(&k) {
                return true; // rare: let the exact check decide
            }
            ks[j as usize] = k;
            p ^= parity(bits, k);
            j += 1;
        }
        if p != target_bit(b) {
            return false;
        }
    }
    true
}

/// True when `seed` reproduces the 25 header bits. The permutation is exact: a small list
/// of swapped positions stands in for Steghide's sparse arrays.
#[inline(always)]
fn check(seed: u32, bits: &[u64], n: u32) -> bool {
    let mut v = seed;
    let mut pos = [0u32; MAX_POS];
    let mut val = [0u32; MAX_POS];
    let mut used = 0usize;
    let mut j: u32 = 0;
    for b in 0..HEADER_BITS {
        let mut p = 0u32;
        for _ in 0..SAMPLES_PER_BIT {
            v = v.wrapping_mul(A).wrapping_add(C);
            let k = j + draw(n - j, v);
            // A[k] and A[j] of the virtual array (identity unless swapped before)
            let mut ak = k;
            let mut aj = j;
            for t in 0..used {
                if pos[t] == k {
                    ak = val[t];
                }
                if pos[t] == j {
                    aj = val[t];
                }
            }
            p ^= parity(bits, ak);
            // A[k] <- A[j]; slot j is never read again (later k > j)
            let mut found = false;
            for t in 0..used {
                if pos[t] == k {
                    val[t] = aj;
                    found = true;
                }
            }
            if !found {
                pos[used] = k;
                val[used] = aj;
                used += 1;
            }
            j += 1;
        }
        if p != target_bit(b) {
            return false;
        }
    }
    true
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: steghide-seed PARITY_FILE [THREADS] [SEED_FIRST SEED_LAST]");
        return ExitCode::from(2);
    }
    let raw = match fs::read(&args[1]) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("cannot read {}: {e}", args[1]);
            return ExitCode::from(2);
        }
    };
    if raw.len() < MAX_POS + 1 || raw.len() > u32::MAX as usize || raw.iter().any(|&b| b > 1) {
        eprintln!("parity file must hold {}..2^32 bytes of 0/1", MAX_POS + 1);
        return ExitCode::from(2);
    }
    let n = raw.len() as u32;
    let mut bits = vec![0u64; raw.len() / 64 + 1];
    for (i, &b) in raw.iter().enumerate() {
        bits[i >> 6] |= (b as u64) << (i & 63);
    }
    let threads: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
    let first: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    let last: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(u32::MAX as u64);
    if first > last || last > u32::MAX as u64 {
        eprintln!("bad seed range");
        return ExitCode::from(2);
    }
    // work in chunks handed out dynamically, so a busy machine's slow thread does not stall
    const CHUNK: u64 = 1 << 22;
    let next = AtomicU64::new(first);
    let found = std::sync::Mutex::new(Vec::<u32>::new());
    thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let start = next.fetch_add(CHUNK, Ordering::Relaxed);
                if start > last {
                    break;
                }
                let end = (start + CHUNK - 1).min(last);
                let mut local = Vec::new();
                let mut seed = start;
                while seed <= end {
                    if end - seed + 1 >= LANES as u64 {
                        let mut m = lane_stage(seed as u32, &bits, n);
                        while m != 0 {
                            let s = seed as u32 + m.trailing_zeros();
                            m &= m - 1;
                            if prefilter(s, &bits, n) && check(s, &bits, n) {
                                local.push(s);
                            }
                        }
                        seed += LANES as u64;
                    } else {
                        if prefilter(seed as u32, &bits, n) && check(seed as u32, &bits, n) {
                            local.push(seed as u32);
                        }
                        seed += 1;
                    }
                }
                if !local.is_empty() {
                    found.lock().unwrap().extend(local);
                }
            });
        }
    });
    let mut f = found.into_inner().unwrap();
    f.sort_unstable();
    let out = std::io::stdout();
    let mut out = out.lock();
    for s in f {
        let _ = writeln!(out, "{s}");
    }
    ExitCode::SUCCESS
}
