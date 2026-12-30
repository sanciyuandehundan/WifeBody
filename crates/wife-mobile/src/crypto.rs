//! Shared cryptographic primitives matching iOS `Crypto.swift` and Android `Crypto.kt` byte-for-byte.

use anyhow::{anyhow, bail, Result};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, CHACHA20_POLY1305};
use ring::hkdf::{KeyType, Prk, Salt, HKDF_SHA256};
use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};
use serde::Serialize;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

pub const SALT: &[u8] = b"wife-mobile/1";
pub const FRESH_MS: i64 = 5 * 60 * 1000;

struct ArbitraryLen(usize);

impl KeyType for ArbitraryLen {
    fn len(&self) -> usize {
        self.0
    }
}

/// Derives `len` bytes using HKDF-SHA256 with salt `b"wife-mobile/1"`.
pub fn hk(ikm: &[u8], info: &[u8], len: usize) -> Result<Vec<u8>> {
    let salt = Salt::new(HKDF_SHA256, SALT);
    let prk: Prk = salt.extract(ikm);
    let info_slices = [info];
    let okm = prk
        .expand(&info_slices, ArbitraryLen(len))
        .map_err(|_| anyhow!("hkdf expand failed"))?;
    let mut out = vec![0u8; len];
    okm.fill(&mut out)
        .map_err(|_| anyhow!("hkdf fill failed"))?;
    Ok(out)
}

pub fn hk32(ikm: &[u8], info: &[u8]) -> Result<[u8; 32]> {
    let raw = hk(ikm, info, 32)?;
    let mut out = [0u8; 32];
    out.copy_from_slice(&raw);
    Ok(out)
}

pub fn hk64(ikm: &[u8], info: &[u8]) -> Result<([u8; 32], [u8; 32])> {
    let raw = hk(ikm, info, 64)?;
    let mut first = [0u8; 32];
    let mut second = [0u8; 32];
    first.copy_from_slice(&raw[..32]);
    second.copy_from_slice(&raw[32..64]);
    Ok((first, second))
}

pub fn random_bytes<const N: usize>() -> Result<[u8; N]> {
    let mut out = [0u8; N];
    SystemRandom::new()
        .fill(&mut out)
        .map_err(|_| anyhow!("csprng failed"))?;
    Ok(out)
}

pub fn b64(data: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(data)
}

pub fn unb64(text: &str) -> Result<Vec<u8>> {
    let stripped = text.trim_end_matches('=');
    URL_SAFE_NO_PAD
        .decode(stripped)
        .map_err(|e| anyhow!("invalid base64url: {e}"))
}

pub fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

pub fn now_secs_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

pub fn stamp_object(mut obj: Map<String, Value>) -> Result<Value> {
    let id = b64(&random_bytes::<8>()?);
    obj.insert("t".to_owned(), Value::from(now_ms()));
    obj.insert("id".to_owned(), Value::from(id));
    Ok(Value::Object(obj))
}

pub fn stamp_value(val: Value) -> Result<Value> {
    match val {
        Value::Object(map) => stamp_object(map),
        _ => bail!("stamp requires JSON object"),
    }
}

pub fn chacha_encrypt(
    key: &[u8; 32],
    nonce: &[u8; 12],
    plaintext: &[u8],
    aad: &[u8],
) -> Result<Vec<u8>> {
    let unbound =
        UnboundKey::new(&CHACHA20_POLY1305, key).map_err(|_| anyhow!("invalid aead key"))?;
    let aead = LessSafeKey::new(unbound);
    let mut buf = plaintext.to_vec();
    aead.seal_in_place_append_tag(Nonce::assume_unique_for_key(*nonce), Aad::from(aad), &mut buf)
        .map_err(|_| anyhow!("aead encrypt failed"))?;
    Ok(buf)
}

pub fn chacha_decrypt(
    key: &[u8; 32],
    nonce: &[u8; 12],
    ciphertext: &[u8],
    aad: &[u8],
) -> Result<Vec<u8>> {
    if ciphertext.len() < 16 {
        bail!("ciphertext too short");
    }
    let unbound =
        UnboundKey::new(&CHACHA20_POLY1305, key).map_err(|_| anyhow!("invalid aead key"))?;
    let aead = LessSafeKey::new(unbound);
    let mut buf = ciphertext.to_vec();
    let plain = aead
        .open_in_place(Nonce::assume_unique_for_key(*nonce), Aad::from(aad), &mut buf)
        .map_err(|_| anyhow!("invalid aead tag"))?;
    Ok(plain.to_vec())
}

pub fn seal_bytes_with_nonce(
    key: &[u8; 32],
    plaintext: &[u8],
    aad: &[u8],
    nonce: [u8; 12],
) -> Result<Vec<u8>> {
    let ct = chacha_encrypt(key, &nonce, plaintext, aad)?;
    let mut out = Vec::with_capacity(12 + ct.len());
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&ct);
    Ok(out)
}

pub fn seal_json_with_nonce<T: Serialize>(
    key: &[u8; 32],
    message: &T,
    aad: &[u8],
    nonce: [u8; 12],
) -> Result<Vec<u8>> {
    let data = serde_json::to_vec(message)?;
    seal_bytes_with_nonce(key, &data, aad, nonce)
}

pub fn seal_json<T: Serialize>(key: &[u8; 32], message: &T, aad: &[u8]) -> Result<Vec<u8>> {
    let nonce = random_bytes::<12>()?;
    seal_json_with_nonce(key, message, aad, nonce)
}

pub fn open_sealed_bytes(key: &[u8; 32], sealed: &[u8], aad: &[u8]) -> Result<Vec<u8>> {
    if sealed.len() < 28 {
        bail!("sealed payload shorter than 28 bytes");
    }
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&sealed[..12]);
    chacha_decrypt(key, &nonce, &sealed[12..], aad)
}

pub fn open_sealed(key: &[u8; 32], sealed: &[u8], aad: &[u8]) -> Result<Value> {
    let plain = open_sealed_bytes(key, sealed, aad)?;
    let val: Value = serde_json::from_slice(&plain)?;
    if !val.is_object() {
        bail!("sealed payload is not a JSON object");
    }
    Ok(val)
}

/// Drops stale or replayed messages (outside +/-5 min window or repeated id within 10 min).
#[derive(Debug, Default)]
pub struct Seen {
    ids: HashMap<String, i64>,
}

impl Seen {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn fresh(&mut self, message: &Value) -> bool {
        self.fresh_at(message, now_ms())
    }

    pub fn fresh_at(&mut self, message: &Value, now: i64) -> bool {
        let t = message.get("t").and_then(Value::as_i64).unwrap_or(0);
        let mid = message.get("id").and_then(Value::as_str).unwrap_or("");
        if now.abs_diff(t) > FRESH_MS as u64 || mid.is_empty() || self.ids.contains_key(mid) {
            return false;
        }
        self.ids
            .retain(|_, v| now.saturating_sub(*v) < 2 * FRESH_MS);
        self.ids.insert(mid.to_owned(), t);
        true
    }
}

/// Constant-time X25519 key pair (RFC 7748).
#[derive(Clone)]
pub struct X25519Key {
    secret: [u8; 32],
    public: [u8; 32],
}

impl X25519Key {
    pub fn generate() -> Result<Self> {
        let secret = random_bytes::<32>()?;
        Ok(Self::from_secret(secret))
    }

    pub fn from_secret(secret: [u8; 32]) -> Self {
        let public = x25519_base(&secret);
        Self { secret, public }
    }

    pub fn public_bytes(&self) -> [u8; 32] {
        self.public
    }

    pub fn dh(&self, peer_public: &[u8; 32]) -> Result<[u8; 32]> {
        let shared = x25519_scalarmult(&self.secret, peer_public);
        if shared.iter().all(|&b| b == 0) {
            bail!("x25519 produced all-zero shared secret");
        }
        Ok(shared)
    }

    /// Pairing link key derived on the PC side.
    pub fn link_key_pc(&self, phone_pub: &[u8; 32], secret: &[u8; 32]) -> Result<[u8; 32]> {
        let shared = self.dh(phone_pub)?;
        let mut ikm = [0u8; 64];
        ikm[..32].copy_from_slice(&shared);
        ikm[32..].copy_from_slice(secret);
        let mut info = Vec::with_capacity(4 + 64);
        info.extend_from_slice(b"link");
        info.extend_from_slice(&self.public);
        info.extend_from_slice(phone_pub);
        hk32(&ikm, &info)
    }

    /// Pairing link key derived on the phone side.
    pub fn link_key_phone(&self, pc_pub: &[u8; 32], secret: &[u8; 32]) -> Result<[u8; 32]> {
        let shared = self.dh(pc_pub)?;
        let mut ikm = [0u8; 64];
        ikm[..32].copy_from_slice(&shared);
        ikm[32..].copy_from_slice(secret);
        let mut info = Vec::with_capacity(4 + 64);
        info.extend_from_slice(b"link");
        info.extend_from_slice(pc_pub);
        info.extend_from_slice(&self.public);
        hk32(&ikm, &info)
    }

    /// Derives `(to_pc, to_phone)` 32-byte session keys.
    pub fn session_keys(
        &self,
        peer_pub: &[u8; 32],
        link: &[u8; 32],
        sid: &[u8; 4],
        e_phone: &[u8; 32],
        e_pc: &[u8; 32],
    ) -> Result<([u8; 32], [u8; 32])> {
        let shared = self.dh(peer_pub)?;
        let mut ikm = [0u8; 64];
        ikm[..32].copy_from_slice(&shared);
        ikm[32..].copy_from_slice(link);
        let mut info = Vec::with_capacity(4 + 4 + 64);
        info.extend_from_slice(b"call");
        info.extend_from_slice(sid);
        info.extend_from_slice(e_phone);
        info.extend_from_slice(e_pc);
        hk64(&ikm, &info)
    }

    /// Derives `(pc_out, pc_in)` keys for USB (`b"relay/usb/1"`) or BLE (`b"relay/ble/1"`).
    pub fn relay_keys(
        &self,
        label: &[u8],
        phone_pub: &[u8; 32],
        link: &[u8; 32],
        hello: &[u8],
    ) -> Result<([u8; 32], [u8; 32])> {
        let shared = self.dh(phone_pub)?;
        let mut ikm = [0u8; 64];
        ikm[..32].copy_from_slice(&shared);
        ikm[32..].copy_from_slice(link);
        let mut info = Vec::with_capacity(label.len() + hello.len() + 32);
        info.extend_from_slice(label);
        info.extend_from_slice(hello);
        info.extend_from_slice(phone_pub);
        hk64(&ikm, &info)
    }
}

pub fn day_number(unix_secs: Option<f64>) -> u32 {
    let secs = unix_secs.unwrap_or_else(now_secs_f64);
    (secs.floor() as i64 / 86_400).max(0) as u32
}

pub fn dht_key(link: &[u8; 32], on_day: u32) -> Result<Ed25519KeyPair> {
    let mut info = [0u8; 7];
    info[..3].copy_from_slice(b"dht");
    info[3..].copy_from_slice(&on_day.to_be_bytes());
    let seed = hk32(link, &info)?;
    Ed25519KeyPair::from_seed_unchecked(&seed)
        .map_err(|_| anyhow!("ed25519 seed rejected"))
}

pub fn ed25519_public(key: &Ed25519KeyPair) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(key.public_key().as_ref());
    out
}

pub fn ed25519_verify(public_key: &[u8], message: &[u8], signature: &[u8]) -> bool {
    if public_key.len() != 32 || signature.len() != 64 {
        return false;
    }
    UnparsedPublicKey::new(&ED25519, public_key)
        .verify(message, signature)
        .is_ok()
}

// --- Constant-time RFC 7748 X25519 over GF(2^255 - 19) using 16-bit limbs ---

type Gf = [i64; 16];

const GF0: Gf = [0; 16];
const GF1: Gf = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const D121665: Gf = [0xdb41, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

fn gf_car(o: &mut Gf) {
    for i in 0..16 {
        o[i] += 1 << 16;
        let c = o[i] >> 16;
        if i < 15 {
            o[i + 1] += c - 1;
        } else {
            o[0] += (c - 1) * 38;
        }
        o[i] -= c << 16;
    }
}

fn gf_sel(p: &mut Gf, q: &mut Gf, b: i64) {
    let c = !(b - 1);
    for i in 0..16 {
        let t = c & (p[i] ^ q[i]);
        p[i] ^= t;
        q[i] ^= t;
    }
}

fn gf_pack(n: &Gf) -> [u8; 32] {
    let mut t = *n;
    gf_car(&mut t);
    gf_car(&mut t);
    gf_car(&mut t);
    let mut m = GF0;
    for _ in 0..2 {
        m[0] = t[0] - 0xffed;
        for i in 1..15 {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        let b = (m[15] >> 16) & 1;
        m[14] &= 0xffff;
        gf_sel(&mut t, &mut m, 1 - b);
    }
    let mut out = [0u8; 32];
    for i in 0..16 {
        out[2 * i] = (t[i] & 0xff) as u8;
        out[2 * i + 1] = ((t[i] >> 8) & 0xff) as u8;
    }
    out
}

fn gf_unpack(n: &[u8; 32]) -> Gf {
    let mut o = GF0;
    for i in 0..16 {
        o[i] = (n[2 * i] as i64) + ((n[2 * i + 1] as i64) << 8);
    }
    o[15] &= 0x7fff;
    o
}

fn gf_add(a: &Gf, b: &Gf) -> Gf {
    let mut o = GF0;
    for i in 0..16 {
        o[i] = a[i] + b[i];
    }
    o
}

fn gf_sub(a: &Gf, b: &Gf) -> Gf {
    let mut o = GF0;
    for i in 0..16 {
        o[i] = a[i] - b[i];
    }
    o
}

fn gf_mul(a: &Gf, b: &Gf) -> Gf {
    let mut t = [0i64; 31];
    for i in 0..16 {
        for j in 0..16 {
            t[i + j] += a[i] * b[j];
        }
    }
    for i in 0..15 {
        t[i] += 38 * t[i + 16];
    }
    let mut o = GF0;
    o.copy_from_slice(&t[..16]);
    gf_car(&mut o);
    gf_car(&mut o);
    o
}

fn gf_sq(a: &Gf) -> Gf {
    gf_mul(a, a)
}

fn gf_inv(i: &Gf) -> Gf {
    let mut c = *i;
    for a in (0..=253).rev() {
        c = gf_sq(&c);
        if a != 2 && a != 4 {
            c = gf_mul(&c, i);
        }
    }
    c
}

pub fn x25519_scalarmult(scalar: &[u8; 32], point: &[u8; 32]) -> [u8; 32] {
    let mut z = *scalar;
    z[0] &= 248;
    z[31] &= 127;
    z[31] |= 64;

    let x = gf_unpack(point);
    let mut a = GF1;
    let mut b = x;
    let mut c = GF0;
    let mut d = GF1;

    for i in (0..=254).rev() {
        let r = ((z[i >> 3] >> (i & 7)) & 1) as i64;
        gf_sel(&mut a, &mut b, r);
        gf_sel(&mut c, &mut d, r);
        let e = gf_add(&a, &c);
        a = gf_sub(&a, &c);
        c = gf_add(&b, &d);
        b = gf_sub(&b, &d);
        d = gf_sq(&e);
        let f = gf_sq(&a);
        a = gf_mul(&c, &a);
        c = gf_mul(&b, &e);
        let sum_ac = gf_add(&a, &c);
        a = gf_sub(&a, &c);
        b = gf_sq(&a);
        c = gf_sub(&d, &f);
        a = gf_mul(&c, &D121665);
        a = gf_add(&a, &d);
        c = gf_mul(&c, &a);
        a = gf_mul(&d, &f);
        d = gf_mul(&b, &x);
        b = gf_sq(&sum_ac);
        gf_sel(&mut a, &mut b, r);
        gf_sel(&mut c, &mut d, r);
    }

    let inv_c = gf_inv(&c);
    let res = gf_mul(&a, &inv_c);
    gf_pack(&res)
}

pub fn x25519_base(scalar: &[u8; 32]) -> [u8; 32] {
    let mut base = [0u8; 32];
    base[0] = 9;
    x25519_scalarmult(scalar, &base)
}

#[cfg(test)]
pub(crate) fn hex_decode(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[cfg(test)]
pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::agreement::{agree_ephemeral, EphemeralPrivateKey, UnparsedPublicKey as RingUnparsed, X25519};
    use serde_json::json;

    #[test]
    fn golden_vector_hk() {
        let out = hk(b"ikm", b"info", 32).unwrap();
        assert_eq!(
            hex_encode(&out),
            "0fbc1b0e94d8dbcde3fefdd9e15f4e6ff54cc4ad08de7bc5c61a219874f4eff9"
        );
    }

    #[test]
    fn golden_vector_seal() {
        let mut key = [0u8; 32];
        for (i, b) in key.iter_mut().enumerate() {
            *b = i as u8;
        }
        let plain = br#"{"type":"where","t":1,"id":"x"}"#;
        let out = seal_bytes_with_nonce(&key, plain, b"WM1", [0u8; 12]).unwrap();
        assert_eq!(
            hex_encode(&out),
            "000000000000000000000000639a3648dd8384eb31163404dd266c0bdac5d1cfd081793588dac630521708236b27d777e95c260990cdb8b447d079"
        );
        let opened = open_sealed(&key, &out, b"WM1").unwrap();
        assert_eq!(opened["type"], "where");
        assert_eq!(opened["t"], 1);
        assert_eq!(opened["id"], "x");
    }

    #[test]
    fn golden_vector_link_key_and_dht_key() {
        let pc = X25519Key::from_secret([1u8; 32]);
        let phone = X25519Key::from_secret([2u8; 32]);
        assert_eq!(
            hex_encode(&pc.public_bytes()),
            "a4e09292b651c278b9772c569f5fa9bb13d906b46ab68c9df9dc2b4409f8a209"
        );
        assert_eq!(
            hex_encode(&phone.public_bytes()),
            "ce8d3ad1ccb633ec7b70c17814a5c76ecd029685050d344745ba05870e587d59"
        );
        let mut secret = [0u8; 32];
        for (i, b) in secret.iter_mut().enumerate() {
            *b = i as u8;
        }
        let k_pc = pc.link_key_pc(&phone.public_bytes(), &secret).unwrap();
        let k_phone = phone.link_key_phone(&pc.public_bytes(), &secret).unwrap();
        assert_eq!(k_pc, k_phone);
        assert_eq!(
            hex_encode(&k_pc),
            "81126daaf6fd641a0237f48b916a74d054b2c4657ed48079711fb2a94fb6531c"
        );

        let dk = dht_key(&k_pc, 20378).unwrap();
        assert_eq!(
            hex_encode(&ed25519_public(&dk)),
            "8d185300cf0894e74c1f71f964408806de3cf283be139f895e7bdfb1e22a3926"
        );
        let signed = hex_decode("343a73616c74323a7063333a736571693565313a76313a76");
        let sig = dk.sign(&signed);
        assert_eq!(
            hex_encode(sig.as_ref()),
            "9cad0493b5d737ba3adafd34fa9b480c49da8d300abb6d81552c75673a32a70d483bb44383482f69fe34c04f9033e1368f1f7bd482ae41bcc68ad6968b392d06"
        );
        assert!(ed25519_verify(&ed25519_public(&dk), &signed, sig.as_ref()));
    }

    #[test]
    fn x25519_matches_ring_ephemeral_agreement() {
        let rng = SystemRandom::new();
        let ring_priv = EphemeralPrivateKey::generate(&X25519, &rng).unwrap();
        let ring_pub_bytes = ring_priv.compute_public_key().unwrap();
        let mut ring_pub = [0u8; 32];
        ring_pub.copy_from_slice(ring_pub_bytes.as_ref());

        let ours = X25519Key::generate().unwrap();
        let our_shared = ours.dh(&ring_pub).unwrap();
        let ring_shared = agree_ephemeral(
            ring_priv,
            &RingUnparsed::new(&X25519, &ours.public_bytes()),
            |k| k.to_vec(),
        )
        .unwrap();
        assert_eq!(our_shared.as_slice(), ring_shared.as_slice());
    }

    #[test]
    fn seen_rejects_replay_and_stale() {
        let mut seen = Seen::new();
        let now = 1_700_000_000_000i64;
        let msg = json!({"t": now, "id": "abc123"});
        assert!(seen.fresh_at(&msg, now));
        assert!(!seen.fresh_at(&msg, now + 1000));
        let stale = json!({"t": now - FRESH_MS - 1, "id": "fresh_id"});
        assert!(!seen.fresh_at(&stale, now));
    }
}
