use anyhow::{bail, Result};
use chrono::Local;
use parking_lot::Mutex;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use windows_sys::Win32::Foundation::LocalFree;
use windows_sys::Win32::Security::Cryptography::{
    CryptProtectData, CryptUnprotectData, CRYPT_INTEGER_BLOB,
};

const API: &str = "https://api.bilibili.com";
const PASSPORT: &str = "https://passport.bilibili.com";
const UA: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36";

const MIXIN: [usize; 64] = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35,
    27, 43, 5, 49, 33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13,
    37, 48, 7, 16, 24, 55, 40, 61, 26, 17, 0, 1, 60, 51, 30, 4,
    22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11, 36, 20, 34, 44, 52,
];

/// Compact RFC 1321 MD5 implementation for Bilibili WBI query signing (zero extra crate deps).
pub fn md5_hex(input: &[u8]) -> String {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
        5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
        6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
        0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
        0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
        0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
        0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
        0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
        0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
    ];
    let mut msg = input.to_vec();
    let bit_len = (msg.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());

    let (mut a0, mut b0, mut c0, mut d0) = (0x67452301u32, 0xefcdab89u32, 0x98badcfeu32, 0x10325476u32);
    for chunk in msg.chunks_exact(64) {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes([chunk[i * 4], chunk[i * 4 + 1], chunk[i * 4 + 2], chunk[i * 4 + 3]]);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let x = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(x.rotate_left(S[i]));
            a = temp;
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = String::with_capacity(32);
    for w in [a0, b0, c0, d0] {
        for byte in w.to_le_bytes() {
            out.push_str(&format!("{byte:02x}"));
        }
    }
    out
}

pub fn dpapi_protect(data: &[u8]) -> Result<Vec<u8>> {
    unsafe {
        let in_blob = CRYPT_INTEGER_BLOB {
            cbData: data.len() as u32,
            pbData: data.as_ptr() as *mut u8,
        };
        let mut out_blob = CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: std::ptr::null_mut(),
        };
        if CryptProtectData(&in_blob, std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), std::ptr::null(), 0, &mut out_blob) == 0 {
            bail!("CryptProtectData failed");
        }
        let bytes = std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize).to_vec();
        LocalFree(out_blob.pbData as _);
        Ok(bytes)
    }
}

pub fn dpapi_unprotect(data: &[u8]) -> Result<Vec<u8>> {
    unsafe {
        let in_blob = CRYPT_INTEGER_BLOB {
            cbData: data.len() as u32,
            pbData: data.as_ptr() as *mut u8,
        };
        let mut out_blob = CRYPT_INTEGER_BLOB {
            cbData: 0,
            pbData: std::ptr::null_mut(),
        };
        if CryptUnprotectData(&in_blob, std::ptr::null_mut(), std::ptr::null(), std::ptr::null_mut(), std::ptr::null(), 0, &mut out_blob) == 0 {
            bail!("CryptUnprotectData failed");
        }
        let bytes = std::slice::from_raw_parts(out_blob.pbData, out_blob.cbData as usize).to_vec();
        LocalFree(out_blob.pbData as _);
        Ok(bytes)
    }
}

pub struct BilibiliClient {
    cookie_file: PathBuf,
    cookies: Mutex<BTreeMap<String, String>>,
    mixin: Mutex<(String, String)>,
    http: reqwest::Client,
}

impl BilibiliClient {
    pub fn new(cookie_file: impl AsRef<Path>, anonymous: bool) -> Self {
        let mut cookies = BTreeMap::new();
        let path = cookie_file.as_ref().to_path_buf();
        if !anonymous && path.is_file() {
            if let Ok(enc) = std::fs::read(&path) {
                if let Ok(raw) = dpapi_unprotect(&enc) {
                    if let Ok(map) = serde_json::from_slice::<BTreeMap<String, String>>(&raw) {
                        cookies = map;
                    }
                }
            }
        }
        let http = reqwest::Client::builder()
            .no_proxy()
            .user_agent(UA)
            .timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
            cookie_file: path,
            cookies: Mutex::new(cookies),
            mixin: Mutex::new((String::new(), String::new())),
            http,
        }
    }

    pub fn signed_in(&self) -> bool {
        self.cookies.lock().get("SESSDATA").map(|s| !s.is_empty()).unwrap_or(false)
    }

    fn cookie_header(&self) -> String {
        self.cookies
            .lock()
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("; ")
    }

    async fn get_json(&self, url: &str, params: &[(&str, String)], allow: &[i64]) -> Result<Value> {
        let mut req = self
            .http
            .get(url)
            .header("Referer", "https://www.bilibili.com/")
            .query(params);
        let ck = self.cookie_header();
        if !ck.is_empty() {
            req = req.header("Cookie", ck);
        }
        let body: Value = req.send().await?.error_for_status()?.json().await?;
        let code = body.get("code").and_then(|v| v.as_i64()).unwrap_or(0);
        if code != 0 && !allow.contains(&code) {
            let code_s = code.to_string();
            let msg = body.get("message").and_then(|v| v.as_str()).unwrap_or("");
            bail!("{}", wife_i18n::his().fmt_error_svc_bili_api(&code_s, msg));
        }
        Ok(body.get("data").cloned().unwrap_or(Value::Null))
    }

    pub async fn login_code(&self) -> Result<(String, String)> {
        let d = self.get_json(&format!("{PASSPORT}/x/passport-login/web/qrcode/generate"), &[], &[]).await?;
        Ok((
            d.get("url").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            d.get("qrcode_key").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        ))
    }

    pub fn sign_out(&self) {
        self.cookies.lock().clear();
        let _ = std::fs::remove_file(&self.cookie_file);
    }

    async fn ensure_mixin(&self) -> Result<String> {
        let today = Local::now().format("%Y%m%d").to_string();
        {
            let guard = self.mixin.lock();
            if guard.1 == today && !guard.0.is_empty() {
                return Ok(guard.0.clone());
            }
        }
        let nav = self.get_json(&format!("{API}/x/web-interface/nav"), &[], &[-101]).await?;
        let img = nav.pointer("/wbi_img/img_url").and_then(|v| v.as_str()).unwrap_or("");
        let sub = nav.pointer("/wbi_img/sub_url").and_then(|v| v.as_str()).unwrap_or("");
        fn uri_stem(u: &str) -> &str {
            u.rsplit('/').next().unwrap_or("").split('.').next().unwrap_or("")
        }
        let raw_key: Vec<char> = format!("{}{}", uri_stem(img), uri_stem(sub)).chars().collect();
        let mixin_key: String = MIXIN
            .iter()
            .filter_map(|&idx| raw_key.get(idx).copied())
            .take(32)
            .collect();
        *self.mixin.lock() = (mixin_key.clone(), today);
        Ok(mixin_key)
    }

    pub async fn signed_params(&self, mut params: BTreeMap<String, String>) -> Result<Vec<(String, String)>> {
        let mixin = self.ensure_mixin().await?;
        let wts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs().to_string();
        params.insert("wts".into(), wts);
        let filtered: Vec<(String, String)> = params
            .into_iter()
            .map(|(k, v)| {
                let clean: String = v.chars().filter(|c| !"!'()*".contains(*c)).collect();
                (k, clean)
            })
            .collect();
        let serialized = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs(filtered.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .finish();
        let w_rid = md5_hex(format!("{serialized}{mixin}").as_bytes());
        let mut out = filtered;
        out.push(("w_rid".into(), w_rid));
        Ok(out)
    }

    pub async fn feed(&self) -> Result<Vec<Value>> {
        let mut params = BTreeMap::new();
        params.insert("ps".into(), "8".into());
        let signed = self.signed_params(params).await?;
        let pairs: Vec<(&str, String)> = signed.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let data = self
            .get_json(&format!("{API}/x/web-interface/wbi/index/top/feed/rcmd"), &pairs, &[])
            .await?;
        Ok(data
            .get("item")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default())
    }

    pub async fn search(&self, keyword: &str) -> Result<Vec<Value>> {
        let mut params = BTreeMap::new();
        params.insert("search_type".into(), "video".into());
        params.insert("keyword".into(), keyword.to_string());
        params.insert("page".into(), "1".into());
        let signed = self.signed_params(params).await?;
        let pairs: Vec<(&str, String)> = signed.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let data = self
            .get_json(&format!("{API}/x/web-interface/wbi/search/type"), &pairs, &[])
            .await?;
        Ok(data
            .get("result")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default())
    }

    pub async fn watch(&self, bvid: &str) -> Result<String> {
        let bvid = bvid.trim();
        let view = self
            .get_json(
                &format!("{API}/x/web-interface/view"),
                &[("bvid", bvid.to_string())],
                &[],
            )
            .await?;
        let title = view.get("title").and_then(|v| v.as_str()).unwrap_or(bvid);
        let owner = view
            .pointer("/owner/name")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let desc = view
            .get("desc")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .chars()
            .take(180)
            .collect::<String>();
        Ok(if desc.is_empty() {
            format!("\"{title}\" (UP: {owner}, {bvid})")
        } else {
            format!("\"{title}\" (UP: {owner}, {bvid}): {desc}")
        })
    }
}
