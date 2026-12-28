use anyhow::{bail, Context, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::PathBuf;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const DAYS: &[&str] = &["today", "tomorrow", "day_after"];
const PARTS: &[(wife_i18n::PromptKey, usize, usize)] = &[(wife_i18n::PromptKey::LookupWPAm, 6, 12), (wife_i18n::PromptKey::LookupWPPm, 12, 18), (wife_i18n::PromptKey::LookupWPNight, 18, 24)];
const RAINY_THRESHOLD: i64 = 50;

pub const MOBILE_GPS_FRESH_SECS: i64 = 24 * 3600;
pub const PC_IP_FRESH_SECS: i64 = 6 * 3600;
pub const DEFAULT_HOME_GEOFENCE_RADIUS_M: f64 = 250.0;
pub const DEFAULT_CITY_CHANGE_MIN_KM: f64 = 15.0;

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn normalize_city_key(city: &str) -> String {
    let trimmed = city.trim().to_ascii_lowercase();
    for suffix in [" city", " shi", " metropolitan", " prefecture", " municipality"] {
        if let Some(stem) = trimmed.strip_suffix(suffix) {
            if !stem.trim().is_empty() {
                return stem.trim().to_string();
            }
        }
    }
    trimmed
}

/// Maps `wife_i18n::Lang` to `(ip_api_lang_param, open_meteo_language_param)` so geolocation and
/// geocoding responses always match `her_lang` without leaking Chinese names into JA/EN prompts.
pub fn geo_codes_for_lang(lang: wife_i18n::Lang) -> (&'static str, &'static str) {
    match lang {
        wife_i18n::Lang::Zh => ("zh-CN", "zh"),
        wife_i18n::Lang::Ja => ("ja", "ja"),
        wife_i18n::Lang::En => ("en", "en"),
    }
}

pub fn her_lang_geo_codes() -> (&'static str, &'static str) {
    geo_codes_for_lang(wife_i18n::global().her().lang())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HomeAnchor {
    pub lat: f64,
    pub lon: f64,
    #[serde(default = "default_home_radius_m")]
    pub radius_m: f64,
    #[serde(default)]
    pub city: String,
    #[serde(default)]
    pub label: String,
}

fn default_home_radius_m() -> f64 {
    DEFAULT_HOME_GEOFENCE_RADIUS_M
}

impl HomeAnchor {
    pub fn is_valid(&self) -> bool {
        UserLocation::is_valid_coords(self.lat, self.lon)
            && self.radius_m.is_finite()
            && self.radius_m > 0.0
    }

    pub fn contains(&self, lat: f64, lon: f64) -> bool {
        if !self.is_valid() || !UserLocation::is_valid_coords(lat, lon) {
            return false;
        }
        haversine_km(self.lat, self.lon, lat, lon) * 1000.0 <= self.radius_m
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocationGeofenceConfig {
    pub home_anchor: Option<HomeAnchor>,
    pub city_change_min_km: f64,
}

impl Default for LocationGeofenceConfig {
    fn default() -> Self {
        Self {
            home_anchor: None,
            city_change_min_km: DEFAULT_CITY_CHANGE_MIN_KM,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GeofenceTransition {
    ArrivedHome,
    LeftHome,
    CityChanged { place: String },
}

fn haversine_km(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
    const EARTH_RADIUS_KM: f64 = 6371.0088;
    let dlat = (lat2 - lat1).to_radians();
    let dlon = (lon2 - lon1).to_radians();
    let a = (dlat * 0.5).sin().powi(2)
        + lat1.to_radians().cos() * lat2.to_radians().cos() * (dlon * 0.5).sin().powi(2);
    2.0 * EARTH_RADIUS_KM * a.clamp(0.0, 1.0).sqrt().asin()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UserLocation {
    pub lat: f64,
    pub lon: f64,
    #[serde(default)]
    pub city: String,
    #[serde(default)]
    pub district: String,
    #[serde(default)]
    pub admin_area: String,
    #[serde(default)]
    pub country: String,
    #[serde(default)]
    pub source: String, // "mobile_gps" | "pc_ip"
    #[serde(default)]
    pub updated_at: i64, // unix secs
}

impl UserLocation {
    pub fn is_valid_coords(lat: f64, lon: f64) -> bool {
        lat.is_finite()
            && lon.is_finite()
            && (-90.0..=90.0).contains(&lat)
            && (-180.0..=180.0).contains(&lon)
    }

    pub fn is_valid(&self) -> bool {
        Self::is_valid_coords(self.lat, self.lon)
    }

    /// Combines `city` + `district` (avoiding municipality duplication); falls back to `admin_area` if both are empty.
    pub fn display_place(&self) -> String {
        let city = self.city.trim();
        let district = self.district.trim();
        let admin_area = self.admin_area.trim();
        let primary = if !city.is_empty() { city } else { admin_area };
        if !primary.is_empty() {
            if !district.is_empty() && district != primary && !primary.contains(district) {
                format!("{primary}{district}")
            } else {
                primary.to_string()
            }
        } else if !district.is_empty() {
            district.to_string()
        } else {
            self.country.trim().to_string()
        }
    }
    /// Canonical city identity combining city/admin_area so equivalent labels match reliably.
    pub fn canonical_city_key(&self) -> String {
        let city = normalize_city_key(&self.city);
        if !city.is_empty() {
            return city;
        }
        normalize_city_key(&self.admin_area)
    }
}

pub struct UserLocationStore {
    path: PathBuf,
    state: Mutex<Option<UserLocation>>,
    last_pc_attempt_at: Mutex<Option<i64>>,
    geofence: Mutex<LocationGeofenceConfig>,
    last_at_home: Mutex<Option<bool>>,
}

impl UserLocationStore {
    pub fn load_or_new(path: PathBuf) -> Self {
        let loaded = std::fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<UserLocation>(raw.trim_start_matches(wife_core::text::BOM)).ok())
            .filter(|loc| loc.is_valid());
        Self {
            path,
            state: Mutex::new(loaded),
            last_pc_attempt_at: Mutex::new(None),
            geofence: Mutex::new(LocationGeofenceConfig::default()),
            last_at_home: Mutex::new(None),
        }
    }

    pub fn set_geofence_config(&self, cfg: LocationGeofenceConfig) {
        let mut g = self.geofence.lock();
        *g = cfg;
        if let Some(cur) = self.state.lock().as_ref() {
            *self.last_at_home.lock() = g.home_anchor.as_ref().map(|a| a.contains(cur.lat, cur.lon));
        }
    }

    pub fn set_home_anchor(&self, anchor: Option<HomeAnchor>) {
        let mut g = self.geofence.lock();
        g.home_anchor = anchor.filter(HomeAnchor::is_valid);
        if let Some(cur) = self.state.lock().as_ref() {
            *self.last_at_home.lock() = g.home_anchor.as_ref().map(|a| a.contains(cur.lat, cur.lon));
        } else {
            *self.last_at_home.lock() = None;
        }
    }

    pub fn home_anchor(&self) -> Option<HomeAnchor> {
        self.geofence.lock().home_anchor.clone()
    }

    pub fn is_at_home(&self) -> Option<bool> {
        *self.last_at_home.lock()
    }

    pub fn current(&self) -> Option<UserLocation> {
        self.state.lock().clone()
    }

    fn persist(&self, loc: &UserLocation) {
        if let Ok(text) = serde_json::to_string_pretty(loc) {
            if let Err(e) = wife_core::config::write_text_atomic(&self.path, &text) {
                tracing::debug!("failed persisting user location to {}: {e}", self.path.display());
            }
        }
    }

    /// Saves mobile GPS location and returns a structured transition (home geofence arrival/departure
    /// or canonical city change beyond the configured threshold).
    pub fn update_from_mobile_event(&self, mut loc: UserLocation) -> Option<GeofenceTransition> {
        if !loc.is_valid() {
            return None;
        }
        if loc.source.trim().is_empty() {
            loc.source = "mobile_gps".to_string();
        }
        if loc.updated_at <= 0 {
            loc.updated_at = now_unix_secs();
        }
        let now = now_unix_secs();
        if loc.updated_at < now - MOBILE_GPS_FRESH_SECS || loc.updated_at > now + 60 {
            return None;
        }
        let cfg = self.geofence.lock().clone();
        let min_city_km = if cfg.city_change_min_km.is_finite() && cfg.city_change_min_km >= 0.0 {
            cfg.city_change_min_km
        } else {
            DEFAULT_CITY_CHANGE_MIN_KM
        };
        let mut guard = self.state.lock();
        if guard.as_ref().is_some_and(|prev| prev.source == "mobile_gps" && prev.updated_at >= loc.updated_at) {
            return None;
        }
        let home_transition = if let Some(anchor) = cfg.home_anchor.as_ref().filter(|a| a.is_valid()) {
            let now_home = anchor.contains(loc.lat, loc.lon);
            let mut home_guard = self.last_at_home.lock();
            let prev_home = *home_guard;
            *home_guard = Some(now_home);
            match (prev_home, now_home) {
                (Some(false), true) => Some(GeofenceTransition::ArrivedHome),
                (Some(true), false) => Some(GeofenceTransition::LeftHome),
                _ => None,
            }
        } else {
            *self.last_at_home.lock() = None;
            None
        };

        let prev_city = guard
            .as_ref()
            .map(UserLocation::canonical_city_key)
            .unwrap_or_default();
        let new_city = loc.canonical_city_key();
        let nearby = guard
            .as_ref()
            .is_some_and(|p| haversine_km(p.lat, p.lon, loc.lat, loc.lon) < min_city_km);
        let city_changed = guard.is_some()
            && !prev_city.is_empty()
            && !new_city.is_empty()
            && prev_city != new_city
            && !nearby;
        let event = if let Some(t) = home_transition {
            Some(t)
        } else if city_changed {
            let place = loc.display_place();
            let label = if place.is_empty() {
                loc.city.trim().to_string()
            } else {
                place
            };
            Some(GeofenceTransition::CityChanged { place: label })
        } else {
            None
        };
        *guard = Some(loc.clone());
        self.persist(&loc);
        event
    }

    /// Saves mobile GPS location; returns a short notice when the canonical city changed beyond
    /// the configured geofence threshold (or home-anchor arrival notice when home label is set).
    pub fn update_from_mobile(&self, loc: UserLocation) -> Option<String> {
        match self.update_from_mobile_event(loc)? {
            GeofenceTransition::CityChanged { place } => {
                Some(wife_i18n::global().her().fmt_lookup_w_arrived(&place).into_string())
            }
            GeofenceTransition::ArrivedHome => {
                let label = self
                    .home_anchor()
                    .map(|a| {
                        if !a.label.trim().is_empty() {
                            a.label
                        } else {
                            a.city
                        }
                    })
                    .unwrap_or_default();
                if label.is_empty() {
                    None
                } else {
                    Some(wife_i18n::global().her().fmt_lookup_w_arrived(&label).into_string())
                }
            }
            GeofenceTransition::LeftHome => None,
        }
    }

    /// Updates and persists only when no fresh (<24 h) mobile GPS sample exists.
    pub fn update_from_pc_fallback(&self, loc: UserLocation) {
        self.update_from_pc_fallback_at(loc, now_unix_secs());
    }

    pub fn update_from_pc_fallback_at(&self, mut loc: UserLocation, now: i64) {
        if !loc.is_valid() {
            return;
        }
        if loc.source.trim().is_empty() {
            loc.source = "pc_ip".to_string();
        }
        if loc.updated_at <= 0 {
            loc.updated_at = now;
        }
        {
            let mut guard = self.state.lock();
            if let Some(cur) = guard.as_ref() {
                let age = now.saturating_sub(cur.updated_at);
                if cur.source == "mobile_gps" && age < MOBILE_GPS_FRESH_SECS {
                    return;
                }
            }
            *guard = Some(loc.clone());
            self.persist(&loc);
        }
    }

    /// Whether to run a background PC IP fallback fetch on startup (no fresh 24h mobile GPS and no fresh 6h cache).
    pub fn needs_pc_startup_refresh(&self) -> bool {
        self.needs_pc_startup_refresh_at(now_unix_secs())
    }

    pub fn needs_pc_startup_refresh_at(&self, now: i64) -> bool {
        let Some(cur) = self.current() else {
            return true;
        };
        let age = now.saturating_sub(cur.updated_at);
        if cur.source == "mobile_gps" && age < MOBILE_GPS_FRESH_SECS {
            return false;
        }
        age >= PC_IP_FRESH_SECS
    }

    fn cached_fresh_at(&self, now: i64) -> Option<UserLocation> {
        let cur = self.current()?;
        let age = now.saturating_sub(cur.updated_at);
        if cur.source == "mobile_gps" && age < MOBILE_GPS_FRESH_SECS {
            return Some(cur);
        }
        if age < PC_IP_FRESH_SECS {
            return Some(cur);
        }
        None
    }

    fn try_claim_pc_attempt(&self, now: i64) -> bool {
        let mut guard = self.last_pc_attempt_at.lock();
        if let Some(last) = *guard {
            if now.saturating_sub(last) < PC_IP_FRESH_SECS {
                return false;
            }
        }
        *guard = Some(now);
        true
    }

    /// Master location toggle also governs already-persisted mobile and PC samples.
    pub async fn resolve_for_weather_async(&self, location_enabled: bool) -> Option<UserLocation> {
        if !location_enabled { return None; }
        let now = now_unix_secs();
        if let Some(fresh) = self.cached_fresh_at(now) {
            return Some(fresh);
        }
        if self.try_claim_pc_attempt(now) {
            match fetch_pc_ip_location_no_proxy().await {
                Ok(loc) => {
                    self.update_from_pc_fallback_at(loc.clone(), now);
                    return self.current().or(Some(loc));
                }
                Err(e) => {
                    tracing::debug!("pc ip location fallback failed: {e}");
                }
            }
        }
        self.current()
    }

    pub fn resolve_for_weather(&self, location_enabled: bool) -> Option<UserLocation> {
        if !location_enabled { return None; }
        let now = now_unix_secs();
        if let Some(fresh) = self.cached_fresh_at(now) {
            return Some(fresh);
        }
        if self.try_claim_pc_attempt(now) {
            let fetched = if let Ok(handle) = tokio::runtime::Handle::try_current() {
                std::thread::spawn(move || handle.block_on(fetch_pc_ip_location_no_proxy()))
                    .join()
                    .ok()
                    .and_then(|r| r.ok())
            } else {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .ok()
                    .and_then(|rt| rt.block_on(fetch_pc_ip_location_no_proxy()).ok())
            };
            if let Some(loc) = fetched {
                self.update_from_pc_fallback_at(loc.clone(), now);
                return self.current().or(Some(loc));
            }
        }
        self.current()
    }
}

fn parse_ip_api_location(v: &Value, now: i64) -> Result<UserLocation> {
    if v.get("status").and_then(|s| s.as_str()) != Some("success") {
        bail!("ip-api status not success");
    }
    let Some(lat) = v.get("lat").and_then(|x| x.as_f64()) else {
        bail!("ip-api missing lat");
    };
    let Some(lon) = v.get("lon").and_then(|x| x.as_f64()) else {
        bail!("ip-api missing lon");
    };
    if !UserLocation::is_valid_coords(lat, lon) {
        bail!("ip-api invalid coordinates");
    }
    Ok(UserLocation {
        lat,
        lon,
        city: v.get("city").and_then(|x| x.as_str()).unwrap_or("").trim().to_string(),
        district: String::new(),
        admin_area: v.get("regionName").and_then(|x| x.as_str()).unwrap_or("").trim().to_string(),
        country: v.get("country").and_then(|x| x.as_str()).unwrap_or("").trim().to_string(),
        source: "pc_ip".to_string(),
        updated_at: now,
    })
}

fn parse_ipwho_location(v: &Value, now: i64) -> Result<UserLocation> {
    if v.get("success").and_then(|s| s.as_bool()) == Some(false) {
        bail!("ipwho.is returned success=false");
    }
    let Some(lat) = v.get("latitude").and_then(|x| x.as_f64()) else {
        bail!("ipwho.is missing latitude");
    };
    let Some(lon) = v.get("longitude").and_then(|x| x.as_f64()) else {
        bail!("ipwho.is missing longitude");
    };
    if !UserLocation::is_valid_coords(lat, lon) {
        bail!("ipwho.is invalid coordinates");
    }
    Ok(UserLocation {
        lat,
        lon,
        city: v.get("city").and_then(|x| x.as_str()).unwrap_or("").trim().to_string(),
        district: String::new(),
        admin_area: v.get("region").and_then(|x| x.as_str()).unwrap_or("").trim().to_string(),
        country: v.get("country").and_then(|x| x.as_str()).unwrap_or("").trim().to_string(),
        source: "pc_ip".to_string(),
        updated_at: now,
    })
}

/// Forces `no_proxy()` to bypass system/Clash proxies for true public IP lookup (primary `ip-api.com`, fallback `ipwho.is`).
/// Uses the active `her_lang` locale so city/region names never leak Chinese strings into JA/EN prompts.
pub async fn fetch_pc_ip_location_no_proxy() -> Result<UserLocation> {
    fetch_pc_ip_location_no_proxy_for_lang(wife_i18n::global().her().lang()).await
}

pub async fn fetch_pc_ip_location_no_proxy_for_lang(lang: wife_i18n::Lang) -> Result<UserLocation> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(6))
        .build()?;
    let now = now_unix_secs();
    let (ip_lang, _) = geo_codes_for_lang(lang);
    let url = format!("http://ip-api.com/json/?lang={ip_lang}&fields=status,country,regionName,city,lat,lon");

    let primary_err = match client.get(&url).send().await {
        Ok(resp) => match resp.error_for_status() {
            Ok(ok_resp) => match ok_resp.json::<Value>().await {
                Ok(val) => match parse_ip_api_location(&val, now) {
                    Ok(loc) => return Ok(loc),
                    Err(e) => e,
                },
                Err(e) => e.into(),
            },
            Err(e) => e.into(),
        },
        Err(e) => e.into(),
    };

    let fallback_val: Value = client
        .get("https://ipwho.is/")
        .send()
        .await
        .map_err(|e| anyhow::anyhow!("ip-api failed ({primary_err}); ipwho.is failed ({e})"))?
        .error_for_status()
        .map_err(|e| anyhow::anyhow!("ip-api failed ({primary_err}); ipwho.is status ({e})"))?
        .json()
        .await
        .map_err(|e| anyhow::anyhow!("ip-api failed ({primary_err}); ipwho.is json ({e})"))?;
    parse_ipwho_location(&fallback_val, now)
}

pub fn is_local_city_placeholder(city: &str) -> bool {
    let trimmed = city.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    let local_text = wife_i18n::global().her().text(wife_i18n::PromptKey::LookupWLocal);
    if lower == local_text.as_str().to_ascii_lowercase() {
        return true;
    }
    matches!(lower.as_str(), "local" | "here" | "current")
}

pub fn sky_text(code: i64) -> String {
    let key = match code {
        0 => wife_i18n::PromptKey::LookupWW0,
        1 => wife_i18n::PromptKey::LookupWW1,
        2 => wife_i18n::PromptKey::LookupWW2,
        3 => wife_i18n::PromptKey::LookupWW3,
        45 | 48 => wife_i18n::PromptKey::LookupWW45,
        51 | 53 | 55 => wife_i18n::PromptKey::LookupWW51,
        56 | 57 => wife_i18n::PromptKey::LookupWW56,
        61 => wife_i18n::PromptKey::LookupWW61,
        63 => wife_i18n::PromptKey::LookupWW63,
        65 => wife_i18n::PromptKey::LookupWW65,
        66 | 67 => wife_i18n::PromptKey::LookupWW66,
        71 => wife_i18n::PromptKey::LookupWW71,
        73 => wife_i18n::PromptKey::LookupWW73,
        75 => wife_i18n::PromptKey::LookupWW75,
        77 => wife_i18n::PromptKey::LookupWW77,
        80 | 81 => wife_i18n::PromptKey::LookupWW80,
        82 => wife_i18n::PromptKey::LookupWW82,
        85 | 86 => wife_i18n::PromptKey::LookupWW85,
        95 => wife_i18n::PromptKey::LookupWW95,
        96 | 99 => wife_i18n::PromptKey::LookupWW96,
        _ => wife_i18n::PromptKey::LookupWWUnk,
    };
    wife_i18n::global().her().text(key).into_string()
}

pub fn format_weather_line(city: &str, day: &str, daily: &Value, hourly_probs: &[i64]) -> Result<String> {
    let Some(idx) = DAYS.iter().position(|&d| d == day) else {
        bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcLookupBadDay));
    };
    let code = daily["weather_code"][idx].as_i64().with_context(|| wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcLookupNoCode).into_string())?;
    let t_min = daily["temperature_2m_min"][idx].as_f64().with_context(|| wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcLookupNoMin).into_string())?.round() as i64;
    let t_max = daily["temperature_2m_max"][idx].as_f64().with_context(|| wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcLookupNoMax).into_string())?.round() as i64;
    anyhow::ensure!(t_min <= t_max, "{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcLookupBadTemp));

    let day_slice = &hourly_probs[(idx * 24).min(hourly_probs.len())..((idx + 1) * 24).min(hourly_probs.len())];
    let mut rainy = Vec::new();
    let her = wife_i18n::global().her();
    for &(key, s, e) in PARTS {
        let max_p = day_slice.get(s.min(day_slice.len())..e.min(day_slice.len()))
            .and_then(|sl| sl.iter().copied().max())
            .unwrap_or(0);
        if max_p >= RAINY_THRESHOLD {
            rainy.push(her.text(key).into_string());
        }
    }
    let max_rain = day_slice.iter().skip(6).copied().max().unwrap_or(0);
    let day_label = her.text(match idx {
        0 => wife_i18n::PromptKey::LookupWDToday,
        1 => wife_i18n::PromptKey::LookupWDTomorrow,
        _ => wife_i18n::PromptKey::LookupWDDayAfter,
    });
    let base = format!("{city} {day_label}: {}, {t_min}-{t_max}C", sky_text(code));
    if day_slice.len() != 24 || day_slice.iter().skip(6).any(|v| !(0..=100).contains(v)) {
        Ok(base)
    } else if rainy.is_empty() {
        Ok(her.fmt_lookup_w_no_rain(&base).into_string())
    } else {
        Ok(her.fmt_lookup_w_rain(&base, &rainy.join(" / "), max_rain as u32).into_string())
    }
}

pub struct LookupClient {
    http: reqwest::Client,
}

impl Default for LookupClient {
    fn default() -> Self {
        Self::new()
    }
}

impl LookupClient {
    pub fn new() -> Self {
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(15))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self { http }
    }

    pub async fn weather_by_coords(
        &self,
        lat: f64,
        lon: f64,
        display_name: &str,
        day: &str,
    ) -> Result<String> {
        if !UserLocation::is_valid_coords(lat, lon) {
            bail!("{}", wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcLookupBadCoords));
        }
        let lat_s = lat.to_string();
        let lon_s = lon.to_string();
        let forecast: Value = self
            .http
            .get("https://api.open-meteo.com/v1/forecast")
            .query(&[
                ("latitude", lat_s.as_str()),
                ("longitude", lon_s.as_str()),
                ("timezone", "auto"),
                ("forecast_days", "3"),
                ("daily", "weather_code,temperature_2m_max,temperature_2m_min"),
                ("hourly", "precipitation_probability"),
            ])
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;

        let daily = forecast.get("daily").cloned().unwrap_or(Value::Null);
        let probs: Vec<i64> = forecast
            .pointer("/hourly/precipitation_probability")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().map(|x| x.as_i64().unwrap_or(-1)).collect())
            .unwrap_or_default();

        let local_fb = wife_i18n::global().her().text(wife_i18n::PromptKey::LookupWLocal).into_string();
        let label = if display_name.trim().is_empty() {
            local_fb.as_str()
        } else {
            display_name.trim()
        };
        format_weather_line(label, day, &daily, &probs)
    }

    pub async fn weather(&self, city: &str, day: &str) -> Result<String> {
        self.weather_for_lang(city, day, wife_i18n::global().her().lang()).await
    }

    pub async fn weather_for_lang(&self, city: &str, day: &str, lang: wife_i18n::Lang) -> Result<String> {
        let (_, om_lang) = geo_codes_for_lang(lang);
        let geo: Value = self
            .http
            .get("https://geocoding-api.open-meteo.com/v1/search")
            .query(&[("name", city), ("count", "1"), ("language", om_lang)])
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let Some(place) = geo.get("results").and_then(|v| v.as_array()).and_then(|a| a.first()) else {
            bail!("{}", wife_i18n::his().fmt_error_svc_lookup_city_missing(city));
        };
        let name = place.get("name").and_then(|v| v.as_str()).unwrap_or(city);
        let lat = place["latitude"].as_f64().with_context(|| wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcLookupNoLat).into_string())?;
        let lon = place["longitude"].as_f64().with_context(|| wife_i18n::his().error(wife_i18n::ErrKey::ErrorSvcLookupNoLon).into_string())?;
        self.weather_by_coords(lat, lon, name, day).await
    }
}

pub async fn fetch_weather(city: &str, day: &str) -> Result<String> {
    LookupClient::new().weather(city, day).await
}

pub async fn fetch_weather_by_coords(
    lat: f64,
    lon: f64,
    display_name: &str,
    day: &str,
) -> Result<String> {
    LookupClient::new()
        .weather_by_coords(lat, lon, display_name, day)
        .await
}

/// Parses OpenAI-compatible (`/v1/models` `data[].id`) or Gemini-style (`models[].name`) model lists.
pub fn parse_discovered_models(payload: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(arr) = payload.get("data").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(id) = item.get("id").and_then(|v| v.as_str()).map(str::trim) {
                if !id.is_empty() {
                    out.push(id.to_string());
                }
            }
        }
    }
    if out.is_empty() {
        if let Some(arr) = payload.get("models").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(name) = item
                    .get("id")
                    .or_else(|| item.get("name"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                {
                    let clean = name.strip_prefix("models/").unwrap_or(name);
                    if !clean.is_empty() {
                        out.push(clean.to_string());
                    }
                }
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Discovers live available model IDs from an OpenAI-compatible `/v1/models` endpoint.
pub async fn discover_cloud_models(
    base_url: &str,
    api_key: Option<&str>,
) -> Result<Vec<String>> {
    let base = base_url.trim().trim_end_matches('/');
    if base.is_empty() {
        bail!("cloud base_url is empty");
    }
    let url = if base.ends_with("/models") {
        base.to_string()
    } else {
        format!("{base}/models")
    };
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()?;
    let mut req = client.get(&url);
    if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
        req = req.bearer_auth(key);
        req = req.header("x-api-key", key);
    }
    let val: Value = req.send().await?.error_for_status()?.json().await?;
    Ok(parse_discovered_models(&val))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn temp_location_path(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "wife_loc_{}_{}_{}",
            tag,
            std::process::id(),
            rand::random::<u32>()
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir.join("user_location.json")
    }

    #[test]
    fn test_display_place_and_local_placeholder() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/lookup_cjk.json")).unwrap();
        let s = |k: &str| fx[k].as_str().unwrap();
        let hz = UserLocation {
            lat: 30.2741,
            lon: 120.1551,
            city: s("hz_city").into(),
            district: s("hz_district").into(),
            admin_area: s("zj_admin").into(),
            country: s("cn_country").into(),
            source: "mobile_gps".into(),
            updated_at: 1000,
        };
        assert_eq!(hz.display_place(), s("hz_display"));

        // Direct-controlled municipality duplicate must not repeat twice.
        let bj_dup = UserLocation {
            city: s("bj_city").into(),
            district: s("bj_city").into(),
            admin_area: s("bj_city").into(),
            ..hz.clone()
        };
        assert_eq!(bj_dup.display_place(), s("bj_city"));

        // Fallback to admin_area when city/district are empty.
        let fallback_admin = UserLocation {
            city: "".into(),
            district: "".into(),
            admin_area: s("zj_admin").into(),
            ..hz.clone()
        };
        assert_eq!(fallback_admin.display_place(), s("zj_admin"));

        for ph in ["", "  ", "local", "HERE", "Current"] {
            assert!(is_local_city_placeholder(ph), "expected placeholder: {ph}");
        }
        for real in [s("hz_short"), s("tokyo"), s("bj_city"), "New York"] {
            assert!(!is_local_city_placeholder(real), "unexpected placeholder: {real}");
        }
    }

    #[test]
    fn test_user_location_store_persistence_priority_and_city_change() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/lookup_cjk.json")).unwrap();
        let s = |k: &str| fx[k].as_str().unwrap();
        let path = temp_location_path("store");
        let now = now_unix_secs();
        let store = UserLocationStore::load_or_new(path.clone());
        assert!(store.current().is_none());
        assert!(store.needs_pc_startup_refresh_at(now));

        // 1. PC fallback write and persistence.
        store.update_from_pc_fallback_at(
            UserLocation {
                lat: 30.27,
                lon: 120.15,
                city: s("hz_short").into(),
                district: "".into(),
                admin_area: s("zj_admin").into(),
                country: s("cn_country").into(),
                source: "pc_ip".into(),
                updated_at: now - 600,
            },
            now,
        );
        assert_eq!(store.current().as_ref().unwrap().source, "pc_ip");
        assert!(!store.needs_pc_startup_refresh_at(now));

        // 2. Mobile GPS overrides PC fallback; same city via proximity stays silent.
        let notice_same = store.update_from_mobile(UserLocation {
            lat: 30.26,
            lon: 120.16,
            city: s("hz_city").into(),
            district: s("hz_district").into(),
            admin_area: s("zj_admin").into(),
            country: s("cn_country").into(),
            source: "mobile_gps".into(),
            updated_at: now - 100,
        });
        assert!(notice_same.is_none(), "same city move must stay silent: {notice_same:?}");
        assert_eq!(store.current().as_ref().unwrap().source, "mobile_gps");
        assert_eq!(store.current().as_ref().unwrap().display_place(), s("hz_display"));

        // 3. Fresh (<24h) mobile GPS is not overwritten by PC IP fallback.
        store.update_from_pc_fallback_at(
            UserLocation {
                lat: 31.23,
                lon: 121.47,
                city: s("sh_city").into(),
                district: "".into(),
                admin_area: s("sh_city").into(),
                country: s("cn_country").into(),
                source: "pc_ip".into(),
                updated_at: now,
            },
            now,
        );
        assert_eq!(store.current().as_ref().unwrap().source, "mobile_gps");
        assert_eq!(store.current().as_ref().unwrap().city, s("hz_city"));

        // 4. After 24h, PC IP fallback may overwrite.
        store.update_from_pc_fallback_at(
            UserLocation {
                lat: 31.23,
                lon: 121.47,
                city: s("sh_city").into(),
                district: "".into(),
                admin_area: s("sh_city").into(),
                country: s("cn_country").into(),
                source: "pc_ip".into(),
                updated_at: now + MOBILE_GPS_FRESH_SECS + 10,
            },
            now + MOBILE_GPS_FRESH_SECS + 10,
        );
        assert_eq!(store.current().as_ref().unwrap().source, "pc_ip");
        assert_eq!(store.current().as_ref().unwrap().city, s("sh_city"));

        // 5. Cross-city mobile move returns notice and persists atomically for reload.
        let notice_moved = store.update_from_mobile(UserLocation {
            lat: 39.9042,
            lon: 116.4074,
            city: s("bj_city").into(),
            district: s("bj_haidian").into(),
            admin_area: s("bj_city").into(),
            country: s("cn_country").into(),
            source: "mobile_gps".into(),
            updated_at: now,
        });
        let expected_notice = wife_i18n::global()
            .her()
            .fmt_lookup_w_arrived(&format!("{}{}", s("bj_city"), s("bj_haidian")))
            .into_string();
        assert_eq!(notice_moved.as_deref(), Some(expected_notice.as_str()));

        // Intra-city move stays silent.
        let notice_same_bj = store.update_from_mobile(UserLocation {
            lat: 39.9219,
            lon: 116.4435,
            city: s("bj_city").into(),
            district: s("bj_chaoyang").into(),
            admin_area: s("bj_city").into(),
            country: s("cn_country").into(),
            source: "mobile_gps".into(),
            updated_at: now + 60,
        });
        assert!(notice_same_bj.is_none());

        // Reload reads persisted value, but weather access is denied when location is disabled.
        let reloaded = UserLocationStore::load_or_new(path.clone());
        assert!(reloaded.resolve_for_weather(false).is_none());
        let cur = reloaded.current().expect("reloaded location");
        assert_eq!(cur.display_place(), s("bj_chaoyang_display"));
        assert_eq!(cur.source, "mobile_gps");

        if let Some(parent) = path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }

    #[test]
    fn forecast_missing_values_do_not_become_zero_or_dry() {
        assert!(format_weather_line("A", "today", &Value::Null, &[]).is_err());
        let forecast = json!({"weather_code":[0],"temperature_2m_min":[0.0],"temperature_2m_max":[4.0]});
        let mut probs = vec![0; 24];
        assert!(format_weather_line("A", "today", &forecast, &probs).unwrap().contains("0-4C"));
        probs[10] = -1;
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/lookup_cjk.json")).unwrap();
        assert!(!format_weather_line("A", "today", &forecast, &probs).unwrap().contains(fx["no_rain_text"].as_str().unwrap()));
    }

    #[test]
    fn test_ip_location_parsers() {
        let fx: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/lookup_cjk.json")).unwrap();
        let s = |k: &str| fx[k].as_str().unwrap();
        let ip_api = parse_ip_api_location(
            &json!({
                "status": "success",
                "country": s("cn_country"),
                "regionName": s("zj_admin"),
                "city": s("hz_city"),
                "lat": 30.2741,
                "lon": 120.1551
            }),
            12345,
        )
        .unwrap();
        assert_eq!(ip_api.source, "pc_ip");
        assert_eq!(ip_api.city, s("hz_city"));
        assert_eq!(ip_api.admin_area, s("zj_admin"));

        let ipwho = parse_ipwho_location(
            &json!({
                "success": true,
                "country": "Japan",
                "region": "Tokyo",
                "city": "Tokyo",
                "latitude": 35.6762,
                "longitude": 139.6503
            }),
            12345,
        )
        .unwrap();
        assert_eq!(ipwho.source, "pc_ip");
        assert_eq!(ipwho.city, "Tokyo");

        assert!(parse_ip_api_location(
            &json!({"status": "success", "lat": 120.0, "lon": 10.0}),
            12345
        )
        .is_err());
    }

    #[test]
    fn test_geo_language_mapping_and_home_geofence() {
        assert_eq!(geo_codes_for_lang(wife_i18n::Lang::Zh), ("zh-CN", "zh"));
        assert_eq!(geo_codes_for_lang(wife_i18n::Lang::Ja), ("ja", "ja"));
        assert_eq!(geo_codes_for_lang(wife_i18n::Lang::En), ("en", "en"));

        let path = temp_location_path("geofence");
        let now = now_unix_secs();
        let store = UserLocationStore::load_or_new(path.clone());
        store.set_home_anchor(Some(HomeAnchor {
            lat: 35.6762,
            lon: 139.6503,
            radius_m: 300.0,
            city: "Tokyo".into(),
            label: "Home".into(),
        }));

        // Initial sample inside home establishes state without firing a spurious transition.
        let ev0 = store.update_from_mobile_event(UserLocation {
            lat: 35.6765,
            lon: 139.6504,
            city: "Tokyo".into(),
            district: "Shibuya".into(),
            admin_area: "Tokyo".into(),
            country: "Japan".into(),
            source: "mobile_gps".into(),
            updated_at: now - 300,
        });
        assert_eq!(ev0, None);
        assert_eq!(store.is_at_home(), Some(true));

        // Moving 2 km away triggers LeftHome even within the same city.
        let ev1 = store.update_from_mobile_event(UserLocation {
            lat: 35.6950,
            lon: 139.6503,
            city: "Tokyo".into(),
            district: "Shinjuku".into(),
            admin_area: "Tokyo".into(),
            country: "Japan".into(),
            source: "mobile_gps".into(),
            updated_at: now - 200,
        });
        assert_eq!(ev1, Some(GeofenceTransition::LeftHome));
        assert_eq!(store.is_at_home(), Some(false));

        // Returning within 300 m triggers ArrivedHome.
        let ev2 = store.update_from_mobile_event(UserLocation {
            lat: 35.6763,
            lon: 139.6502,
            city: "Tokyo".into(),
            district: "Shibuya".into(),
            admin_area: "Tokyo".into(),
            country: "Japan".into(),
            source: "mobile_gps".into(),
            updated_at: now - 100,
        });
        assert_eq!(ev2, Some(GeofenceTransition::ArrivedHome));
        assert_eq!(store.is_at_home(), Some(true));

        if let Some(parent) = path.parent() {
            let _ = std::fs::remove_dir_all(parent);
        }
    }
}
