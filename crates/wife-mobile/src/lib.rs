//! Pure-Rust Wife mobile transport, discovery, encrypted session, audio relay, and bridge crate.
//!
//! Bit-identical wire protocol with `mobile/ios` (Swift) and `mobile/android` (Kotlin),
//! enforcing strict transport priority `USB > Wireless > BLE` with zero runtime Python.

pub mod bencode;
pub mod ble;
pub mod bridge;
pub mod bt_pan;
pub mod config;
pub mod crypto;
pub mod dht;
pub mod link;
pub mod mail_beacon;
pub mod net;
pub mod relay;
pub mod relay_wire;
pub mod session;
pub mod store;
pub mod usbmux;
pub mod voice;

pub use bridge::{
    AudioEndpointInfo, CameraFrameInput, HostStateSnapshot, MobileBridgeConfig, MobileBridgeHandle,
    MobileBridgeService, MobileHostSink, PlaybackResult, SttResult, UserMessageInput,
    UserMessageReply,
};
pub use config::TransportConfig;
pub use link::{qr_matrix, Link, LinkCallbacks};
pub use mail_beacon::{
    decode_here_uri, decode_mail_beacon, discover_imap_srv, encode_here_uri, encode_mail_beacon,
    infer_imap_from_known_domain, infer_imap_host, BeaconHere, MailBeaconClient, MAIL_PRESETS,
};
pub use relay::{
    PathKind, Relay, RelayAudioSource, RelayCaptureFactory, RelayHostCallbacks, RelayLeaseRequest,
};
pub use relay_wire::{BleWire, MessageParts, RelayRecord, ReplayWindow, UsbWire};
pub use session::{Session, SessionCallbacks, SessionConfig, SessionDataCallbacks};
pub use store::{Device, MailConfig, Outbox, Store};
pub use voice::{MicIn, RelayOpusEncoder, SincResampler, VoiceOut};

#[cfg(test)]
mod vectors_file_tests {
    use crate::bencode::{encode as bencode_encode, BValue};
    use crate::crypto::{
        dht_key, ed25519_public, hex_decode, hex_encode, hk, seal_bytes_with_nonce, X25519Key,
    };
    use crate::dht::{secure_id, signed_payload};
    use crate::mail_beacon::{encode_here_uri_with_nonce, encode_mail_beacon_with_nonce, BeaconHere};
    use crate::session::{Session, SessionCallbacks, SessionConfig};
    use parking_lot::Mutex;
    use serde::Serialize;
    use serde_json::Value;
    use std::collections::BTreeMap;
    use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
    use std::path::PathBuf;
    use std::sync::Arc;

    #[derive(Serialize)]
    struct SayMsg {
        #[serde(rename = "type")]
        kind: &'static str,
        text: String,
    }

    #[test]
    fn matches_golden_vectors_json_byte_for_byte() {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let vectors_path = base.join("vectors.json");
        let fixtures_path = base.join("vectors_inputs.json");
        assert!(
            vectors_path.is_file(),
            "missing in-crate golden vector fixture: {}",
            vectors_path.display()
        );
        assert!(
            fixtures_path.is_file(),
            "missing in-crate golden string fixture: {}",
            fixtures_path.display()
        );
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&vectors_path).unwrap()).unwrap();
        let fx: Value = serde_json::from_str(&std::fs::read_to_string(&fixtures_path).unwrap()).unwrap();

        // 1. HKDF-SHA256
        let hk_out = hk(
            &hex_decode(v["hk"]["ikm"].as_str().unwrap()),
            &hex_decode(v["hk"]["info"].as_str().unwrap()),
            32,
        )
        .unwrap();
        assert_eq!(hex_encode(&hk_out), v["hk"]["out"].as_str().unwrap());

        // 2. ChaCha20Poly1305 sealed JSON
        let seal_key: [u8; 32] = hex_decode(v["seal"]["key"].as_str().unwrap())
            .try_into()
            .unwrap();
        let seal_nonce: [u8; 12] = hex_decode(v["seal"]["nonce"].as_str().unwrap())
            .try_into()
            .unwrap();
        let seal_aad = hex_decode(v["seal"]["aad"].as_str().unwrap());
        let seal_out = seal_bytes_with_nonce(
            &seal_key,
            v["seal"]["json"].as_str().unwrap().as_bytes(),
            &seal_aad,
            seal_nonce,
        )
        .unwrap();
        assert_eq!(hex_encode(&seal_out), v["seal"]["out"].as_str().unwrap());

        // 3. X25519 link key
        let pc_priv: [u8; 32] = hex_decode(v["link"]["pc_private"].as_str().unwrap())
            .try_into()
            .unwrap();
        let ph_priv: [u8; 32] = hex_decode(v["link"]["phone_private"].as_str().unwrap())
            .try_into()
            .unwrap();
        let secret: [u8; 32] = hex_decode(v["link"]["secret"].as_str().unwrap())
            .try_into()
            .unwrap();
        let pc = X25519Key::from_secret(pc_priv);
        let ph = X25519Key::from_secret(ph_priv);
        assert_eq!(hex_encode(&pc.public_bytes()), v["link"]["pc_public"].as_str().unwrap());
        assert_eq!(hex_encode(&ph.public_bytes()), v["link"]["phone_public"].as_str().unwrap());
        let link = pc.link_key_pc(&ph.public_bytes(), &secret).unwrap();
        assert_eq!(hex_encode(&link), v["link"]["key"].as_str().unwrap());

        // 4. DHT Ed25519 daily key, BEP-44 signed buffer & signature, BEP-42 secure_id
        let day = v["dht"]["day"].as_u64().unwrap() as u32;
        let dk = dht_key(&link, day).unwrap();
        assert_eq!(hex_encode(&ed25519_public(&dk)), v["dht"]["public"].as_str().unwrap());
        let signed = signed_payload(b"pc", 5, b"v");
        assert_eq!(hex_encode(&signed), v["dht"]["signed"].as_str().unwrap());
        assert_eq!(hex_encode(dk.sign(&signed).as_ref()), v["dht"]["signature"].as_str().unwrap());
        let mut rand_id = [0u8; 20];
        rand_id[19] = 1;
        assert_eq!(
            hex_encode(&secure_id(Ipv4Addr::new(124, 31, 75, 21), &rand_id)),
            v["dht"]["secure_id"].as_str().unwrap()
        );

        // 5. Session keys & first encrypted WC message packet
        let sid: [u8; 4] = hex_decode(v["session"]["sid"].as_str().unwrap())
            .try_into()
            .unwrap();
        let e_ph = X25519Key::from_secret(
            hex_decode(v["session"]["phone_e_private"].as_str().unwrap())
                .try_into()
                .unwrap(),
        );
        let e_pc = X25519Key::from_secret(
            hex_decode(v["session"]["pc_e_private"].as_str().unwrap())
                .try_into()
                .unwrap(),
        );
        assert_eq!(hex_encode(&e_ph.public_bytes()), v["session"]["phone_e_public"].as_str().unwrap());
        assert_eq!(hex_encode(&e_pc.public_bytes()), v["session"]["pc_e_public"].as_str().unwrap());
        let (to_pc, to_phone) = e_ph
            .session_keys(&e_pc.public_bytes(), &link, &sid, &e_ph.public_bytes(), &e_pc.public_bytes())
            .unwrap();
        assert_eq!(hex_encode(&to_pc), v["session"]["to_pc"].as_str().unwrap());
        assert_eq!(hex_encode(&to_phone), v["session"]["to_phone"].as_str().unwrap());

        let packets: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&packets);
        let sess = Session::new(
            Arc::new(move |pkt, _| sink.lock().push(pkt)),
            SessionConfig {
                sid,
                send_key: to_pc,
                recv_key: to_phone,
                ping_every: 5.0,
            },
            SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 18766)),
            SessionCallbacks::default(),
        );
        sess.send_json(&SayMsg {
            kind: "say",
            text: fx["say_hi"].as_str().unwrap().to_owned(),
        })
        .unwrap();
        assert_eq!(
            hex_encode(&packets.lock()[0]),
            v["session"]["first_message_packet"].as_str().unwrap()
        );

        // 6. Bencode
        let mut a = BTreeMap::new();
        a.insert(b"id".to_vec(), BValue::bytes(b"abc".to_vec()));
        let mut root = BTreeMap::new();
        root.insert(b"t".to_vec(), BValue::bytes(b"aa".to_vec()));
        root.insert(b"y".to_vec(), BValue::str_bytes("q"));
        root.insert(b"q".to_vec(), BValue::str_bytes("ping"));
        root.insert(b"a".to_vec(), BValue::Dict(a));
        assert_eq!(
            hex_encode(&bencode_encode(&BValue::Dict(root))),
            v["bencode"]["encoded"].as_str().unwrap()
        );

        // 7. Mail Beacon & Here URI
        let dev: [u8; 8] = hex_decode(v["beacon"]["dev"].as_str().unwrap())
            .try_into()
            .unwrap();
        let here = BeaconHere {
            name: fx["place_name"].as_str().unwrap().to_owned(),
            find: "mail".to_owned(),
            lan: Vec::new(),
            away: vec!["[2001:db8::1]:18766".to_owned()],
            t: 1_700_000_000_000,
        };
        assert_eq!(
            encode_mail_beacon_with_nonce(&link, &dev, &here, Some([5u8; 12])).unwrap(),
            v["beacon"]["mail"].as_str().unwrap()
        );
        assert_eq!(
            encode_here_uri_with_nonce(&link, &dev, &here, Some([6u8; 12])).unwrap(),
            v["beacon"]["uri"].as_str().unwrap()
        );
    }
}
