use super::{live_protocol::*, live_tools::Registry};
use serde_json::json;
#[test]
fn no_credentials_or_remote_configuration() {
    for field in ["api_key", "token", "url", "proxy", "access_token"] {
        assert!(parse(&json!({"op":"live_providers",field:"secret"}).to_string()).is_none())
    }
    assert!(parse(r#"{"op":"live_event","text":"wss://example.org"}"#).is_none());
}
#[test]
fn hundred_amendments_and_interruptions() {
    let mut calls = Registry::default();
    let mut s = stamp(&json!({"live_id":"a","epoch":5,"action_id":42}));
    for i in 1..=100 {
        s["context_version"] = json!(i);
        let mut event =
            json!({"call_id":i.to_string(),"name":"amend","arguments":{"context_version":i}});
        let mut replay = event.clone();
        assert_eq!(
            calls.start(&mut event, &s).unwrap()["result"]["accepted"],
            true
        );
        assert!(calls.start(&mut replay, &s).is_none());
        assert_eq!(calls.drain().len(), 1);
        assert!(!calls.finish(&tagged(event, &s), &s));
    }
}
#[test]
fn stale_call_and_old_generation_never_commit() {
    let mut calls = Registry::default();
    let s = stamp(&json!({"live_id":"a","epoch":3,"context_version":7}));
    let mut old = json!({"call_id":"a","name":"reach","arguments":{"context_version":6}});
    assert_eq!(
        calls.start(&mut old, &s).unwrap()["result"]["accepted"],
        false
    );
    let mut call = json!({"call_id":"b","name":"reach","arguments":{"context_version":7}});
    calls.start(&mut call, &s).unwrap();
    let mut r = tagged(call, &s);
    for k in STAMP {
        let prev = r[k].take();
        assert!(!calls.finish(&r, &s));
        r[k] = prev
    }
    assert!(calls.finish(&r, &s));
    assert!(!calls.finish(&r, &s));
}

#[tokio::test]
async fn bounded_media_keeps_latest_under_load() {
    let (tx, mut rx) = tokio::sync::broadcast::channel(12);
    let (video, frames) = tokio::sync::watch::channel(0);
    for i in 1..=10000 {
        tx.send(i).unwrap();
        video.send_replace(i);
    }
    assert_eq!(*frames.borrow(), 10000);
    assert!(tx.len() <= 16);
    assert!(matches!(
        rx.recv().await,
        Err(tokio::sync::broadcast::error::RecvError::Lagged(_))
    ));
    drop(tx);
    assert_eq!(rx.recv().await.unwrap(), 9985);
}

#[test]
fn reject_cross_session_results_and_unknown_tools() {
    let mut r = Registry::default();
    let s = stamp(&json!({"live_id":"one","epoch":2,"context_version":3}));
    for name in ["desktop", "click", "shell"] {
        assert!(r
            .start(
                &mut json!({"name":name,"call_id":name,"arguments":{"context_version":3}}),
                &s
            )
            .is_none());
    }
    let mut v = tagged(
        json!({"name":"observe","call_id":"read","arguments":{"context_version":0}}),
        &s,
    );
    r.start(&mut v, &s).unwrap();
    r.cancel("read");
    assert!(!r.finish(&v, &s));
}

#[test]
fn bimanual_capability_is_explicit_and_session_scoped() {
    let v=parse(r#"{"op":"live_open","model":"gemini-4-live","live_id":"demo","capabilities":["bimanual"]}"#).unwrap();
    let state = stamp(&v);
    assert!(parse(r#"{"op":"live_event","capabilities":["bimanual"]}"#).is_none());
    assert!(parse(r#"{"op":"live_providers","capabilities":["desktop"]}"#).is_none());
    assert_eq!(capabilities(&json!({})).names().len(), 11);
    assert_eq!(capabilities(&v).names().len(), 13);
    let mut extended = Registry::new(capabilities(&v));
    let mut classic = Registry::default();
    for (id, name, args) in [
        (
            "x",
            "handoff",
            json!({"object":"bottle","from":"right","to":"left","context_version":0}),
        ),
        (
            "y",
            "move",
            json!({"x":1,"y":2,"z":100,"arm":"right","context_version":0}),
        ),
        ("z", "hold", json!({"arm":"left","context_version":0})),
    ] {
        let mut event = json!({"name":name,"call_id":id,"arguments":args});
        assert!(classic.start(&mut event, &state).is_none());
        assert_eq!(
            extended.start(&mut event, &state).unwrap()["result"]["accepted"],
            true
        );
    }
    let mut invalid = json!({"name":"handoff","call_id":"bad","arguments":{"object":"jar","from":"left","to":"left","context_version":0}});
    assert!(extended.start(&mut invalid, &state).is_none());
}

#[test]
fn physical_negotiation() {
    for (flags, count) in [
        (json!([]), 11),
        (json!(["bimanual"]), 13),
        (json!(["physical_ops"]), 19),
        (json!(["bimanual", "physical_ops"]), 21),
    ] {
        let req = parse(&json!({"op":"live_providers","capabilities":flags}).to_string()).unwrap();
        let caps = capabilities(&req);
        assert_eq!(caps.names().len(), count);
        let mut r = Registry::new(caps);
        let mut call = json!({"name":"slide","call_id":"one","arguments":{"context_version":0,"object":"dry_bench_4_top","action":"open"}});
        assert_eq!(r.start(&mut call, &stamp(&req)).is_some(), count >= 19);
    }
}
