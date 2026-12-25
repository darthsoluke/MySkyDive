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
