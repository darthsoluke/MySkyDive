//! A single arbiter owns admission, cancellation and terminal delivery.
use anyhow::Result;
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    future::Future,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader},
    sync::mpsc,
    task::{AbortHandle, JoinSet},
};

pub(super) struct Progress(Option<(u64, mpsc::Sender<(u64, Value)>)>);
impl Progress {
    pub(super) fn send(&self, phase: &'static str) {
        if let Some((id, tx)) = &self.0 {
            let _ = tx.try_send((*id, json!({"type": phase})));
        }
    }
    pub(super) fn emit_action(&self, index: usize, action: Value, ms: u128) {
        if let Some((id, tx)) = &self.0 {
            let _ = tx.try_send((
                *id,
                json!({"type": "action_delta", "index": index, "action": action, "ms": ms}),
            ));
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
    Foreground,
    Speculative,
    Metadata,
}
struct Active {
    slot: Slot,
    meta: Value,
    task: AbortHandle,
}
type Out = mpsc::Sender<Value>;
type Registry = HashMap<u64, Active>;

async fn cancel(active: &mut Registry, id: u64, out: &Out) -> Result<()> {
    if let Some(mut job) = active.remove(&id) {
        job.task.abort();
        job.meta["type"] = json!("cancelled");
        out.send(job.meta).await?;
    }
    Ok(())
}

async fn writer(mut rx: mpsc::Receiver<Value>, mut output: impl AsyncWrite + Unpin) -> Result<()> {
    while let Some(msg) = rx.recv().await {
        let mut bytes = serde_json::to_vec(&msg)?;
        bytes.push(b'\n');
        output.write_all(&bytes).await?;
        output.flush().await?;
    }
    Ok(())
}
pub(super) async fn serve_io<R, W, F, T>(reader: R, output: W, run: F) -> Result<()>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
    F: Fn(u64, Value, Progress) -> T,
    T: Future<Output = Result<Value>> + Send + 'static,
{
    let (out, rx) = mpsc::channel(64);
    tokio::try_join!(dispatch(reader, out, run), writer(rx, output))?;
    Ok(())
}

async fn dispatch<F, T>(reader: impl AsyncRead + Unpin, out: Out, run: F) -> Result<()>
where
    F: Fn(u64, Value, Progress) -> T,
    T: Future<Output = Result<Value>> + Send + 'static,
{
    enum Event {
        Notify(u64, Value),
        Done(std::result::Result<(u64, Result<Value>), tokio::task::JoinError>),
        Input(Option<String>),
    }
    let mut lines = BufReader::new(reader).lines();
    let mut jobs = JoinSet::<(u64, Result<Value>)>::new();
    let mut active = Registry::new();
    // Compact the usual consecutive Qt ids, retaining gaps for unordered callers.
    let mut next_id = 1_u64;
    let mut seen = HashSet::new();
    let (progress, mut events) = mpsc::channel(64);
    let mut eof = false;
    while !eof || !jobs.is_empty() {
        let event = tokio::select! {
            biased;
            Some((id, payload)) = events.recv() => Event::Notify(id, payload),
            Some(done) = jobs.join_next(), if !jobs.is_empty() => Event::Done(done),
            line = lines.next_line(), if !eof => Event::Input(line?),
        };
        match event {
            Event::Notify(id, mut payload) => {
                if let Some(job) = active.get(&id) {
                    if let (Value::Object(meta), Value::Object(obj)) = (&job.meta, &mut payload) {
                        for (k, v) in meta {
                            obj.insert(k.clone(), v.clone());
                        }
                    }
                    out.send(payload).await?;
                }
            }
            Event::Done(done) => {
                let (id, result) = match done {
                    Ok(pair) => pair,
                    Err(err) => {
                        let Some((&id, _)) = active.iter().find(|(_, a)| a.task.id() == err.id())
                        else {
                            continue;
                        };
                        (id, Err(anyhow::anyhow!("规划任务异常退出")))
                    }
                };
                let Some(job) = active.remove(&id) else {
                    continue;
                };
                let mut msg = match result {
                    Ok(Value::Object(mut fields)) => {
                        fields.insert("type".into(), json!("result"));
                        Value::Object(fields)
                    }
                    Ok(_) => json!({"type":"error","error":"无效响应"}),
                    Err(e) => json!({"type":"error","error":e.to_string()}),
                };
                if let Value::Object(meta) = job.meta {
                    for (key, value) in meta {
                        msg[key] = value;
                    }
                }
                out.send(msg).await?;
            }
            Event::Input(None) => eof = true,
            Event::Input(Some(line)) => {
                let Ok(input) = serde_json::from_str::<Value>(&line) else {
                    out.send(json!({"id":null,"type":"error","error":"请求 JSON 无效"}))
                        .await?;
                    continue;
                };
                let Some(id) = input["id"].as_u64() else {
                    out.send(json!({"id":null,"type":"error","error":"请求缺少 id"}))
                        .await?;
                    continue;
                };
                if (id != 0 && id < next_id) || !seen.insert(id) {
                    // A diagnostic must not terminate the original caller.
                    out.send(
                        json!({"id":null,"type":"error","duplicate_id":id,"error":"重复请求编号"}),
                    )
                    .await?;
                    continue;
                }
                while next_id < u64::MAX && seen.remove(&next_id) {
                    next_id += 1;
                }
                let mut meta = json!({"id":id});
                for k in [
                    "session_id",
                    "epoch",
                    "kind",
                    "observation_seq",
                    "action_id",
                ] {
                    if let Some(field) = input.get(k) {
                        meta[k] = field.clone();
                    }
                }
                let op = input.get("op").map_or(Some("plan"), Value::as_str);
                if op == Some("cancel") {
                    if let Some(target) = input["target_id"].as_u64() {
                        meta["type"] = json!("cancel_ack");
                        meta["target_id"] = json!(target);
                        meta["accepted"] = json!(active.contains_key(&target));
                        out.send(meta).await?;
                        cancel(&mut active, target, &out).await?;
                    } else {
                        meta["type"] = json!("error");
                        meta["error"] = json!("缺少 target_id");
                        out.send(meta).await?;
                    }
                    continue;
                }
                let kind = input.get("kind").map_or(Some(""), Value::as_str);
                let slot = match (op, kind) {
                    (Some("models" | "providers" | "validate_plan"), Some("" | "metadata")) => {
                        Slot::Metadata
                    }
                    (Some("plan" | "stream_step"), Some("" | "foreground")) => Slot::Foreground,
                    (Some("plan"), Some("speculative")) => Slot::Speculative,
                    _ => {
                        meta["type"] = json!("error");
                        meta["error"] = json!("未知请求类型");
                        out.send(meta).await?;
                        continue;
                    }
                };
                if slot == Slot::Foreground {
                    let obsolete: Vec<_> = active
                        .iter()
                        .filter(|(_, a)| {
                            a.slot == Slot::Foreground
                                || (a.slot == Slot::Speculative
                                    && (a.meta["session_id"] != meta["session_id"]
                                        || a.meta["epoch"] != meta["epoch"]))
                        })
                        .map(|(&k, _)| k)
                        .collect();
                    for key in obsolete {
                        cancel(&mut active, key, &out).await?;
                    }
                } else if active.values().any(|a| a.slot == slot) {
                    meta["type"] = json!("error");
                    meta["error"] = json!("请求槽位忙");
                    out.send(meta).await?;
                    continue;
                }
                let notify = matches!(input["op"].as_str(), Some("plan" | "stream_step"))
                    && input["events"] == true;
                if notify {
                    let mut ack = meta.clone();
                    ack["type"] = json!("accepted");
                    out.send(ack).await?;
                }
                let future = run(id, input, Progress(notify.then(|| (id, progress.clone()))));
                let task = jobs.spawn(async move { (id, future.await) });
                active.insert(id, Active { slot, meta, task });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    async fn simulate(id: u64, input: Value, progress: Progress) -> Result<Value> {
        progress.send("waiting_model");
        if let Some(ms) = input["delay"].as_u64() {
            tokio::time::sleep(Duration::from_millis(ms)).await;
        } else {
            tokio::task::yield_now().await;
        }
        progress.send("streaming");
        Ok(json!({"id":id,"plan":[]}))
    }

    async fn replies(lines: &str) -> Vec<Value> {
        let mut buf = Vec::new();
        tokio::time::timeout(
            Duration::from_secs(5),
            serve_io(lines.as_bytes(), &mut buf, simulate),
        )
        .await
        .unwrap()
        .unwrap();
        std::str::from_utf8(&buf)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[tokio::test]
    async fn parallel_slots_and_eof() {
        let rows=replies(r#"{"id":1,"op":"plan","kind":"foreground","delay":90,"epoch":2,"session_id":"a","action_id":7,"observation_seq":91,"events":true}
{"id":2,"op":"plan","kind":"speculative","delay":10,"epoch":2,"session_id":"a"}
{"id":3,"op":"models","delay":30}
{"id":4,"op":"providers"}
{"id":5,"op":"plan","kind":"speculative"}"#).await;
        let result: Vec<_> = rows
            .iter()
            .filter(|r| r["type"] == "result")
            .map(|r| r["id"].as_u64().unwrap())
            .collect();
        assert_eq!(result.len(), 3);
        assert_eq!(result.last(), Some(&1));
        for id in [4, 5] {
            assert!(rows.iter().any(|r| r["id"] == id && r["type"] == "error"));
        }
        let types: Vec<_> = rows
            .iter()
            .filter(|r| r["id"] == 1)
            .map(|r| r["type"].as_str().unwrap())
            .collect();
        assert_eq!(types, ["accepted", "waiting_model", "streaming", "result"]);
        let last = rows.last().unwrap();
        assert_eq!(last["session_id"], "a");
        assert_eq!(last["observation_seq"], 91);
        assert_eq!(last["epoch"], 2);
        assert_eq!(last["action_id"], 7);
        let old = replies(r#"{"id":1,"events":true}"#).await;
        assert_eq!(old.len(), 1);
        assert_eq!(old[0]["plan"], json!([]));
    }
    #[tokio::test]
    async fn invalid_duplicate_and_repeated_cancel() {
        let rows = replies(
            r#"not-json
{"id":7,"delay":10000,"epoch":9}
{"id":7}
{"id":8,"op":"cancel","target_id":7}
{"id":9,"op":"cancel","target_id":7}
{"id":10,"op":"cancel","target_id":333}
{"id":11,"op":"cancel"}"#,
        )
        .await;
        assert_eq!(rows.len(), 7);
        assert_eq!(rows[0]["type"], "error");
        assert_eq!(rows[1]["duplicate_id"], 7);
        assert!(rows[1]["id"].is_null());
        assert_eq!(rows[2]["accepted"], true);
        assert_eq!(rows[3], json!({"type":"cancelled","id":7,"epoch":9}));
        assert_eq!(rows[4]["accepted"], false);
        assert_eq!(rows[5]["accepted"], false);
        assert_eq!(rows[6]["type"], "error");
    }
    #[tokio::test]
    async fn new_epoch_preempts_only_obsolete_plans() {
        let rows = replies(
            r#"{"id":1,"op":"plan","epoch":2,"delay":10000}
{"id":2,"op":"plan","epoch":2,"kind":"speculative","delay":10000}
{"id":3,"op":"models","delay":20}
{"id":4,"op":"plan","epoch":3}"#,
        )
        .await;
        assert_eq!(rows.len(), 4);
        for r in rows {
            assert_eq!(
                r["type"],
                if r["id"].as_u64().unwrap() < 3 {
                    "cancelled"
                } else {
                    "result"
                }
            );
        }
    }
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn thousand_completion_cancel_races() {
        let (reader, mut input) = tokio::io::duplex(4096);
        let (output, reader_out) = tokio::io::duplex(4096);
        let task = tokio::spawn(serve_io(reader, output, simulate));
        let mut lines = BufReader::new(reader_out).lines();
        let mut cancelled = 0;
        for i in 0..1000 {
            let id = 2 * i;
            let plan = json!({"id":id,"op":"plan"});
            let cancel = json!({"id":id+1,"op":"cancel","target_id":id});
            input
                .write_all(format!("{plan}\n").as_bytes())
                .await
                .unwrap();
            if i % 10 == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            input
                .write_all(format!("{cancel}\n").as_bytes())
                .await
                .unwrap();
            let mut pair = Vec::new();
            for _ in 0..2 {
                let line = tokio::time::timeout(Duration::from_secs(2), lines.next_line())
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                pair.push(serde_json::from_str::<Value>(&line).unwrap());
            }
            pair.sort_by_key(|v| v["id"].as_u64());
            assert_eq!(pair[0]["id"], id);
            assert_eq!(pair[1]["id"], id + 1);
            assert_eq!(pair[1]["type"], "cancel_ack");
            if pair[1]["accepted"] == true {
                cancelled += 1;
                assert_eq!(pair[0]["type"], "cancelled");
            } else {
                assert_eq!(pair[0]["type"], "result");
            }
        }
        assert!(cancelled > 0 && cancelled < 1000);
        drop(input);
        assert!(lines.next_line().await.unwrap().is_none());
        task.await.unwrap().unwrap();
    }
}
