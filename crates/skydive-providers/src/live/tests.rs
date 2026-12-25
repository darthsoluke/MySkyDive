use super::{
    protocol::{Events, Model},
    *,
};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::time::{timeout, Duration};
use tokio_tungstenite::{accept_async, tungstenite::Message};

#[test]
fn registrations_and_distinct_schemas() {
    let g = gemini_live::setup(Capabilities::default(), Some("resume-test"));
    let d = gemini_duplex::setup(Capabilities::default());
    let o = openai_realtime::setup(Capabilities::default());
    assert_eq!(g["setup"]["sessionResumption"]["handle"], "resume-test");
    assert!(g["setup"]["contextWindowCompression"]["slidingWindow"].is_object());
    assert_eq!(d["store"], false);
    assert_eq!(o["session"]["audio"]["input"]["format"]["rate"], 24000);
    for (n, list) in [
        &g["setup"]["tools"][0]["functionDeclarations"],
        &d["tools"],
        &o["session"]["tools"],
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(list.as_array().unwrap().len(), 11);
        for (i, name) in TOOLS.iter().enumerate() {
            assert_eq!(list[i]["name"], *name);
            assert_eq!(list[i]["parameters"]["required"][0], "context_version");
            if n == 0 {
                assert_eq!(list[i]["behavior"], "NON_BLOCKING")
            }
        }
    }
    assert!(gemini_duplex::encode(&json!({"op":"live_text","text":"test"})).is_empty());
    assert!(gemini_duplex::encode(&json!({"op":"live_interrupt","scope":"speech"})).is_empty());
    assert!(Model::parse("ws://example").is_err());
}
#[test]
fn openai_playback_and_deltas() {
    let mut e = Events::default();
    for _ in 0..100 {
        openai_realtime::ingest(
            &mut e,
            &json!({"type":"response.function_call_arguments.delta","name":"hold","call_id":"bad","delta":"{}"}),
        );
    }
    assert!(e.queue.is_empty());
    openai_realtime::ingest(
        &mut e,
        &json!({"type":"response.created","response":{"id":"abc"}}),
    );
    openai_realtime::ingest(
        &mut e,
        &json!({"type":"response.output_audio.delta","item_id":"audio","content_index":2,"delta":"AAAA"}),
    );
    let out = openai_realtime::encode(&mut e, &json!({"op":"live_interrupt","played_ms":73}));
    assert_eq!(out[0]["type"], "response.cancel");
    assert_eq!(out[1]["audio_end_ms"], 73);
    assert_eq!(out[1]["item_id"], "audio");
    assert_eq!(out[1]["content_index"], 2);
    openai_realtime::ingest(
        &mut e,
        &json!({"type":"response.function_call_arguments.done","response_id":"abc","name":"hold","call_id":"bad","arguments":"{}"}),
    );
    assert_eq!(e.queue.len(), 1);
}
#[test]
fn recovery_and_cancellation() {
    let mut e = Events::default();
    let mut resume = None;
    gemini_live::ingest(
        &mut e,
        &json!({"sessionResumptionUpdate":{"resumable":true,"newHandle":"new"}}),
        &mut resume,
    );
    assert_eq!(resume.as_deref(), Some("new"));
    gemini_live::ingest(
        &mut e,
        &json!({"toolCallCancellation":{"ids":["x"]}}),
        &mut resume,
    );
    gemini_live::ingest(
        &mut e,
        &json!({"toolCall":{"functionCalls":[{"id":"x","name":"slow","args":{}}]}}),
        &mut resume,
    );
    gemini_live::ingest(&mut e, &json!({"goAway":{}}), &mut resume);
    gemini_duplex::ingest(
        &mut e,
        &json!({"event_type":"interaction.requires_reconnection"}),
    );
    gemini_duplex::ingest(&mut e, &json!({"event_type":"interaction.complete"}));
    assert_eq!(e.queue.len(), 4);
    assert_eq!(e.queue[0]["type"], "tool_cancelled");
    assert_eq!(e.queue[1]["type"], "reconnecting");
    assert_eq!(e.queue[2]["type"], "reconnecting");
    assert_eq!(e.queue[3]["type"], "closed");
}
#[test]
fn bounded_call_history() {
    let mut e = Events::default();
    for n in 0..10_000 {
        e.call(&json!(n.to_string()), &json!("observe"), &json!({}));
    }
    assert!(e.queue.len() <= 256);
    assert!(e.seen.len() <= 4096);
}

async fn exercise(model: Model, caps: Capabilities) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (tcp, _) = listener.accept().await.unwrap();
        tcp.set_nodelay(true).unwrap();
        let mut s = accept_async(tcp).await.unwrap();
        macro_rules! send {
            ($v:expr) => {
                s.send(Message::Text($v.to_string().into())).await.unwrap()
            };
        }
        macro_rules! receive {
            () => {
                serde_json::from_slice::<Value>(&s.next().await.unwrap().unwrap().into_data())
                    .unwrap()
            };
        }
        if model == Model::OpenAi {
            send!(json!({"type":"session.created"}));
        }
        let setup = receive!();
        assert!(!setup.to_string().contains("desktop"));
        let declarations = match model {
            Model::OpenAi => &setup["session"]["tools"],
            Model::Gemini => &setup["setup"]["tools"][0]["functionDeclarations"],
            Model::GeminiV1 | Model::Duplex => &setup["tools"],
        };
        assert_eq!(declarations.as_array().unwrap().len(), caps.names().len());
        let reach = &declarations[3]["parameters"]["properties"];
        assert_eq!(reach["arm"].is_object(), caps.bimanual);
        let ready = match model {
            Model::OpenAi => {
                assert_eq!(setup["type"], "session.update");
                json!({"type":"session.updated"})
            }
            Model::Gemini => {
                assert_eq!(setup["setup"]["model"], "models/gemini-4-live");
                json!({"setupComplete":{}})
            }
            Model::GeminiV1 => {
                assert_eq!(setup["event_type"], "interaction.create");
                assert_eq!(setup["model"], "gemini-live-1");
                assert_eq!(setup["generation_config"]["thinking_level"], "minimal");
                json!({"event_type":"interaction.created"})
            }
            Model::Duplex => {
                assert_eq!(setup["event_type"], "interaction.create");
                json!({"event_type":"interaction.created"})
            }
        };
        send!(ready);
        assert!(receive!().to_string().contains("jpeg"));
        for i in 0..100 {
            assert!(receive!().to_string().contains("pcm"));
            let id = i.to_string();
            let name = if caps.physical_ops {
                "slide"
            } else if caps.bimanual {
                "handoff"
            } else {
                "slow"
            };
            let args = if caps.physical_ops {
                json!({"context_version":i,"object":"dry_bench_4_top","action":"open"})
            } else if caps.bimanual {
                json!({"context_version":i,"object":"jar","from":"left","to":"right"})
            } else {
                json!({"context_version":i,"speed_scale":0.4})
            };
            let (call, stop) = match model {
                Model::Gemini => (
                    json!({"toolCall":{"functionCalls":[{"id":id,"name":name,"args":args}]}}),
                    json!({"serverContent":{"interrupted":true}}),
                ),
                Model::GeminiV1 | Model::Duplex => (
                    json!({"event_type":"function_call","call_id":id,"name":name,"arguments":args}),
                    json!({"event_type":"output.interrupted"}),
                ),
                Model::OpenAi => (
                    json!({"type":"response.function_call_arguments.done","call_id":id,"name":name,"arguments":args.to_string()}),
                    json!({"type":"input_audio_buffer.speech_started"}),
                ),
            };
            send!(call);
            send!(call);
            send!(stop);
            assert!(receive!().to_string().contains("accepted"));
            if model == Model::OpenAi {
                assert_eq!(receive!()["type"], "response.create");
            }
        }
    });
    let mut session = Session::mock(model, &url, caps).await.unwrap();
    for _ in 0..2 {
        session
            .send(json!({"op":"live_frame","data":"jpeg"}))
            .await
            .unwrap();
    }
    for i in 0..100 {
        session
            .send(json!({"op":"live_audio","data":"pcm"}))
            .await
            .unwrap();
        let tool = session.recv().await.unwrap();
        assert_eq!(tool["type"], "tool_call");
        assert_eq!(tool["context_version"], i);
        assert_eq!(
            tool["name"],
            if caps.physical_ops {
                "slide"
            } else if caps.bimanual {
                "handoff"
            } else {
                "slow"
            }
        );
        session.send(json!({"op":"live_tool_result","call_id":tool["call_id"],"name":tool["name"],"result":{"accepted":true}})).await.unwrap();
        assert_eq!(session.recv().await.unwrap()["type"], "interrupted");
        session
            .send(json!({"op":"live_interrupt","scope":"speech","played_ms":0}))
            .await
            .unwrap();
    }
    server.await.unwrap();
}
#[tokio::test]
async fn gemini_loopback() {
    timeout(
        Duration::from_secs(10),
        exercise(Model::Gemini, Capabilities::default()),
    )
    .await
    .unwrap()
}
#[tokio::test]
async fn duplex_loopback() {
    timeout(
        Duration::from_secs(10),
        exercise(Model::Duplex, Capabilities::default()),
    )
    .await
    .unwrap()
}
#[tokio::test]
async fn openai_loopback() {
    timeout(
        Duration::from_secs(10),
        exercise(Model::OpenAi, Capabilities::default()),
    )
    .await
    .unwrap()
}

#[tokio::test]
async fn bimanual_negotiation_all_models() {
    let enabled = Capabilities {
        bimanual: true,
        physical_ops: false,
        duplex_control: false,
    };
    timeout(Duration::from_secs(15), async {
        tokio::join!(
            exercise(Model::OpenAi, enabled),
            exercise(Model::Gemini, enabled),
            exercise(Model::GeminiV1, enabled),
            exercise(Model::Duplex, enabled),
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn physical_models() {
    for bimanual in [false, true] {
        let caps = Capabilities {
            bimanual,
            physical_ops: true,
            duplex_control: false,
        };
        assert_eq!(caps.names().len(), if bimanual { 21 } else { 19 });
        timeout(Duration::from_secs(20), async {
            tokio::join!(
                exercise(Model::OpenAi, caps),
                exercise(Model::Gemini, caps),
                exercise(Model::GeminiV1, caps),
                exercise(Model::Duplex, caps)
            );
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn full_duplex_control_26_tools_and_v1_barge_in() {
    let caps = Capabilities {
        bimanual: true,
        physical_ops: true,
        duplex_control: true,
    };
    assert_eq!(caps.names().len(), 26);
    assert!(caps.policy().contains("NEVER call request_plan"));
    assert!(!caps.policy().contains("Ask request_plan"));
    assert!(caps.permits(
        "dual_reach",
        &json!({"context_version":1,"left_x":300,"left_y":-100,"left_z":160,"right_x":-100,"right_y":-100,"right_z":160,"allow_contact":true,"limit_n":20})
    ));
    assert!(caps.permits(
        "grip",
        &json!({"context_version":1,"arm":"left","posture":"hook","strength":1.1})
    ));
    assert!(caps.permits(
        "bimanual_move",
        &json!({"context_version":1,"direction":[0,0,1],"distance_mm":80,"squeeze_n":3.5})
    ));
    assert!(caps.permits(
        "locomote",
        &json!({"context_version":1,"forward":300,"turn":15})
    ));
    assert!(caps.permits(
        "manipulate",
        &json!({"context_version":1,"op":"transfer","object":"bottle","target":"station_c"})
    ));
    assert!(caps.permits(
        "manipulate",
        &json!({"context_version":1,"op":"pick","object":"jar","arm":"left","strategy":"power"})
    ));
    assert!(!caps.permits(
        "manipulate",
        &json!({"context_version":1,"op":"transfer","object":"bottle"})
    ));
    assert!(!caps.permits(
        "manipulate",
        &json!({"context_version":1,"op":"invalid_op","object":"bottle"})
    ));
    assert!(caps.permits(
        "manipulate",
        &json!({"context_version":1,"op":"transfer","object":"bottle","target":"station_c","arm":"right"})
    ));
    assert!(!caps.permits("grip", &json!({"context_version":1,"arm":"left"})));
    let text_barge = gemini_duplex::encode_v1(&json!({"op":"live_text","text":"左手停下右手继续"}));
    assert_eq!(text_barge[0]["event_type"], "input");
    assert_eq!(text_barge[0]["mode"], "immediate");
    timeout(Duration::from_secs(10), exercise(Model::GeminiV1, caps))
        .await
        .unwrap();
}
