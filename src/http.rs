use super::Result;
use http_body_util::{combinators::UnsyncBoxBody, BodyExt, Full};
use hyper::{
    body::{Body, Bytes, Frame, Incoming},
    server::conn::http1,
    service::service_fn,
    Request, Response,
};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use std::{
    convert::Infallible,
    pin::Pin,
    task::{Context, Poll},
};
use tokio::sync::{mpsc, oneshot};

type HttpResponse = Response<UnsyncBoxBody<Bytes, Infallible>>;
pub type Reply = oneshot::Sender<HttpResponse>;
pub enum Input {
    Chat(Value),
    Live(mpsc::Receiver<Result<Bytes>>, bool),
}
type Job = (Input, Reply);

pub fn wants(d: &Value, modality: &str) -> bool {
    d["modalities"]
        .as_array()
        .is_some_and(|m| m.iter().any(|v| v == modality))
}
pub fn token_limit(d: &Value) -> Option<&Value> {
    d.get("max_completion_tokens")
        .or_else(|| d.get("max_tokens"))
}

pub struct Jobs {
    queue: mpsc::Receiver<Job>,
    held: Option<Job>,
}
impl Jobs {
    // Leave long or streaming work in FIFO order. Only short, text-output
    // requests can borrow the GPU between speech frames.
    pub fn short(&mut self) -> Option<(Value, Reply)> {
        if self.held.is_some() {
            return None;
        }
        let job = self.queue.try_recv().ok()?;
        match job {
            (Input::Chat(d), tx)
                if d["stream"] != true
                    && !wants(&d, "audio")
                    && token_limit(&d)
                        .and_then(Value::as_u64)
                        .is_some_and(|n| n <= 256)
                    && !tx.is_closed() =>
            {
                Some((d, tx))
            }
            other => {
                self.held = Some(other);
                None
            }
        }
    }
}

fn json_response(status: u16, value: Value) -> HttpResponse {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(value.to_string())).boxed_unsync())
        .unwrap()
}

pub fn reply(tx: Reply, status: u16, value: Value) {
    let _ = tx.send(json_response(status, value));
}

struct Events(mpsc::Receiver<Bytes>);
impl Body for Events {
    type Data = Bytes;
    type Error = Infallible;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<std::result::Result<Frame<Bytes>, Infallible>>> {
        self.0
            .poll_recv(cx)
            .map(|item| item.map(|bytes| Ok(Frame::data(bytes))))
    }
}

pub struct Stream(mpsc::Sender<Bytes>);
impl Stream {
    pub fn start(tx: Reply) -> Result<Self> {
        let (send, recv) = mpsc::channel(16);
        let response = Response::builder()
            .header("content-type", "text/event-stream")
            .header("cache-control", "no-cache")
            .body(Events(recv).boxed_unsync())?;
        tx.send(response).map_err(|_| "client disconnected")?;
        Ok(Self(send))
    }
    pub fn event(&self, data: &str) -> Result<()> {
        self.0
            .blocking_send(Bytes::from(format!("data: {data}\n\n")))?;
        Ok(())
    }
}

async fn route(
    req: Request<Incoming>,
    jobs: mpsc::Sender<Job>,
    model: (&'static str, usize),
) -> Result<HttpResponse> {
    let path = req.uri().path();
    let liquid = model.0 == crate::audio::MODEL
        && matches!(path, "/openai/v1/models" | "/openai/v1/chat/completions");
    let path = if liquid {
        &path["/openai".len()..]
    } else {
        path
    };
    match (req.method().as_str(), path) {
        ("GET", "/health") => {
            return Ok(json_response(
                200,
                json!({"status":"ok","engine":"lfm3-rust","context":model.1,"slots":1}),
            ))
        }
        ("GET", "/v1/models") => {
            let owner = model.0.split_once('/').map_or("LiquidAI", |(org, _)| org);
            return Ok(json_response(
                200,
                json!({"object":"list","data":[{"id":model.0,"object":"model","owned_by":owner}]}),
            ));
        }
        ("POST", "/v1/chat/completions") => (),
        ("POST", path @ ("/v1/audio/transcriptions/live" | "/v1/audio/chat"))
            if model.0 == crate::audio::MODEL =>
        {
            let voice = path.ends_with("/chat");
            let (tx, rx) = oneshot::channel();
            let (send, recv) = mpsc::channel(8);
            jobs.send((Input::Live(recv, voice), tx))
                .await
                .map_err(|_| "worker stopped")?;
            let mut body = req.into_body();
            tokio::spawn(async move {
                while let Some(frame) = body.frame().await {
                    let data = match frame {
                        Ok(f) => match f.into_data() {
                            Ok(b) => Ok(b),
                            Err(_) => continue,
                        },
                        Err(e) => Err(e.into()),
                    };
                    if send.send(data).await.is_err() {
                        break;
                    }
                }
            });
            return Ok(rx.await?);
        }
        _ => return Ok(json_response(404, json!({"error":"unknown endpoint"}))),
    }
    let bytes = if model.0 == crate::audio::MODEL {
        match http_body_util::Limited::new(req.into_body(), 16 * 1024 * 1024)
            .collect()
            .await
        {
            Ok(body) => body.to_bytes(),
            Err(e) if e.is::<http_body_util::LengthLimitError>() => {
                return Ok(json_response(
                    413,
                    json!({"error":{"message":"request exceeds 16 MB"}}),
                ))
            }
            Err(e) => return Err(e.into()),
        }
    } else {
        req.into_body().collect().await?.to_bytes()
    };
    let data: Value = match serde_json::from_slice(&bytes) {
        Ok(data) => data,
        Err(e) => {
            return Ok(json_response(
                400,
                json!({"error":{"message":e.to_string()}}),
            ))
        }
    };
    if liquid && data["model"].as_str() != Some(model.0) {
        return Ok(json_response(
            400,
            json!({"error":{"message":"expected model lfm3-audio-2b"}}),
        ));
    }
    let (tx, rx) = oneshot::channel();
    jobs.send((Input::Chat(data), tx))
        .await
        .map_err(|_| "worker stopped")?;
    Ok(rx.await?)
}

// Keep CUDA on its owning thread. Network I/O continues during generation.
pub fn serve(
    addr: &str,
    model: (&'static str, usize),
    mut handle: impl FnMut(Input, Reply, &mut Jobs) -> Result<()>,
) -> Result<()> {
    let listener = std::net::TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .build()?;
    let (jobs, queue) = mpsc::channel::<Job>(16);
    let network = std::thread::spawn(move || {
        runtime.block_on(async move {
            let listener = tokio::net::TcpListener::from_std(listener)?;
            loop {
                let (socket, _) = listener.accept().await?;
                if let Err(e) = socket.set_nodelay(true) {
                    eprintln!("TCP_NODELAY failed: {e}");
                    continue;
                }
                let jobs = jobs.clone();
                tokio::spawn(async move {
                    let service = service_fn(move |req| route(req, jobs.clone(), model));
                    let _ = http1::Builder::new()
                        .serve_connection(TokioIo::new(socket), service)
                        .await;
                });
            }
        })
    });
    eprintln!("LFM3 ready on {addr}");
    let mut jobs = Jobs { queue, held: None };
    while let Some((data, tx)) = jobs.held.take().or_else(|| jobs.queue.blocking_recv()) {
        if !tx.is_closed() {
            if let Err(e) = handle(data, tx, &mut jobs) {
                eprintln!("{e}");
            }
        }
    }
    network.join().map_err(|_| "HTTP thread panicked")?
}
