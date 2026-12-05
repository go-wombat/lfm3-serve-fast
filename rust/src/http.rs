use super::{chat::MODEL, gpu::LIMIT, Result};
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
type Job = (Value, Reply);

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

async fn route(req: Request<Incoming>, jobs: mpsc::Sender<Job>) -> Result<HttpResponse> {
    match (req.method().as_str(), req.uri().path()) {
        ("GET", "/health") => {
            return Ok(json_response(
                200,
                json!({"status":"ok","engine":"lfm3-rust","context":LIMIT,"slots":1}),
            ))
        }
        ("GET", "/v1/models") => {
            return Ok(json_response(
                200,
                json!({"object":"list","data":[{"id":MODEL,"object":"model","owned_by":"LiquidAI"}]}),
            ))
        }
        ("POST", "/v1/chat/completions") => (),
        _ => return Ok(json_response(404, json!({"error":"unknown endpoint"}))),
    }
    let bytes = req.into_body().collect().await?.to_bytes();
    let data = match serde_json::from_slice(&bytes) {
        Ok(data) => data,
        Err(e) => {
            return Ok(json_response(
                400,
                json!({"error":{"message":e.to_string()}}),
            ))
        }
    };
    let (tx, rx) = oneshot::channel();
    jobs.send((data, tx)).await.map_err(|_| "worker stopped")?;
    Ok(rx.await?)
}

// Keep CUDA on its owning thread. Network I/O continues during generation.
pub fn serve(addr: &str, mut handle: impl FnMut(Value, Reply) -> Result<()>) -> Result<()> {
    let listener = std::net::TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .build()?;
    let (jobs, mut queue) = mpsc::channel::<Job>(16);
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
                    let service = service_fn(move |req| route(req, jobs.clone()));
                    let _ = http1::Builder::new()
                        .serve_connection(TokioIo::new(socket), service)
                        .await;
                });
            }
        })
    });
    eprintln!("LFM3 ready on {addr}");
    while let Some((data, tx)) = queue.blocking_recv() {
        if !tx.is_closed() {
            if let Err(e) = handle(data, tx) {
                eprintln!("{e}");
            }
        }
    }
    network.join().map_err(|_| "HTTP thread panicked")?
}
