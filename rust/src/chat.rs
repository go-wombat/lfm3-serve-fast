use super::{
    gpu::{Engine, LayerLoop, LIMIT},
    Result,
};
use minijinja::{context, Environment};
use serde_json::{json, Value};
use std::{
    io::Write,
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};
use tiny_http::{Header, Request, Response, Server};
use tokenizers::Tokenizer;
const MODEL: &str = "lfm3-1.7b";
pub struct Chat {
    tok: Tokenizer,
    env: Environment<'static>,
    engine: Engine,
}
fn layer_loop(v: &Value) -> Result<Option<LayerLoop>> {
    if v.is_null() || v == false {
        return Ok(None);
    }
    let obj = v
        .as_object()
        .ok_or("layer_loop must be an object or false")?;
    if obj
        .keys()
        .any(|k| !matches!(k.as_str(), "start" | "end" | "passes" | "scale"))
    {
        return Err("unknown layer_loop field".into());
    }
    let start = v["start"].as_u64().ok_or("expected layer_loop.start")?;
    let end = v["end"].as_u64().ok_or("expected layer_loop.end")?;
    let passes = obj
        .get("passes")
        .unwrap_or(&json!(2))
        .as_u64()
        .ok_or("expected integer passes")?;
    if start > end || end >= 23 || !(2..=8).contains(&passes) {
        return Err("expected 0 <= start <= end <= 22 and 2 <= passes <= 8".into());
    }
    let scale = match obj.get("scale") {
        Some(a) => a.as_f64().ok_or("expected numeric scale")? as f32,
        None => 1.0 / passes as f32,
    };
    if !(scale > 0.0 && scale <= 1.0) {
        return Err("expected 0 < scale <= 1".into());
    }
    Ok(Some(LayerLoop {
        start: start as usize,
        end: end as usize,
        passes: passes as usize,
        scale,
    }))
}

struct Prompt {
    looping: Option<LayerLoop>,
    ids: Vec<u32>,
    limit: usize,
    tools: Vec<Value>,
    prefix: String,
    think: bool,
}
impl Chat {
    pub fn load(model: &Path, root: &Path) -> Result<Self> {
        let tok = Tokenizer::from_file(root.join("tokenizer.json"))?;
        let template = std::fs::read_to_string(root.join("chat_template.jinja"))?
            .replace("{%- generation -%}", "")
            .replace("{%- endgeneration -%}", "");
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |s: String| -> std::result::Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    s,
                ))
            },
        );
        env.add_template_owned("chat", template)?;
        Ok(Self {
            tok,
            env,
            engine: Engine::load(model)?,
        })
    }
    fn prompt(&self, d: &Value) -> Result<Prompt> {
        if d.get("model").is_some_and(|m| m != MODEL)
            || d.get("temperature")
                .is_some_and(|v| !v.is_null() && v.as_f64() != Some(0.))
        {
            return Err("expected lfm3-1.7b and temperature 0".into());
        }
        let mut messages = d["messages"]
            .as_array()
            .filter(|v| !v.is_empty())
            .ok_or("missing messages")?
            .clone();
        for m in &mut messages {
            if let Some(calls) = m.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for c in calls {
                    if let Some(s) = c["function"]["arguments"].as_str() {
                        c["function"]["arguments"] = serde_json::from_str(s)?
                    }
                }
            }
        }
        let mut tools = d["tools"].as_array().cloned().unwrap_or_default();
        let choice = &d["tool_choice"];
        if choice == "none" {
            tools.clear()
        }
        if choice.is_object() {
            tools.retain(|t| t["function"]["name"] == choice["function"]["name"])
        }
        let forced = choice == "required" || choice.is_object();
        let think = !forced && d["chat_template_kwargs"]["enable_thinking"] == true;
        let mut prefix = String::new();
        if forced {
            if tools.is_empty() {
                return Err("missing requested tool".into());
            }
            prefix.push_str("<tool_call>\n");
            if tools.len() == 1 {
                prefix.push_str(&format!(
                    "<function={}>\n",
                    tools[0]["function"]["name"]
                        .as_str()
                        .ok_or("missing tool name")?
                ))
            }
        }
        let text=self.env.get_template("chat")?.render(context!{messages=>messages,tools=>tools,bos_token=>"<|startoftext|>",add_generation_prompt=>true,enable_thinking=>think})?+&prefix;
        let ids = self.tok.encode(text, false)?.get_ids().to_vec();
        let limit = match d
            .get("max_completion_tokens")
            .or_else(|| d.get("max_tokens"))
        {
            Some(n) => usize::try_from(n.as_u64().ok_or("invalid token limit")?)?,
            None => 1024.min(LIMIT.saturating_sub(ids.len())),
        };
        if ids.is_empty() || limit == 0 || limit > LIMIT.saturating_sub(ids.len()) {
            return Err("invalid length or context exceeded".into());
        }
        Ok(Prompt {
            looping: layer_loop(&d["layer_loop"])?,
            ids,
            limit,
            tools,
            prefix,
            think,
        })
    }
}
fn tool(body: &str, tools: &[Value], id: String) -> Result<Value> {
    let (name, args) = body.split_once('>').ok_or("invalid function")?;
    let schema = tools
        .iter()
        .find(|t| t["function"]["name"] == name)
        .ok_or("undeclared function")?;
    let mut params = json!({});
    for p in args.split("<parameter=").skip(1) {
        let (key, tail) = p.split_once('>').ok_or("invalid parameter")?;
        let raw = tail
            .split_once("</parameter>")
            .ok_or("incomplete parameter")?
            .0
            .trim_matches('\n');
        params[key] = match schema["function"]["parameters"]["properties"][key]["type"].as_str() {
            Some("integer" | "number" | "boolean" | "object" | "array" | "null") => {
                serde_json::from_str(raw)?
            }
            _ => json!(raw),
        };
    }
    Ok(json!({"id":id,"type":"function","function":{"name":name,"arguments":params.to_string()}}))
}
struct Output {
    pending: String,
    think: bool,
    content: String,
    reason: String,
    calls: Vec<Value>,
}
impl Output {
    fn feed(
        &mut self,
        text: &str,
        last: bool,
        p: &Prompt,
        id: &str,
        mut send: impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        self.pending.push_str(text);
        const TAGS: [&str; 5] = [
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<function=",
        ];
        while !self.pending.is_empty() {
            if self.pending.starts_with("<function=") && !self.think {
                let Some((body, _)) = self.pending[10..].split_once("</function>") else {
                    if last {
                        return Err("incomplete tool call".into());
                    }
                    break;
                };
                let i = self.calls.len();
                let mut call = tool(body, &p.tools, format!("call_{id}_{i}"))?;
                self.pending.drain(..10 + body.len() + 11);
                self.calls.push(call.clone());
                call["index"] = json!(i);
                send(json!({"tool_calls":[call]}))?;
                continue;
            }
            let tags = if self.think { &TAGS[1..2] } else { &TAGS[..] };
            if let Some(tag) = tags.iter().find(|t| self.pending.starts_with(**t)) {
                self.think = *tag == "<think>";
                self.pending.drain(..tag.len());
                continue;
            }
            let mut n = tags
                .iter()
                .filter_map(|t| self.pending.find(t))
                .min()
                .unwrap_or(self.pending.len());
            if !last && n == self.pending.len() {
                for (i, _) in self.pending.char_indices().rev().take(12) {
                    if tags.iter().any(|t| t.starts_with(&self.pending[i..])) {
                        n = i
                    }
                }
            }
            if n == 0 {
                break;
            }
            let value: String = self.pending.drain(..n).collect();
            if self.think {
                self.reason.push_str(&value);
                send(json!({"reasoning_content":value}))?
            } else if self.calls.is_empty() || !value.trim().is_empty() {
                self.content.push_str(&value);
                send(json!({"content":value}))?
            }
        }
        Ok(())
    }
}
fn reply(req: Request, status: u16, v: Value) -> Result<()> {
    req.respond(
        Response::from_string(v.to_string())
            .with_status_code(status)
            .with_header(Header::from_bytes("Content-Type", "application/json").unwrap()),
    )?;
    Ok(())
}
fn event(w: &mut dyn Write, data: &str) -> Result<()> {
    let s = format!("data: {data}\n\n");
    write!(w, "{:x}\r\n{}\r\n", s.len(), s)?;
    w.flush()?;
    Ok(())
}
impl Chat {
    fn handle(&mut self, mut req: Request) -> Result<()> {
        match (req.method().as_str(), req.url()) {
            ("GET", "/health") => {
                return reply(
                    req,
                    200,
                    json!({"status":"ok","engine":"lfm3-rust","context":LIMIT,"slots":1}),
                )
            }
            ("GET", "/v1/models") => {
                return reply(
                    req,
                    200,
                    json!({"object":"list","data":[{"id":MODEL,"object":"model","owned_by":"LiquidAI"}]}),
                )
            }
            ("POST", "/v1/chat/completions") => (),
            _ => return reply(req, 404, json!({"error":"unknown endpoint"})),
        }
        let parsed: Result<(Prompt, Value)> = serde_json::from_reader::<_, Value>(req.as_reader())
            .map_err(Into::into)
            .and_then(|d| Ok((self.prompt(&d)?, d)));
        let (p, d) = match parsed {
            Ok(v) => v,
            Err(e) => return reply(req, 400, json!({"error":{"message":e.to_string()}})),
        };
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
        let id = format!("chatcmpl-{}", now.as_nanos());
        let created = now.as_secs();
        let mut request = Some(req);
        let mut stream = if d["stream"] == true {
            let mut w = request.take().unwrap().into_writer();
            write!(w,"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n")?;
            Some(w)
        } else {
            None
        };
        let chunk = |choices: Value| json!({"id":id,"created":created,"model":MODEL,"object":"chat.completion.chunk","choices":choices});
        let mut send = |delta: Value| -> Result<()> {
            if let Some(w) = stream.as_mut() {
                event(
                    w,
                    &chunk(json!([{"index":0,"delta":delta,"finish_reason":null}])).to_string(),
                )?
            }
            Ok(())
        };
        let mut out = Output {
            pending: p.prefix.clone(),
            think: p.think,
            content: String::new(),
            reason: String::new(),
            calls: vec![],
        };
        let mut decoder = self.tok.decode_stream(false);
        let mut count = 0;
        let result = (|| -> Result<()> {
            send(json!({"role":"assistant"}))?;
            self.engine.generate(&p.ids, p.limit, p.looping, |token| {
                count += 1;
                if let Some(text) = decoder.step(token)? {
                    out.feed(&text, false, &p, &id, &mut send)?
                }
                Ok(true)
            })?;
            out.feed("", true, &p, &id, &mut send)
        })();
        if let Err(e) = result {
            let err = json!({"error":{"message":e.to_string()}});
            if let Some(mut w) = stream {
                event(&mut w, &err.to_string())?;
                event(&mut w, "[DONE]")?;
                w.write_all(b"0\r\n\r\n")?;
                return Ok(());
            }
            return reply(request.unwrap(), 500, err);
        }
        let finish = if !out.calls.is_empty() {
            "tool_calls"
        } else if count == p.limit {
            "length"
        } else {
            "stop"
        };
        let usage = json!({"prompt_tokens":p.ids.len(),"completion_tokens":count,"total_tokens":p.ids.len()+count});
        if let Some(mut w) = stream {
            event(
                &mut w,
                &chunk(json!([{"index":0,"delta":{},"finish_reason":finish}])).to_string(),
            )?;
            if d["stream_options"]["include_usage"] == true {
                let mut v = chunk(json!([]));
                v["usage"] = usage;
                event(&mut w, &v.to_string())?
            }
            event(&mut w, "[DONE]")?;
            w.write_all(b"0\r\n\r\n")?;
            w.flush()?;
            Ok(())
        } else {
            let mut message = json!({"role":"assistant","content":out.content});
            if !out.reason.is_empty() {
                message["reasoning_content"] = json!(out.reason)
            }
            if !out.calls.is_empty() {
                message["tool_calls"] = json!(out.calls)
            }
            reply(
                request.unwrap(),
                200,
                json!({"id":id,"created":created,"model":MODEL,"object":"chat.completion","choices":[{"index":0,"message":message,"finish_reason":finish}],"usage":usage}),
            )
        }
    }
    pub fn serve(mut self, addr: &str) -> Result<()> {
        let server = Server::http(addr)?;
        eprintln!("LFM3 ready on {addr}");
        for req in server.incoming_requests() {
            if let Err(e) = self.handle(req) {
                eprintln!("{e}")
            }
        }
        Ok(())
    }
}
