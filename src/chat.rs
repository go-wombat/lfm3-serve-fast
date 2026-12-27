use super::http::{self, reply, Reply, Stream};
use super::{
    gguf::FileMap,
    gpu::{
        nanbeige::{self, Nanbeige},
        Engine, LayerLoop, Sampling, LIMIT, MINICO, VOLTRON_13, VOLTRON_14,
    },
    Result,
};
use crate::audio::{self, Audio, Event};
use fastokens::{DecodeStream, Tokenizer};
use minijinja::{context, value::Serde, Environment};
use serde_json::{json, Value};
use std::{
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};
enum Backend<L = Engine, N = Nanbeige> {
    Lfm(L),
    Nanbeige(N),
}
impl Backend {
    fn borrow(&mut self) -> Backend<&mut Engine, &mut Nanbeige> {
        match self {
            Self::Lfm(e) => Backend::Lfm(e),
            Self::Nanbeige(e) => Backend::Nanbeige(e),
        }
    }
}
pub struct Chat {
    tok: Tokenizer,
    env: Environment<'static>,
    engine: Backend,
    audio: Option<Audio>,
}
fn sampling(d: &Value, model: &str, tools: bool) -> Result<Option<Sampling>> {
    let number = |key: &str, default: f32| -> Result<f32> {
        if d[key].is_null() {
            return Ok(default);
        }
        Ok(d[key]
            .as_f64()
            .ok_or("expected numeric sampling parameter")? as f32)
    };
    let nanbeige = model == nanbeige::MODEL;
    let minico = model == MINICO;
    let temperature = number(
        "temperature",
        match model {
            nanbeige::MODEL if tools => 1.,
            nanbeige::MODEL | MINICO => 0.6,
            audio::MODEL => 0.,
            _ => 0.1,
        },
    )?;
    let top_p = number("top_p", if nanbeige || minico { 0.95 } else { 1. })?;
    let min_p = if minico { number("min_p", 0.05)? } else { 0. };
    // Explicit temperature zero keeps the original unpenalized greedy path.
    let general = !nanbeige && !minico && model != audio::MODEL && temperature > 0.;
    let penalty = number("repetition_penalty", if general { 1.1 } else { 1. })?;
    let default_k = if nanbeige {
        20
    } else if general {
        50
    } else {
        0
    };
    let k = if d["top_k"].is_null() {
        default_k
    } else {
        d["top_k"].as_i64().ok_or("expected integer top_k")?
    };
    if !(0.0..=2.0).contains(&temperature)
        || !(0.0..=1.0).contains(&top_p)
        || !(0.0..=1.0).contains(&min_p)
        || !penalty.is_finite()
        || penalty <= 0.
        || k < -1
    {
        return Err("invalid sampling parameters".into());
    }
    let top_k = if k <= 0 { 128 } else { k.min(128) as i32 };
    Ok((temperature > 0. || penalty != 1.).then_some(Sampling {
        temperature,
        top_p,
        min_p,
        top_k,
        penalty,
    }))
}
struct Prompt {
    stream: bool,
    include_usage: bool,
    wav: bool,
    sampling: Option<Sampling>,
    stop: Vec<String>,
    audio: Option<audio::Input>,
    ids: Vec<u32>,
    limit: usize,
    tools: Vec<Value>,
    prefix: String,
    think: bool,
}
impl Chat {
    pub fn load(
        model: &Path,
        root: &Path,
        looping: Option<LayerLoop>,
        draft: Option<&Path>,
        dflash: Option<&Path>,
    ) -> Result<Self> {
        let weights = FileMap::open(model)?;
        let nanbeige = weights.architecture.as_deref() == Some("nanbeige");
        if !nanbeige && dflash.is_some() {
            return Err("--dflash2 requires Nanbeige4.3-3B".into());
        }
        if nanbeige && (draft.is_some() || looping.is_some()) {
            return Err("DSpark and layer overrides require LFM3 weights".into());
        }
        let tokenizer = root.join("tokenizer.json");
        let mut tok = if nanbeige {
            let mut cfg: Value = serde_json::from_slice(&std::fs::read(tokenizer)?)?;
            if cfg["pre_tokenizer"]
                != json!({"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":false})
            {
                return Err("expected the Nanbeige4.3-3B tokenizer".into());
            }
            // Metaspace(first, split=false) only replaces spaces here. The template
            // always starts with the special token <|im_start|> at offset zero.
            cfg["pre_tokenizer"] = Value::Null;
            cfg["normalizer"] = json!({"type":"Replace","pattern":{"String":" "},"content":"▁"});
            Tokenizer::from_json(cfg)?
        } else {
            Tokenizer::from_file(&tokenizer)?
        };
        // Voltron 1.3 ships a 384-token training cutoff. Check the full prompt below.
        tok.set_truncation(None);
        // Build lazy BPE tables before accepting the first request.
        tok.encode("<|startoftext|><|im_start|>user\nHello<|im_end|>")?;
        let template = if nanbeige {
            let config: Value =
                serde_json::from_slice(&std::fs::read(root.join("tokenizer_config.json"))?)?;
            config["chat_template"]
                .as_str()
                .ok_or("missing Nanbeige chat template")?
                .to_owned()
        } else {
            std::fs::read_to_string(root.join("chat_template.jinja"))?
                .replace("{%- generation -%}", "")
                .replace("{%- endgeneration -%}", "")
        };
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
            audio: if !nanbeige
                && root.join("config.json").exists()
                && serde_json::from_slice::<Value>(&std::fs::read(root.join("config.json"))?)?
                    ["model_type"]
                    == "lfm3_audio"
            {
                if draft.is_some() {
                    return Err("--dspark requires LFM3-1.7B text weights".into());
                }
                Some(Audio::load(root)?)
            } else {
                None
            },
            tok,
            env,
            engine: if nanbeige {
                Backend::Nanbeige(Nanbeige::load(&weights, dflash)?)
            } else {
                Backend::Lfm(Engine::load(&weights, looping, draft)?)
            },
        })
    }
}
struct Session<'a> {
    tok: &'a Tokenizer,
    env: &'a Environment<'static>,
    engine: Backend<&'a mut Engine, &'a mut Nanbeige>,
    audio: Option<&'a mut Audio>,
    jobs: Option<&'a mut http::Jobs>,
}
fn between_frames(
    tok: &Tokenizer,
    env: &Environment<'static>,
    jobs: Option<&mut http::Jobs>,
    audio: &mut Audio,
    engine: &mut Engine,
) -> Result<()> {
    if let Some((data, tx)) = jobs.and_then(http::Jobs::short) {
        engine.during_speech(|engine| {
            Session {
                tok,
                env,
                engine: Backend::Lfm(engine),
                audio: Some(audio),
                jobs: None,
            }
            .handle(data, tx)
        })?;
    }
    Ok(())
}
fn model(audio: bool, engine: &Backend<&mut Engine, &mut Nanbeige>) -> (&'static str, usize) {
    match engine {
        Backend::Nanbeige(_) => (nanbeige::MODEL, nanbeige::CONTEXT),
        Backend::Lfm(_) if audio => (audio::MODEL, audio::LIMIT),
        Backend::Lfm(e) => (e.text_model, LIMIT),
    }
}
impl Session<'_> {
    fn prompt(&mut self, mut d: Value) -> Result<Prompt> {
        let (model, context_size) = model(self.audio.is_some(), &self.engine);
        let ngrams = matches!(&self.engine, Backend::Lfm(e) if e.has_ngram_tables());
        if d.get("model")
            .is_some_and(|m| m != model && !(self.audio.is_some() && m == "LiquidAI/LFM3-Audio-2B"))
            || ngrams
                && d.get("temperature")
                    .is_some_and(|v| !v.is_null() && v.as_f64() != Some(0.))
        {
            return Err(format!("invalid model or temperature for {model}").into());
        }
        let mut messages = d
            .get_mut("messages")
            .and_then(Value::as_array_mut)
            .filter(|v| !v.is_empty())
            .map(std::mem::take)
            .ok_or("missing messages")?;
        for m in &mut messages {
            if self.audio.is_some() {
                if !m["audio"]["id"].is_null() && m["content"].is_null() {
                    return Err("send the audio transcript as content".into());
                }
                if m["content"].as_array().is_some_and(|parts| {
                    parts
                        .iter()
                        .any(|p| !matches!(p["type"].as_str(), Some("text" | "input_audio")))
                }) {
                    return Err("unsupported input type".into());
                }
            }
            if let Some(calls) = m.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for c in calls {
                    if let Some(s) = c["function"]["arguments"].as_str() {
                        c["function"]["arguments"] = serde_json::from_str(s)?
                    }
                }
            }
        }
        let mut tools = d
            .get_mut("tools")
            .and_then(Value::as_array_mut)
            .map(std::mem::take)
            .unwrap_or_default();
        let choice = &d["tool_choice"];
        if choice == "none" {
            tools.clear()
        }
        if choice.is_object() {
            tools.retain(|t| t["function"]["name"] == choice["function"]["name"])
        }
        let forced = choice == "required" || choice.is_object();
        let enable_thinking = d["chat_template_kwargs"]["enable_thinking"]
            .as_bool()
            .unwrap_or(self.audio.is_none());
        // Minico's template maps disabled thinking to low effort and still opens <think>.
        let think = !forced && (model == MINICO || enable_thinking);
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
        let stream = d["stream"] == true;
        let speech = http::wants(&d, "audio");
        let format = d["audio"]["format"]
            .as_str()
            .unwrap_or(if stream { "pcm16" } else { "wav" });
        let tts = speech
            && (!http::wants(&d, "text")
                || (messages[0]["role"] == "system"
                    && messages[0]["content"]
                        .as_str()
                        .is_some_and(|s| s.starts_with("Perform TTS"))));
        if speech && self.audio.is_none() {
            return Err("load LFM3-Audio-2B for speech".into());
        }
        let mut marker = "";
        if speech {
            if messages[0]["role"] != "system" {
                let system = if tts {
                    "Perform TTS in American English using a female voice."
                } else if tools.is_empty() {
                    "Respond with interleaved text and audio."
                } else {
                    "Respond with function calls, and interleaved text and audio.\n\nList of tools:"
                };
                messages.insert(0, json!({"role":"system","content":system}));
            }
            if tools.is_empty() {
                marker = if tts {
                    "<|audio_start|>"
                } else {
                    "<|mixed_start|>"
                };
            }
            if !matches!(format, "pcm16" | "wav") {
                return Err("audio.format must be wav or pcm16".into());
            }
        } else if self.audio.is_some() && think {
            marker = "<think>";
        }
        let mut args = context! {
            messages=>Serde(&messages), tools=>Serde(&tools), bos_token=>"<|startoftext|>",
            add_generation_prompt=>true, enable_thinking=>think
        };
        if model == MINICO {
            let effort = d["reasoning_effort"]
                .as_str()
                .or_else(|| d["chat_template_kwargs"]["reasoning_effort"].as_str())
                .unwrap_or(if enable_thinking { "medium" } else { "low" });
            args = context! { reasoning_effort=>effort, ..args };
        } else if model == nanbeige::MODEL {
            let preserve = d["chat_template_kwargs"]["preserve_thinking"]
                .as_bool()
                .unwrap_or(!tools.is_empty());
            args = context! { preserve_thinking=>preserve, ..args };
        }
        let mut text = self.env.get_template("chat")?.render(args)?;
        if model == MINICO && forced {
            text.push_str("</think>\n");
        }
        text.push_str(&prefix);
        text.push_str(marker);
        let mut ids = self.tok.encode(&text)?;
        let audio = self
            .audio
            .as_mut()
            .map(|a| a.input(&messages, &mut ids, speech))
            .transpose()?;
        let remaining = context_size.saturating_sub(ids.len());
        let limit = match http::token_limit(&d) {
            Some(n) => usize::try_from(n.as_u64().ok_or("invalid token limit")?)?,
            None if matches!(model, MINICO | VOLTRON_13 | VOLTRON_14 | nanbeige::MODEL) => {
                remaining
            }
            None => 1024.min(remaining),
        };
        if ids.is_empty() || limit == 0 || limit > remaining {
            return Err("invalid length or context exceeded".into());
        }
        let sampling = if ngrams {
            None
        } else {
            sampling(&d, model, !tools.is_empty())?
        };
        let stop = match &d["stop"] {
            Value::Null => vec![],
            Value::String(s) => vec![s.clone()],
            v => serde_json::from_value::<Vec<String>>(v.clone())?,
        };
        if stop.iter().any(String::is_empty) {
            return Err("empty stop sequence".into());
        }
        Ok(Prompt {
            stream,
            include_usage: d["stream_options"]["include_usage"] == true,
            wav: format == "wav",
            sampling,
            stop,
            audio,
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
            let tags = if self.think { &TAGS[1..3] } else { &TAGS[..] };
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
                if p.audio.as_ref().is_some_and(|a| a.speech) {
                    send(json!({"audio":{"transcript":value}}))?
                } else {
                    send(json!({"content":value}))?
                }
            }
        }
        Ok(())
    }
}
impl Chat {
    pub fn serve(mut self, addr: &str) -> Result<()> {
        http::serve(
            addr,
            model(self.audio.is_some(), &self.engine.borrow()),
            |d, tx, jobs| match d {
                http::Input::Chat(d) => Session {
                    tok: &self.tok,
                    env: &self.env,
                    engine: self.engine.borrow(),
                    audio: self.audio.as_mut(),
                    jobs: Some(jobs),
                }
                .handle(d, tx),
                http::Input::Live(rx, voice) => {
                    let Backend::Lfm(engine) = &mut self.engine else {
                        return Err("audio unavailable".into());
                    };
                    let stream = Stream::start(tx)?;
                    let mut decoder = DecodeStream::new(Vec::new(), false);
                    let result = self.audio.as_mut().ok_or("audio unavailable")?.live(
                        engine,
                        &self.tok,
                        rx,
                        voice,
                        |event| {
                            let delta = match event {
                                Event::BetweenFrames(a, g) => {
                                    return between_frames(&self.tok, &self.env, Some(jobs), a, g)
                                        .map(|_| true)
                                }
                                Event::Text(t) => match decoder.step(&self.tok, vec![t])? {
                                    Some(s) => json!({"content":s}),
                                    None => return Ok(true),
                                },
                                Event::Pcm(p) => json!({"audio":{"data":audio::encode(p,false)?}}),
                            };
                            stream
                                .event(&json!({"choices":[{"index":0,"delta":delta}]}).to_string())
                                .map(|_| true)
                        },
                    );
                    if let Err(e) = result {
                        stream.event(&json!({"error":{"message":e.to_string()}}).to_string())?;
                    }
                    stream.event("[DONE]")
                }
            },
        )
    }
}
impl Session<'_> {
    fn handle(&mut self, d: Value, tx: Reply) -> Result<()> {
        let p = match self.prompt(d) {
            Ok(p) => p,
            Err(e) => {
                reply(tx, 400, json!({"error":{"message":e.to_string()}}));
                return Ok(());
            }
        };
        if p.stream {
            let stream = Stream::start(tx)?;
            if let Err(e) = self.generate(p, Some(&stream)) {
                stream.event(&json!({"error":{"message":e.to_string()}}).to_string())?;
            }
            stream.event("[DONE]")
        } else {
            match self.generate(p, None) {
                Ok(value) => reply(tx, 200, value),
                Err(e) => reply(tx, 500, json!({"error":{"message":e.to_string()}})),
            }
            Ok(())
        }
    }
    fn generate(&mut self, p: Prompt, stream: Option<&Stream>) -> Result<Value> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
        let id = format!("chatcmpl-{}", now.as_nanos());
        let created = now.as_secs();
        let model = model(self.audio.is_some(), &self.engine).0;
        let chunk = |choices: Value| json!({"id":id,"created":created,"model":model,"object":"chat.completion.chunk","choices":choices});
        let mut send = |delta: Value| -> Result<()> {
            if let Some(w) = stream {
                w.event(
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
        let mut decoder = DecodeStream::new(Vec::new(), false);
        let mut count = 0;
        let mut audio_tokens = 0;
        send(json!({"role":"assistant"}))?;
        let mut pcm = vec![];
        let mut held = String::new();
        let mut stopped = false;
        let mut emit = |event: Event| -> Result<bool> {
            match event {
                Event::BetweenFrames(a, g) => {
                    return between_frames(self.tok, self.env, self.jobs.as_deref_mut(), a, g)
                        .map(|_| true)
                }
                Event::Text(token) => {
                    if let Some(text) = decoder.step(self.tok, vec![token])? {
                        if p.stop.is_empty() {
                            out.feed(&text, false, &p, &id, &mut send)?;
                        } else {
                            held.push_str(&text);
                            if let Some(i) = p.stop.iter().filter_map(|s| held.find(s)).min() {
                                held.truncate(i);
                                stopped = true;
                                return Ok(false);
                            }
                            // Hold only a suffix that could complete a stop sequence in the next token.
                            let n = held
                                .char_indices()
                                .map(|(i, _)| i)
                                .find(|&i| p.stop.iter().any(|s| s.starts_with(&held[i..])))
                                .unwrap_or(held.len());
                            out.feed(&held[..n], false, &p, &id, &mut send)?;
                            held.drain(..n);
                        }
                    }
                }
                Event::Pcm(samples) => {
                    if stream.is_some() {
                        send(json!({"audio":{"data":audio::encode(samples,p.wav)?}}))?
                    } else {
                        pcm.extend_from_slice(samples)
                    }
                }
            }
            Ok(!stopped)
        };
        if let (Backend::Lfm(engine), Some(a), Some(input)) =
            (&mut self.engine, &mut self.audio, &p.audio)
        {
            (count, audio_tokens) =
                a.generate(engine, &p.ids, input, p.sampling, p.limit, &mut emit)?;
        } else {
            let next = |token| {
                count += 1;
                emit(Event::Text(token))
            };
            match &mut self.engine {
                Backend::Lfm(e) => e.generate(&p.ids, p.limit, p.sampling, next)?,
                Backend::Nanbeige(e) => e.generate(&p.ids, p.limit, p.sampling, next)?,
            }
        }
        out.feed(&held, true, &p, &id, &mut send)?;
        let finish = if !out.calls.is_empty() {
            "tool_calls"
        } else if count == p.limit && !stopped {
            "length"
        } else {
            "stop"
        };
        let mut usage = json!({"prompt_tokens":p.ids.len(),"completion_tokens":count,"total_tokens":p.ids.len()+count});
        if let Some(input) = &p.audio {
            let prompt_audio: usize = input.rows.iter().map(|r| r.len()).sum();
            usage["prompt_tokens_details"] = json!({"audio_tokens":prompt_audio});
            usage["completion_tokens_details"] = json!({"audio_tokens":audio_tokens});
        }
        if let Some(w) = stream {
            w.event(&chunk(json!([{"index":0,"delta":{},"finish_reason":finish}])).to_string())?;
            if p.include_usage {
                let mut v = chunk(json!([]));
                v["usage"] = usage;
                w.event(&v.to_string())?
            }
            Ok(Value::Null)
        } else {
            let mut message = json!({"role":"assistant","content":out.content});
            if !pcm.is_empty() {
                message["content"] = Value::Null;
                message["audio"] =
                    json!({"data":audio::encode(&pcm,p.wav)?,"transcript":out.content});
            }
            if !out.reason.is_empty() {
                message["reasoning_content"] = json!(out.reason)
            }
            if !out.calls.is_empty() {
                message["tool_calls"] = json!(out.calls)
            }
            Ok(
                json!({"id":id,"created":created,"model":model,"object":"chat.completion","choices":[{"index":0,"message":message,"finish_reason":finish}],"usage":usage}),
            )
        }
    }
}
