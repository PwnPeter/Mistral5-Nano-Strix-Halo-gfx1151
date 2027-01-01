//! HTTP protocol error texts, OpenAI error envelopes, and query/header parsing helpers for Handler.
use crate::conn::Headers;
use crate::dict;
use crate::error::ApiError;
use crucible_chat::Value;

/// The fixed client texts of the protocol errors (PROTOCOL_ERRORS).
pub fn protocol_error_text(code: u16) -> &'static str {
    match code {
        400 => "The request line or headers are malformed.",
        414 => "The request line is too long.",
        431 => "The request headers are too large or too many.",
        501 => "This method is not supported. Use GET or POST.",
        505 => "Use HTTP/1.1.",
        _ => "The request could not be processed.",
    }
}

/// OpenAI-wire error type for HTTP error envelopes.
pub(crate) fn openai_error_type(error: &ApiError) -> &str {
    if let Some(kind) = error.kind.as_deref() {
        kind
    } else if error.status == 429 {
        "rate_limit_error"
    } else if error.status < 500 {
        "invalid_request_error"
    } else {
        "server_error"
    }
}

/// OpenAI-wire error code: preserves ApiError.code, maps context_length -> context_length_exceeded,
/// and supplies rate_limit_exceeded on HTTP 429 when no code is set.
pub(crate) fn openai_error_code(error: &ApiError) -> Option<&str> {
    match error.code.as_deref() {
        Some("context_length") => Some("context_length_exceeded"),
        Some(code) => Some(code),
        None if error.status == 429 => Some("rate_limit_exceeded"),
        None => None,
    }
}

/// http.error_body: the OpenAI error object (with the Anthropic envelope for an AuthError).
pub fn error_body(error: &ApiError) -> Value {
    let inner = dict! {
        "message" => error.message.as_str(),
        "type" => openai_error_type(error),
        "param" => error.param.clone().map(Value::Str).unwrap_or(Value::Null),
        "code" => openai_error_code(error).map(Value::str).unwrap_or(Value::Null),
    };
    if error.kind.is_some() {
        Value::Dict(dict! {"type" => "error", "error" => Value::Dict(inner)})
    } else {
        Value::Dict(dict! {"error" => Value::Dict(inner)})
    }
}

/// http.declared_length
pub fn declared_length(headers: Option<&Headers>) -> Option<u64> {
    let headers = headers?;
    let lengths = headers.get_all("Content-Length");
    if headers.get("Transfer-Encoding").is_some_and(|v| !v.is_empty()) || lengths.len() != 1 {
        return None;
    }
    let l = lengths[0];
    if !l.is_ascii() || l.is_empty() || !l.bytes().all(|b| b.is_ascii_digit()) || l.len() > 10 {
        return None;
    }
    l.parse().ok()
}

/// Parse optional `?digest=full` or `?digest=manifest` on `GET /v1/identity`.
pub fn identity_full_digest(query: &str) -> Result<bool, ApiError> {
    let mut full = false;
    for pair in query.split(['&', ';']) {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if percent_decode(k) == "digest" {
            let value = percent_decode(v);
            match value.as_str() {
                "full" => full = true,
                "" | "manifest" => full = false,
                _ => return Err(ApiError::param("digest must be 'full' or 'manifest'.", "digest")),
            }
        }
    }
    Ok(full)
}

/// http.trace_since
pub fn trace_since(query: &str) -> Result<f64, ApiError> {
    let mut since = "0".to_string();
    for pair in query.split(['&', ';']) {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if percent_decode(k) == "since" {
            since = percent_decode(v);
        }
    }
    let value = crate::api::py_float(&since)
        .ok_or_else(|| ApiError::param("since must be a number of server monotonic seconds.", "since"))?;
    if !value.is_finite() {
        return Err(ApiError::param("since must be finite.", "since"));
    }
    Ok(value)
}

/// urllib.parse.unquote_plus as parse_qs applies it (+ is a space).
fn percent_decode(text: &str) -> String {
    let bytes = text.replace('+', " ").into_bytes();
    let mut out = vec![];
    let mut i = 0;
    while i < bytes.len() {
        // unquote takes exactly two hex digits; from_str_radix alone would also take a sign.
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && bytes[i + 1].is_ascii_hexdigit()
            && bytes[i + 2].is_ascii_hexdigit()
        {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok());
            if let Some(b) = hex {
                out.push(b);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
