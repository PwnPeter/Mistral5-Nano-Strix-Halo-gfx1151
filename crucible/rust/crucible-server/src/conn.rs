//! The HTTP/1.1 transport of server/http.py: Python's BaseHTTPRequestHandler rules (request line, headers,
//! response head) on a connection, so the Rust server answers malformed input with the same bytes.
//!
//! The parse follows http.server.BaseHTTPRequestHandler.parse_request, http.client.parse_headers and the email
//! feedparser (compat32) of Python 3.14. Limits: a request line of 65536 bytes (414), header lines of 65536 bytes
//! and 99 headers (431).
use crate::error::Fail;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::time::Duration;

pub const MAX_LINE: usize = 65536;
pub const MAX_HEADERS: usize = 100;
const MAX_HEAD_BYTES: usize = 128 << 10;
pub const SERVER_VERSION: &str = "Crucible/0.1";
pub const PROTOCOL_VERSION: &str = "HTTP/1.1";

/// An email.message.Message of request headers (compat32): name and value as sent, in order.
#[derive(Clone, Debug, Default)]
pub struct Headers {
    pub items: Vec<(String, String)>,
}

impl Headers {
    pub fn new(items: Vec<(String, String)>) -> Headers {
        Headers { items }
    }

    /// Message.get(name): the first value, case-insensitive.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.items.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    /// Message.get_all(name, [])
    pub fn get_all(&self, name: &str) -> Vec<&str> {
        self.items.iter().filter(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str()).collect()
    }

    /// Message.get_content_type()
    pub fn content_type(&self) -> String {
        match self.get("content-type") {
            None => "text/plain".into(),
            Some(value) => {
                let ctype = crate::api::py_strip(value.split(';').next().unwrap_or("")).to_lowercase();
                if ctype.matches('/').count() != 1 {
                    "text/plain".into()
                } else {
                    ctype
                }
            }
        }
    }
}

/// Python str.isspace() for the request line split (str.split() with no argument).
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// The header block parse of the email feedparser: a line that is not a header and not a continuation ends the
/// headers (the rest would be the message body, which HTTP ignores here).
pub fn parse_header_lines(lines: &[Vec<u8>]) -> Headers {
    // bytes -> iso-8859-1 text, then the feedparser's line split on \r\n, \r or \n.
    let text: String = lines.iter().flatten().map(|&b| b as char).collect();
    let mut split: Vec<String> = vec![];
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
                cur.push_str("\r\n");
            } else {
                cur.push('\r');
            }
            split.push(std::mem::take(&mut cur));
        } else if c == '\n' {
            cur.push('\n');
            split.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        split.push(cur);
    }
    let mut items: Vec<(String, Vec<String>)> = vec![];
    for (index, line) in split.iter().enumerate() {
        let bare = line.trim_end_matches(['\r', '\n']);
        if bare.is_empty() && line != bare {
            break; // the blank line ends the headers
        }
        if line.is_empty() {
            break;
        }
        let first = line.chars().next().unwrap();
        if first == ' ' || first == '\t' {
            // A continuation line; one before any header is a defect and is dropped.
            if let Some(last) = items.last_mut() {
                last.1.push(line.clone());
            }
            continue;
        }
        if index == 0 && line.starts_with("From ") {
            continue; // the unix-from line of a mailbox
        }
        // headerRE: ^(From |[\041-\071\073-\176]*:|[\t ])
        let name_end = line.find(|c: char| !(('\x21'..='\x39').contains(&c) || ('\x3b'..='\x7e').contains(&c)));
        let is_header = match name_end {
            Some(i) => line[i..].starts_with(':'),
            None => false,
        };
        if !is_header {
            break; // MissingHeaderBodySeparatorDefect: the rest is the body
        }
        let colon = line.find(':').unwrap();
        if colon == 0 {
            continue; // InvalidHeaderDefect
        }
        items.push((line[..colon].to_string(), vec![line.clone()]));
    }
    let items = items
        .into_iter()
        .map(|(name, source)| {
            // compat32 header_source_parse
            let first = &source[0];
            let value = first[first.find(':').unwrap() + 1..].trim_start_matches([' ', '\t']).to_string();
            let joined = value + &source[1..].concat();
            (name, joined.trim_end_matches(['\r', '\n']).to_string())
        })
        .collect();
    Headers { items }
}

/// The parsed request head: the result of parse_request.
#[derive(Clone, Debug)]
pub struct Head {
    pub command: String,
    pub path: String,
    /// "HTTP/1.1", "HTTP/0.9" (two words), or "" after a version error.
    pub version: String,
    pub headers: Option<Headers>,
    pub close: bool,
}

/// A protocol error that parse_request answers with send_error.
#[derive(Clone, Debug, PartialEq)]
pub struct ProtocolError {
    pub status: u16,
    /// The request version that the response uses ("" or a version).
    pub version: String,
    pub command: Option<String>,
}

/// What reading one request head gave.
pub enum HeadRead {
    /// The client sent nothing (or closed): close the connection.
    Closed,
    /// A request line of only whitespace: parse_request returns False with no reply.
    Blank,
    Error(ProtocolError),
    Ok(Head),
}

/// Reads lines as BufferedReader.readline(limit) does.
pub fn read_line<R: BufRead>(reader: &mut R, limit: usize) -> io::Result<Vec<u8>> {
    let mut line = vec![];
    loop {
        let available = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if available.is_empty() {
            return Ok(line);
        }
        let room = limit - line.len();
        let take = available.len().min(room);
        if let Some(pos) = available[..take].iter().position(|&b| b == b'\n') {
            line.extend_from_slice(&available[..=pos]);
            reader.consume(pos + 1);
            return Ok(line);
        }
        line.extend_from_slice(&available[..take]);
        reader.consume(take);
        if line.len() >= limit {
            return Ok(line);
        }
    }
}

/// handle_one_request up to the method call: the request line and the headers.
pub fn read_head<R: BufRead>(reader: &mut R) -> io::Result<HeadRead> {
    let raw = read_line(reader, MAX_LINE + 1)?;
    if raw.len() > MAX_LINE {
        return Ok(HeadRead::Error(ProtocolError {
            status: 414,
            version: String::new(),
            command: Some(String::new()),
        }));
    }
    if raw.is_empty() {
        return Ok(HeadRead::Closed);
    }
    let line: String = raw.iter().map(|&b| b as char).collect();
    let line = line.trim_end_matches(['\r', '\n']);
    let words: Vec<&str> = line.split(py_space).filter(|w| !w.is_empty()).collect();
    if words.is_empty() {
        return Ok(HeadRead::Blank);
    }
    let mut close = true;
    let mut version = "HTTP/0.9".to_string();
    if words.len() >= 3 {
        let v = words[words.len() - 1];
        let parsed = (|| {
            let rest = v.strip_prefix("HTTP/")?;
            let parts: Vec<&str> = rest.split('.').collect();
            // str.isdigit() also takes other Unicode digits; the request line is latin-1, where only ASCII digits and
            // the superscripts ¹²³ count. int() refuses the superscripts, which raises ValueError the same way.
            if parts.len() != 2 || parts.iter().any(|p| p.is_empty() || !p.chars().all(|c| c.is_ascii_digit())) {
                return None;
            }
            if parts.iter().any(|p| p.len() > 10) {
                return None;
            }
            Some((parts[0].parse::<u64>().ok()?, parts[1].parse::<u64>().ok()?))
        })();
        let Some(number) = parsed else {
            return Ok(HeadRead::Error(ProtocolError { status: 400, version: String::new(), command: None }));
        };
        version = v.to_string();
        if number >= (1, 1) {
            close = false;
        }
        if number >= (2, 0) {
            return Ok(HeadRead::Error(ProtocolError { status: 505, version, command: None }));
        }
    }
    if !(2..=3).contains(&words.len()) {
        return Ok(HeadRead::Error(ProtocolError { status: 400, version: String::new(), command: None }));
    }
    let command = words[0].to_string();
    let mut path = words[1].to_string();
    if words.len() == 2 {
        if command != "GET" {
            return Ok(HeadRead::Error(ProtocolError { status: 400, version: String::new(), command: None }));
        }
        if path.starts_with("//") {
            path = format!("/{}", path.trim_start_matches('/'));
        }
        return Ok(HeadRead::Ok(Head { command, path, version, headers: None, close: true }));
    }
    if path.starts_with("//") {
        path = format!("/{}", path.trim_start_matches('/'));
    }
    let mut lines = vec![];
    let mut remaining = MAX_HEAD_BYTES.saturating_sub(raw.len());
    loop {
        let l = read_line(reader, remaining.min(MAX_LINE) + 1)?;
        if l.len() > remaining || l.len() > MAX_LINE {
            return Ok(HeadRead::Error(ProtocolError { status: 431, version, command: Some(command) }));
        }
        remaining -= l.len();
        let end = l.is_empty() || l == b"\r\n" || l == b"\n";
        lines.push(l);
        if lines.len() > MAX_HEADERS {
            return Ok(HeadRead::Error(ProtocolError { status: 431, version, command: Some(command) }));
        }
        if end {
            break;
        }
    }
    let headers = parse_header_lines(&lines);
    let conntype = headers.get("Connection").unwrap_or("").to_lowercase();
    if conntype == "close" {
        close = true;
    } else if conntype == "keep-alive" {
        close = false;
    }
    Ok(HeadRead::Ok(Head { command, path, version, headers: Some(headers), close }))
}

/// http.HTTPStatus phrases of the codes that the server sends.
pub fn phrase(code: u16) -> &'static str {
    match code {
        100 => "Continue",
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Content Too Large",
        414 => "URI Too Long",
        415 => "Unsupported Media Type",
        422 => "Unprocessable Content",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        505 => "HTTP Version Not Supported",
        _ => "",
    }
}

/// email.utils.formatdate(usegmt=True) of now.
pub fn http_date() -> String {
    let now = crate::pyval::wall_time() as i64;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: valid pointers.
    unsafe { libc::gmtime_r(&now, &mut tm) };
    const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    format!(
        "{}, {:02} {} {:04} {:02}:{:02}:{:02} GMT",
        DAYS[tm.tm_wday as usize],
        tm.tm_mday,
        MONTHS[tm.tm_mon as usize],
        tm.tm_year + 1900,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

/// BaseHTTPRequestHandler.log_date_time_string(): local time "06/Dec/2026 12:30:00".
pub fn log_date() -> String {
    let now = crate::pyval::wall_time() as i64;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: valid pointers.
    unsafe { libc::localtime_r(&now, &mut tm) };
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    format!(
        "{:02}/{}/{:04} {:02}:{:02}:{:02}",
        tm.tm_mday,
        MONTHS[tm.tm_mon as usize],
        tm.tm_year + 1900,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

/// The response side of one request: the BaseHTTPRequestHandler methods that server/http.py calls.
pub trait Conn: Send {
    /// send_response(code): the status line, Server and Date (and the access log line).
    fn send_response(&mut self, code: u16);
    fn send_header(&mut self, name: &str, value: &str);
    fn end_headers(&mut self) -> Result<(), Fail>;
    /// wfile.write(data) and wfile.flush()
    fn write(&mut self, data: &[u8]) -> Result<(), Fail>;
    /// Handler.client_gone(): the client closed its side.
    fn client_gone(&mut self) -> bool;
    /// No reply can reach the client: the server cut the connection, or the client reset it. It is false for a client
    /// that closed only its write side. Only a socket can be cut.
    fn cut(&self) -> bool {
        false
    }
    /// rfile.read(n): up to n bytes (fewer at the end of the stream).
    fn read_body(&mut self, n: usize) -> Result<Vec<u8>, Fail>;
    /// In-memory transports return the whole body at once. Sockets charge each allocation as data arrives.
    fn read_body_budgeted(
        &mut self,
        n: usize,
        permit: &mut crate::service::BodyBytesPermit<'_>,
        _consumed: &mut usize,
    ) -> Result<Vec<u8>, Fail> {
        permit.grow(n as u64)?;
        self.read_body(n)
    }
    /// Read and discard up to `limit` bytes of a refused request body within `timeout`.
    fn drain_body(&mut self, mut limit: usize, timeout: Duration) {
        let deadline = crate::pyval::monotonic() + timeout.as_secs_f64();
        while limit > 0 {
            if crate::pyval::monotonic() >= deadline {
                return;
            }
            match self.read_body(limit.min(1 << 16)) {
                Ok(chunk) if !chunk.is_empty() => limit = limit.saturating_sub(chunk.len()),
                _ => return,
            }
        }
    }
    /// The client address (client_address[0]), or None.
    fn client_address(&self) -> Option<String>;
    /// A stderr write of the server (log_message), in this process or the test process.
    fn log(&self, text: &str);
    /// The local port of the listener (handler.server.server_address[1]).
    fn local_port(&self) -> u16;
    /// The connection back as Any, for the listener's keep-alive loop.
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any>;
}

/// The stderr of the server process.
pub fn stderr_write(text: &str) {
    let mut err = io::stderr().lock();
    let _ = err.write_all(text.as_bytes());
    let _ = err.flush();
}

/// A real socket.
pub struct TcpConn {
    pub reader: BufReader<TcpStream>,
    pub stream: TcpStream,
    pub peer: Option<String>,
    pub port: u16,
    head_buffer: Vec<u8>,
    /// The request's version ("" or "HTTP/0.9" change the head output).
    pub request_version: String,
    /// True when an authorized POST request asked for `Expect: 100-continue` and no final response was sent yet.
    pub pending_continue: bool,
    pub log_line: Box<dyn Fn(&str) + Send>,
    /// The request line pieces for log_request: (command, path, version).
    pub log_parts: (Option<String>, Option<String>, Option<String>),
}

impl TcpConn {
    pub fn new(stream: TcpStream, log_line: Box<dyn Fn(&str) + Send>) -> io::Result<TcpConn> {
        let peer = stream.peer_addr().ok().map(|a| a.ip().to_string());
        let port = stream.local_addr()?.port();
        stream.set_read_timeout(Some(Duration::from_secs(30)))?;
        stream.set_write_timeout(Some(Duration::from_secs(30)))?;
        // Otherwise a delayed ACK for the headers can hold the first small SSE frame for 40 ms.
        stream.set_nodelay(true)?;
        let reader = BufReader::with_capacity(65536, stream.try_clone()?);
        Ok(TcpConn {
            reader,
            stream,
            peer,
            port,
            head_buffer: vec![],
            request_version: "HTTP/0.9".into(),
            pending_continue: false,
            log_line,
            log_parts: (None, None, None),
        })
    }

    pub fn shutdown(&self) {
        let _ = self.stream.shutdown(Shutdown::Write);
    }

    fn receive_body(
        &mut self,
        n: usize,
        mut charge: impl FnMut(u64, usize) -> Result<(), Fail>,
    ) -> Result<Vec<u8>, Fail> {
        if self.pending_continue {
            self.pending_continue = false;
            self.stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").map_err(|e| gone(&e))?;
        }
        let mut out = Vec::new();
        while out.len() < n {
            let available = match self.reader.fill_buf() {
                Ok([]) => break,
                Ok(data) => data,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(gone(&e)),
            };
            let take = available.len().min(n - out.len());
            let needed = out.len() + take;
            if needed > out.capacity() {
                // Include spare capacity in the budget, but never round past Content-Length.
                let capacity = needed.next_power_of_two().min(n);
                charge((capacity - out.capacity()) as u64, out.len())?;
                out.reserve_exact(capacity - out.len());
            }
            out.extend_from_slice(&available[..take]);
            self.reader.consume(take);
        }
        Ok(out)
    }

    /// The access line of log_request (SH-3: known methods, paths and versions only).
    fn log_request(&self, code: u16) {
        let (command, path, version) = &self.log_parts;
        let bare = path.as_deref().unwrap_or("").split('?').next().unwrap_or("");
        if code < 400 && crate::handler::QUIET_PATHS.contains(&bare) {
            return;
        }
        let address = self.peer.clone().unwrap_or_default();
        (self.log_line)(&access_line(
            command.as_deref(),
            path.as_deref(),
            version.as_deref(),
            &address,
            &code.to_string(),
            "-",
        ));
    }
}

/// Handler.log_request (SH-3): the access line names known methods, paths and versions only, never client text.
pub fn access_line(
    command: Option<&str>,
    path: Option<&str>,
    version: Option<&str>,
    address: &str,
    code: &str,
    size: &str,
) -> String {
    const METHODS: [&str; 2] = ["GET", "POST"];
    const VERSIONS: [&str; 2] = ["HTTP/1.0", "HTTP/1.1"];
    let command = command.filter(|c| METHODS.contains(c)).unwrap_or("OTHER");
    let path = path.unwrap_or("").split('?').next().unwrap_or("");
    let path = if crate::handler::LOGGED_PATHS.contains(&path) { path } else { "<other>" };
    let version = version.filter(|v| VERSIONS.contains(v)).unwrap_or("OTHER");
    format!("{address} - - [{}] \"{command} {path} {version}\" {code} {size}\n", log_date())
}

fn gone(e: &io::Error) -> Fail {
    match e.kind() {
        io::ErrorKind::BrokenPipe => Fail::Gone("BrokenPipeError"),
        io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted => Fail::Gone("ConnectionResetError"),
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => Fail::Gone("TimeoutError"),
        _ => Fail::Gone("OSError"),
    }
}

impl Conn for TcpConn {
    fn send_response(&mut self, code: u16) {
        self.pending_continue = false;
        self.log_request(code);
        if self.request_version != "HTTP/0.9" {
            self.head_buffer.extend(format!("{PROTOCOL_VERSION} {code} {}\r\n", phrase(code)).bytes());
        }
        self.send_header("Server", SERVER_VERSION);
        self.send_header("Date", &http_date());
    }

    fn send_header(&mut self, name: &str, value: &str) {
        if self.request_version != "HTTP/0.9" {
            // latin-1 strict: the server only sends ASCII names and values.
            self.head_buffer.extend(format!("{name}: {value}\r\n").chars().map(|c| c as u32 as u8));
        }
    }

    fn end_headers(&mut self) -> Result<(), Fail> {
        if self.request_version != "HTTP/0.9" {
            self.head_buffer.extend(b"\r\n");
        }
        let head = std::mem::take(&mut self.head_buffer);
        self.stream.write_all(&head).map_err(|e| gone(&e))
    }

    fn write(&mut self, data: &[u8]) -> Result<(), Fail> {
        self.stream.write_all(data).map_err(|e| gone(&e))
    }

    fn client_gone(&mut self) -> bool {
        // On Linux a FIN is visible even behind unread pipelined data. A write half-close
        // has the same cancellation policy as EOF with an empty reader.
        #[cfg(target_os = "linux")]
        const HALF_CLOSE: i16 = libc::POLLRDHUP;
        #[cfg(not(target_os = "linux"))]
        const HALF_CLOSE: i16 = 0;
        let fd = std::os::fd::AsRawFd::as_raw_fd(&self.stream);
        let mut poll = libc::pollfd { fd, events: libc::POLLIN | HALF_CLOSE, revents: 0 };
        // SAFETY: one valid pollfd.
        let ready = unsafe { libc::poll(&mut poll, 1, 0) };
        if ready < 0 {
            return io::Error::last_os_error().kind() != io::ErrorKind::Interrupted;
        }
        if poll.revents & (HALF_CLOSE | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0 {
            return true;
        }
        if ready == 0 {
            return false;
        }
        let mut byte = [0u8; 1];
        // SAFETY: a valid 1-byte buffer.
        let got = unsafe { libc::recv(fd, byte.as_mut_ptr().cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
        if got == 0 {
            return true;
        }
        if got < 0 {
            let err = io::Error::last_os_error();
            return !matches!(err.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted);
        }
        false
    }

    fn cut(&self) -> bool {
        use std::os::fd::AsRawFd;
        // POLLHUP means that both directions are closed. The end of the client input alone does not set it.
        let mut poll = libc::pollfd { fd: self.stream.as_raw_fd(), events: 0, revents: 0 };
        // SAFETY: one valid pollfd.
        let ready = unsafe { libc::poll(&mut poll, 1, 0) };
        ready > 0 && poll.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0
    }

    fn read_body(&mut self, n: usize) -> Result<Vec<u8>, Fail> {
        self.receive_body(n, |_, _| Ok(()))
    }

    fn read_body_budgeted(
        &mut self,
        n: usize,
        permit: &mut crate::service::BodyBytesPermit<'_>,
        consumed: &mut usize,
    ) -> Result<Vec<u8>, Fail> {
        self.receive_body(n, |bytes, received| {
            permit.grow(bytes).map_err(|error| {
                *consumed = received;
                Fail::Api(error)
            })
        })
    }

    fn drain_body(&mut self, mut limit: usize, timeout: Duration) {
        let prev_timeout = self.stream.read_timeout().ok().flatten();
        let deadline = std::time::Instant::now() + timeout;
        let mut buf = [0u8; 8192];
        while limit > 0 {
            let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
                break;
            };
            if remaining.is_zero() || self.stream.set_read_timeout(Some(remaining)).is_err() {
                break;
            }
            let want = limit.min(buf.len());
            match self.reader.read(&mut buf[..want]) {
                Ok(0) => break,
                Ok(n) => limit -= n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        let _ = self.stream.set_read_timeout(prev_timeout);
    }

    fn client_address(&self) -> Option<String> {
        self.peer.clone()
    }

    fn log(&self, text: &str) {
        (self.log_line)(text);
    }

    fn local_port(&self) -> u16 {
        self.port
    }

    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::io::Read;

    proptest! {
        #[test]
        fn fixed_length_heads_preserve_the_body_and_next_request(
            body in prop::collection::vec(any::<u8>(), 0..192), capacity in 1usize..64, path in "[a-z/]{1,16}",
        ) {
            let mut input = format!("POST ///{path} HTTP/1.1\r\nHost: example.org\r\ncOnTent-LeNgTh: {}\r\n\r\n", body.len()).into_bytes();
            input.extend_from_slice(&body);
            input.extend_from_slice(b"GET /next HTTP/1.1\r\nConnection: close\r\n\r\n");
            let mut reader = BufReader::with_capacity(capacity, input.as_slice());
            let HeadRead::Ok(head) = read_head(&mut reader).unwrap() else { panic!("valid POST") };
            prop_assert_eq!(head.path, format!("/{}", path.trim_start_matches('/')));
            prop_assert!(!head.close);
            let len = crate::handler::declared_length(head.headers.as_ref()).unwrap();
            prop_assert_eq!(len, body.len() as u64);
            let mut actual = vec![0; len as usize];
            reader.read_exact(&mut actual).unwrap();
            prop_assert_eq!(actual, body);
            let HeadRead::Ok(next) = read_head(&mut reader).unwrap() else { panic!("valid GET") };
            prop_assert_eq!(next.path, "/next");
            prop_assert!(next.close);
        }

        #[test]
        fn chunked_heads_leave_chunk_framing_intact(data in "[a-z]{1,128}", capacity in 1usize..32) {
            let chunks = format!("{:x}\r\n{data}\r\n0\r\n\r\n", data.len());
            let input = format!("POST / HTTP/1.1\r\nHost: example.org\r\nTransfer-Encoding: chunked\r\n\r\n{chunks}");
            let mut reader = BufReader::with_capacity(capacity, input.as_bytes());
            let HeadRead::Ok(head) = read_head(&mut reader).unwrap() else { panic!("valid POST") };
            prop_assert_eq!(crate::handler::declared_length(head.headers.as_ref()), None);
            prop_assert_eq!(head.headers.as_ref().unwrap().get("transfer-encoding"), Some("chunked"));
            let mut rest = String::new();
            reader.read_to_string(&mut rest).unwrap();
            prop_assert_eq!(rest, chunks);
        }

        #[test]
        fn bounded_lines_consume_only_through_the_first_lf(
            data in prop::collection::vec(any::<u8>(), 0..256), limit in 1usize..256, capacity in 1usize..64,
        ) {
            let mut reader = BufReader::with_capacity(capacity, data.as_slice());
            let end = data.iter().position(|&b| b == b'\n').map_or(data.len(), |i| i + 1).min(limit);
            prop_assert_eq!(read_line(&mut reader, limit).unwrap(), &data[..end]);
            let mut rest = vec![];
            reader.read_to_end(&mut rest).unwrap();
            prop_assert_eq!(rest, &data[end..]);
        }
    }

    #[test]
    fn the_whole_head_has_a_byte_limit() {
        let line = format!("X-Field: {}\r\n", "a".repeat(32_000));
        let read = |count| {
            let head = format!("GET / HTTP/1.1\r\n{}\r\n", line.repeat(count));
            read_head(&mut head.as_bytes()).unwrap()
        };
        assert!(matches!(read(4), HeadRead::Ok(_)));
        assert!(matches!(read(5), HeadRead::Error(ProtocolError { status: 431, .. })));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_fin_is_visible_behind_pipelined_bytes() {
        use std::os::fd::AsRawFd;
        for buffered in [true, false] {
            let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let mut conn = TcpConn::new(listener.accept().unwrap().0, Box::new(|_| {})).unwrap();
            client.write_all(b"{}\r\n").unwrap();
            if buffered {
                assert_eq!(conn.read_body(2).unwrap(), b"{}");
                assert!(!conn.reader.fill_buf().unwrap().is_empty());
            }
            assert!(!conn.client_gone());
            client.shutdown(Shutdown::Write).unwrap();
            let mut poll = libc::pollfd { fd: conn.stream.as_raw_fd(), events: libc::POLLRDHUP, revents: 0 };
            // SAFETY: poll has one initialized entry for a live socket.
            assert_eq!(unsafe { libc::poll(&mut poll, 1, 2000) }, 1);
            assert!(conn.client_gone(), "buffered={buffered}");
            assert_eq!(conn.read_body(if buffered { 2 } else { 4 }).unwrap().last(), Some(&b'\n'));
        }
    }

    #[test]
    fn response_writes_do_not_wait_for_a_delayed_ack() {
        let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let conn = TcpConn::new(listener.accept().unwrap().0, Box::new(|_| {})).unwrap();
        assert!(conn.stream.nodelay().unwrap());
    }

    // The kv-pool dashboard polls at 1 Hz: a successful poll writes no access line.
    #[test]
    fn successful_kv_pool_polls_write_no_access_line() {
        let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let lines = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let sink = lines.clone();
        let mut conn =
            TcpConn::new(listener.accept().unwrap().0, Box::new(move |l| sink.lock().unwrap().push(l.into()))).unwrap();
        let parts = |path: &str| (Some("GET".to_string()), Some(path.to_string()), Some("HTTP/1.1".to_string()));
        conn.log_parts = parts("/v1/crucible/kv-pool");
        conn.send_response(200);
        assert!(lines.lock().unwrap().is_empty());
        conn.log_parts = parts("/v1/crucible/kv-pool?x=1");
        conn.send_response(200);
        assert!(lines.lock().unwrap().is_empty());
        // A refused poll still logs, under <other>.
        conn.log_parts = parts("/v1/crucible/kv-pool");
        conn.send_response(401);
        assert_eq!(lines.lock().unwrap().len(), 1);
        assert!(lines.lock().unwrap()[0].contains("\"GET <other> HTTP/1.1\" 401"));
        conn.log_parts = parts("/health");
        conn.send_response(200);
        assert_eq!(lines.lock().unwrap().len(), 2);
    }

    fn head(bytes: &[u8]) -> HeadRead {
        read_head(&mut std::io::Cursor::new(bytes.to_vec())).unwrap()
    }

    #[test]
    fn header_rules_follow_the_email_parser() {
        let h = parse_header_lines(&[
            b"Host: a\r\n".to_vec(),
            b"X:  b \r\n".to_vec(),
            b" c\r\n".to_vec(),
            b"\r\n".to_vec(),
        ]);
        assert_eq!(h.items, vec![("Host".into(), "a".into()), ("X".into(), "b \r\n c".into())]);
        let h = parse_header_lines(&[b"Host : a\r\n".to_vec(), b"X: b\r\n".to_vec(), b"\r\n".to_vec()]);
        assert!(h.items.is_empty(), "a name with a space ends the headers");
    }

    #[test]
    fn request_line_errors_match_python() {
        assert!(matches!(head(b"GET / HTTP/2.0\r\n\r\n"), HeadRead::Error(ProtocolError { status: 505, .. })));
        assert!(matches!(head(b"GET / HTTP/x\r\n\r\n"), HeadRead::Error(ProtocolError { status: 400, .. })));
        assert!(matches!(head(b"POST /\r\n"), HeadRead::Error(ProtocolError { status: 400, .. })));
        assert!(matches!(head(b"\r\n"), HeadRead::Blank));
        assert!(matches!(head(b""), HeadRead::Closed));
        let many = [b"GET / HTTP/1.1\r\n".to_vec(), b"A: b\r\n".repeat(100), b"\r\n".to_vec()].concat();
        assert!(matches!(head(&many), HeadRead::Error(ProtocolError { status: 431, .. })));
        let ok = [b"GET / HTTP/1.1\r\n".to_vec(), b"A: b\r\n".repeat(99), b"\r\n".to_vec()].concat();
        assert!(matches!(head(&ok), HeadRead::Ok(_)));
    }

    #[test]
    fn content_type_rules() {
        let h = Headers::new(vec![("Content-Type".into(), "Application/JSON; charset=utf-8".into())]);
        assert_eq!(h.content_type(), "application/json");
        let h = Headers::new(vec![("Content-Type".into(), "json".into())]);
        assert_eq!(h.content_type(), "text/plain");
    }

    #[test]
    fn drain_body_restores_previous_socket_read_timeout() {
        let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let mut conn = TcpConn::new(listener.accept().unwrap().0, Box::new(|_| {})).unwrap();
        let expected = Duration::from_secs(30);
        assert_eq!(conn.stream.read_timeout().unwrap(), Some(expected));
        client.write_all(b"abcd").unwrap();
        conn.drain_body(4, Duration::from_millis(50));
        assert_eq!(conn.stream.read_timeout().unwrap(), Some(expected));
    }
}
