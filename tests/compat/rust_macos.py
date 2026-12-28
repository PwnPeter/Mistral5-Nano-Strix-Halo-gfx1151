#!/usr/bin/env python3
"""rust_macos.py CRUCIBLE_ROOT OUTPUT_ROOT

Copy the Rust workspace for a test build on macOS. The server is for Linux only, so the copy gets the few libc names
that macOS does not have. The other folders are links. A replacement that no longer matches is an error.

Four tests of upstream are not in the copy: the two of NEEDS_RECORDING, and the two unit tests with the prefix LINUX.
"""
import pathlib
import re
import sys

NAMES = r"O_PATH|SOCK_CLOEXEC|SOCK_NONBLOCK|gettid|posix_fadvise|POSIX_FADV_DONTNEED|getrandom|pipe2"
MACOS = """//! Linux names for the macOS test build (tests/compat/rust_macos.py).
#![allow(non_upper_case_globals)]
use libc::{c_int, c_uint, c_void, size_t, ssize_t};

pub const O_PATH: c_int = 0;
pub const SOCK_CLOEXEC: c_int = 0;
pub const SOCK_NONBLOCK: c_int = 0;
pub const POSIX_FADV_DONTNEED: c_int = 4;

pub unsafe fn posix_fadvise(_fd: c_int, _offset: i64, _len: i64, _advice: c_int) -> c_int {
    0
}

pub unsafe fn getrandom(buf: *mut c_void, len: size_t, _flags: c_uint) -> ssize_t {
    let len = len.min(256);
    if libc::getentropy(buf, len) == 0 { len as ssize_t } else { -1 }
}

pub unsafe fn gettid() -> c_int {
    libc::getpid()
}

pub unsafe fn pipe2(fds: *mut c_int, _flags: c_int) -> c_int {
    let error = libc::pipe(fds);
    for i in 0..2 * usize::from(error == 0) {
        libc::fcntl(*fds.add(i), libc::F_SETFD, libc::FD_CLOEXEC);
    }
    error
}

/// An accepted socket starts in blocking mode on Linux. macOS copies the mode of the listener.
pub fn accept(listener: &std::net::TcpListener) -> std::io::Result<(std::net::TcpStream, std::net::SocketAddr)> {
    let (stream, peer) = listener.accept()?;
    stream.set_nonblocking(false)?;
    Ok((stream, peer))
}

/// Abstract sockets become files in the temporary folder.
pub trait SocketAddrExt: Sized {
    fn from_abstract_name<N: AsRef<[u8]>>(name: N) -> std::io::Result<Self>;
}

impl SocketAddrExt for std::os::unix::net::SocketAddr {
    fn from_abstract_name<N: AsRef<[u8]>>(name: N) -> std::io::Result<Self> {
        Self::from_pathname(std::env::temp_dir().join(String::from_utf8_lossy(name.as_ref()).as_ref()))
    }
}
"""
SERVER, TESTS = "rust/crucible-server/src/", "rust/crucible-server/tests/"
PROC = pathlib.Path(__file__).resolve().parent / "proc"  # The memory of the target machine: 124 GiB, 120 GiB free.
# Two unit tests need Linux itself: /proc/PID/stat, and a second loopback address (127.0.0.3).
LINUX = '#[cfg(target_os = "linux")]\n    #[test]\n    '
# These two files hold one test each. It compares this server with recordings of a Python server, about 40 MB that upstream
# does not publish.
NEEDS_RECORDING = [TESTS + "structured_parity.rs", "rust/crucible-chat/tests/parity.rs"]
EDITS = {  # file: [(old, new, count)]
    SERVER + "lib.rs": [("pub mod ablation;", "pub mod macos;\npub mod ablation;", 1)],
    SERVER + "cli/sd_notify.rs": [
        ("std::os::linux::net::SocketAddrExt", "crate::macos::SocketAddrExt", 2),
        ("#[test]\n    fn proc_state_reads_the_third_field", LINUX + "fn proc_state_reads_the_third_field", 1),
    ],
    SERVER + "cli/rocm_setup.rs": [("Some(st.f_bavail.saturating", "Some((st.f_bavail as u64).saturating", 1)],
    SERVER + "vision/pixel_files.rs": [("Some(stats.f_bavail.saturating", "Some((stats.f_bavail as u64).saturating", 1)],
    SERVER + "cli/zero_config/state_dir.rs": [
        ("fs_name(sfs.f_type)", "fs_name(sfs.f_type as i64)", 1),
        ("dev, sfs.f_type)", "dev as libc::dev_t, sfs.f_type as i64)", 1),
    ],
    SERVER + "cli/zero_config/tests.rs": [("259", "25", 6)],  # The major number has 8 bits on macOS.
    # macOS has only 127.0.0.1 on its loopback device.
    SERVER + "handler/tests/pd.rs": [("127.0.0.2,127.0.0.4", "127.0.0.1,127.0.0.4", 2)],
    SERVER + "sched/batch_backend.rs": [("127.0.0.2,127.0.0.4", "127.0.0.1,127.0.0.4", 2)],
    SERVER + "sched/pd.rs": [
        ("libc::sockaddr_in {\n            sin_family", "libc::sockaddr_in {\n            sin_len: 0,\n            sin_family", 1),
        ("test ! -e /proc/self/fd/", "test ! -e /dev/fd/", 1),
        ("test -S /proc/self/fd/", "test -S /dev/fd/", 1),
        ("#[test]\n    fn producer_accepts_documented_loopback_source", LINUX + "fn producer_accepts_documented_loopback_source", 1),
        # Linux delivers a loopback packet before shutdown returns. macOS does it a little later, on another thread.
        ("self.client.shutdown(std::net::Shutdown::Both)?;", "self.client.shutdown(std::net::Shutdown::Both)?;\n"
         "                    std::thread::sleep(std::time::Duration::from_millis(200));", 1),
    ],
}


def convert(name, text):
    for old, new, count in EDITS.get(name, []):
        if text.count(old) != count:
            sys.exit(f"{name}: {old!r} occurs {text.count(old)} times, not {count}")
        text = text.replace(old, new)
    if name.startswith(SERVER):
        text = re.sub(rf"\blibc::({NAMES})\b", r"crate::macos::\1", text)
        text = re.sub(r"\b(listener|socket|server)\.accept\(\)", r"crate::macos::accept(&\1)", text)
        text = re.sub(r'(Path::new|read_to_string)\("/proc(/meminfo)?"\)', rf'\1("{PROC}\2")', text)
    if name.startswith(TESTS):
        text = re.sub(rf"\blibc::({NAMES})\b", r"crucible_server::macos::\1", text)
    return text


def main(root, out):
    root, out = pathlib.Path(root).resolve(), pathlib.Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for entry in root.iterdir():
        link = out / entry.name
        if entry.name != "rust" and not link.is_symlink():
            link.symlink_to(entry)
    wanted = {SERVER + "macos.rs": MACOS.encode()}
    for path in (root / "rust").rglob("*"):
        if path.is_file() and "target" not in path.relative_to(root).parts:
            name, data = str(path.relative_to(root)), path.read_bytes()
            wanted[name] = convert(name, data.decode()).encode() if path.suffix == ".rs" else data
    if missing := {*EDITS, *NEEDS_RECORDING} - wanted.keys():
        sys.exit(f"missing: {sorted(missing)}")
    for name in NEEDS_RECORDING:
        del wanted[name]
    for path in (out / "rust").rglob("*"):
        if path.is_file() and str(path.relative_to(out)) not in wanted:
            path.unlink()
    for name, data in wanted.items():  # an unchanged file keeps its time, so cargo does not build it again
        path = out / name
        if not path.is_file() or path.read_bytes() != data:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


if __name__ == "__main__":
    main(*sys.argv[1:])
