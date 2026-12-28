// SPDX-License-Identifier: Apache-2.0
// Forced include (-include) of the test builds: the Linux names that the engine uses and macOS does not have.
// The engine sources stay as they are. Empty on Linux.
#pragma once
#if defined(__APPLE__) && defined(__cplusplus)
#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

extern "C" char** environ;

// Linux file flags. O_PATH descriptors become read-only ones, and O_DIRECT has no effect.
#define O_PATH O_RDONLY
#define O_DIRECT 0
#define O_TMPFILE 0  // Only the PPL gate needs it, and it only compiles here.
#define SOCK_CLOEXEC 0
#define st_atim st_atimespec
#define st_mtim st_mtimespec
#define st_ctim st_ctimespec
inline int pipe2(int* fds, int flags) {
  if (pipe(fds)) return -1;
  for (int i = 0; i < 2 && (flags & O_CLOEXEC); ++i) fcntl(fds[i], F_SETFD, FD_CLOEXEC);
  return 0;
}

// Linux gives a process descriptor. The callers accept a failure.
#define SYS_pidfd_open 0

// The grammar helper starts from a sealed memory file as /proc/self/fd/3. Here it starts from the built program.
#define MFD_CLOEXEC 1
#define MFD_ALLOW_SEALING 2
#define F_ADD_SEALS F_GETFD
#define F_SEAL_SHRINK 0
#define F_SEAL_GROW 0
#define F_SEAL_WRITE 0
#define F_SEAL_SEAL 0
inline int memfd_create(const char*, unsigned) {
  char name[] = "/tmp/crucible-test-XXXXXX";
  const int fd = mkstemp(name);
  if (fd >= 0) unlink(name);
  return fd;
}
inline int posix_spawn_file_actions_addclosefrom_np(posix_spawn_file_actions_t*, int) { return 0; }
#ifdef COMPAT_HELPER
inline int CompatSpawn(pid_t* pid, const char* path, const posix_spawn_file_actions_t* actions,
                       const posix_spawnattr_t* attr, char* const* argv, char* const* envp) {
  return posix_spawn(pid, std::strcmp(path, "/proc/self/fd/3") ? path : COMPAT_HELPER, actions, attr, argv, envp);
}
#define posix_spawn CompatSpawn
#endif

// The entries of /dev/fd are not links.
namespace std::filesystem {
inline path CompatReadLink(const path& p, std::error_code& ec) {
  char name[1024];
  if (fcntl(std::atoi(p.filename().c_str()), F_GETPATH, name)) { ec.assign(errno, std::generic_category()); return {}; }
  return name;
}
}  // namespace std::filesystem
#define read_symlink CompatReadLink

// The memory of the target machine, as in the Rust sources (rust_macos.py).
#ifdef COMPAT_MEMINFO
#include <fstream>
namespace std {
struct CompatIfstream : ifstream {
  using ifstream::ifstream;
  explicit CompatIfstream(const char* path) : ifstream(std::strcmp(path, "/proc/meminfo") ? path : COMPAT_MEMINFO) {}
};
}  // namespace std
#define ifstream CompatIfstream
#endif

#ifndef _SC_AVPHYS_PAGES
#define _SC_AVPHYS_PAGES _SC_PHYS_PAGES
#endif
constexpr int POSIX_FADV_RANDOM = 1, POSIX_FADV_SEQUENTIAL = 2, POSIX_FADV_WILLNEED = 3, POSIX_FADV_DONTNEED = 4;
inline int posix_fadvise(int, off_t, off_t, int) { return 0; }

// uint64_t is `unsigned long` on Linux x86-64, the same type as size_t. It is not on macOS.
namespace std {
constexpr unsigned long min(unsigned long long a, unsigned long b) { return a < b ? (unsigned long)(a) : b; }
constexpr unsigned long min(unsigned long a, unsigned long long b) { return b < a ? (unsigned long)(b) : a; }
constexpr unsigned long max(unsigned long long a, unsigned long b) { return a < b ? b : (unsigned long)(a); }
constexpr unsigned long max(unsigned long a, unsigned long long b) { return a < b ? (unsigned long)(b) : a; }
}  // namespace std
#endif
