// The grammar helper process sets a parent-death signal. macOS has none, and the tests stop their helpers.
#pragma once
#define PR_SET_PDEATHSIG 1
#define PR_SET_DUMPABLE 4
inline int prctl(int, ...) { return 0; }
