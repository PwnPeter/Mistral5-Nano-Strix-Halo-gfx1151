// The two names that kv_spill_storage.h uses. The request fails on macOS, as on any file system but btrfs.
#pragma once
#include <sys/ioctl.h>
struct btrfs_ioctl_fs_info_args { unsigned long long num_devices; unsigned char fsid[16]; };
#define BTRFS_IOC_FS_INFO _IOR(0x94, 31, struct btrfs_ioctl_fs_info_args)
