# tsplash-sys

The C interface of [tsplash](https://github.com/pycxxx/tsplash), for Rust. It is described in `include/tsplash.h`.

The crate builds tsplash from source, which needs Xcode's command line tools. Programs that contain it can run on macOS
14 or later. Models need macOS 26.4 and a GPU with Metal 4, which `tsplash_supported` tells. For other targets than
Apple silicon Macs the crate is empty.
