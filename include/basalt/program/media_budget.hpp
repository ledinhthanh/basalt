// The RAM the engine keeps the encoded images in, so a request that carries an image again needs no file copy:
// the host writes a manifest of handles instead of the embeddings. 0 = off, 256 = the default (about a dozen images).
//
// The value is a CLI word (--media-cache-mib N), set by the argument parser and read by the serve layer. It lives in
// its own header so that changing it does not rebuild every translation unit that includes the options.
#pragma once

namespace basalt::program {

/// --media-cache-mib N: the RAM for the encoded images, in MiB (0 = off). The default is 256.
inline int& media_cache_mib() {
    static int value = 256;
    return value;
}

}  // namespace basalt::program
