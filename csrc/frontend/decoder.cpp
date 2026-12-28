// Direct BGR decoding into pinned host storage. No image data is retained.
#include <cstddef>
#include <cstdio>
#include <setjmp.h>
#include <algorithm>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <jpeglib.h>
#include "resize.h"
#include <atomic>
#ifndef JCS_EXTENSIONS
#error "SpanSfM requires libjpeg-turbo with BGR support"
#endif
struct Error {
    jpeg_error_mgr base;
    jmp_buf jb;
};
static void fail(j_common_ptr c) { longjmp(reinterpret_cast<Error *>(c->err)->jb, 1); }
static bool decode(Byte *data, size_t len, Byte *dest, int width, int height, JSAMPROW *rows) {
    jpeg_decompress_struct c{};
    Error err;
    c.err = jpeg_std_error(&err.base);
    err.base.error_exit = fail;
    if (setjmp(err.jb)) {
        jpeg_destroy_decompress(&c);
        return false;
    }
    jpeg_create_decompress(&c);
    jpeg_mem_src(&c, data, len);
    if (jpeg_read_header(&c, TRUE) != JPEG_HEADER_OK || c.image_width != (unsigned)width ||
        c.image_height != (unsigned)height || c.num_components != 3 ||
        (c.jpeg_color_space != JCS_YCbCr && c.jpeg_color_space != JCS_RGB))
        fail((j_common_ptr)&c);
    c.out_color_space = JCS_EXT_BGR;
    c.dct_method = JDCT_ISLOW;
    jpeg_start_decompress(&c);
    for (int y = 0; y < height; y++)
        rows[y] = dest + (size_t)y * width * 3;
    while (c.output_scanline < c.output_height) {
        if (!jpeg_read_scanlines(&c, rows + c.output_scanline, c.output_height - c.output_scanline))
            fail((j_common_ptr)&c);
    }
    jpeg_finish_decompress(&c);
    jpeg_destroy_decompress(&c);
    return !err.base.num_warnings;
}
static size_t read_file(const char *path, std::vector<Byte> &data) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 0;
    struct stat st{};
    if (fstat(fd, &st) || st.st_size <= 0 || st.st_size > 128 * 1024 * 1024) {
        close(fd);
        return 0;
    }
    size_t len = st.st_size;
    if (data.size() < len + 64)
        data.resize(len + 64);
    size_t n = 0;
    while (n < len) {
        auto rc = read(fd, data.data() + n, len - n);
        if (rc <= 0)
            break;
        n += rc;
    }
    close(fd);
    return n == len ? n : 0;
}

extern "C" int stream(const char **p, int n, int w, int h, int workers, Byte *dest, int ow, int oh,
                      Byte *small, int batch, void (*signal)(int)) {
    int error = 0;
    std::vector<std::atomic_int> jobs((n + batch - 1) / batch);
    for (int i = 0; i < int(jobs.size()); i++)
        jobs[i] = std::min(batch, n - i * batch);
#pragma omp parallel num_threads(workers) reduction(max : error)
    {
        std::vector<Byte> data(1280 * 1024);
        std::vector<JSAMPROW> rows(h);
#pragma omp for schedule(dynamic)
        for (int i = 0; i < n; i++) {
            size_t len = read_file(p[i], data);
            auto dst = dest + (size_t)i * w * h * 3;
            if (!len || !decode(data.data(), len, dst, w, h, rows.data())) {
                error = std::max(error, i + 1);
                std::fill_n(dst, size_t(w) * h * 3, 0);
                std::fill_n(small + size_t(i) * ow * oh, size_t(ow) * oh, 0);
            } else {
                gray_area(dst, w, h, ow, oh, small + size_t(i) * ow * oh);
            }
            if (--jobs[i / batch] == 0)
                signal(i / batch);
        }
    }
    return error;
}
