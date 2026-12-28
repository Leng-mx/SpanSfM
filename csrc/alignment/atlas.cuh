// A100 permits at most 65000 rows in each pitched 2D texture. Split an
// existing RGB-derived atlas between complete frame rows. No repacking,
// rescaling or new image buffers. Pitches are a multiple of 128 bytes.
struct Atlas {
    cudaTextureObject_t first, second;
    int cut;
    __device__ cudaTextureObject_t get(int i) const { return i < cut ? first : second; }
    __device__ int row(int i) const { return (i < cut ? i : i - cut) / cols; }

    cudaError_t create(cudaResourceDesc r, const cudaTextureDesc &desc, int h) {
        first = second = 0;
        auto &p = r.res.pitch2D;
        int rows = int(p.height) / h;
        int begin = (65000 / h) & ~3; // align the second base address to 512 bytes
        if (rows * h <= 65000)
            begin = rows;
        if (!begin || (rows - begin) * h > 65000)
            return cudaErrorInvalidValue;
        cut = begin * cols;
        p.height = size_t(begin) * h;
        auto err = cudaCreateTextureObject(&first, &r, &desc, nullptr);
        if (err != cudaSuccess || rows == begin)
            return err;
        p.devPtr = static_cast<unsigned char *>(p.devPtr) + p.pitchInBytes * p.height;
        p.height = size_t(rows - begin) * h;
        err = cudaCreateTextureObject(&second, &r, &desc, nullptr);
        if (err != cudaSuccess)
            cudaDestroyTextureObject(first);
        return err;
    }
    cudaError_t release() const {
        auto err = cudaDestroyTextureObject(first);
        if (second) {
            auto err2 = cudaDestroyTextureObject(second);
            if (err == cudaSuccess)
                err = err2;
        }
        return err;
    }
};
