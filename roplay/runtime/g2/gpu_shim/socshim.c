/* Make NVIDIA EGL accept the Thor iGPU when the display engine is disabled in the DT:
   RM reports gpuFlags SOC_TYPE=IGPU (2); EGL only builds its device list for DISPLAY_AND_IGPU (3). */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
typedef struct { uint32_t hClient, hObject, cmd, flags; uint64_t params; uint32_t size, status; } nvos54_t;
static int (*real_ioctl)(int, unsigned long, void *);
int ioctl(int fd, unsigned long req, ...) {
    va_list ap; va_start(ap, req); void *arg = va_arg(ap, void *); va_end(ap);
    if (!real_ioctl) real_ioctl = (int (*)(int, unsigned long, void *))dlsym(RTLD_NEXT, "ioctl");
    int r = real_ioctl(fd, req, arg);
    if (r == 0 && req == 0xc020462aUL && arg) {
        nvos54_t *p = (nvos54_t *)arg;
        if (p->cmd == 0x205 && p->status == 0 && p->params && p->size >= 8) {
            uint32_t *f = (uint32_t *)(uintptr_t)p->params;
            if ((f[1] & 0x20) && ((f[1] >> 7) & 3) == 2) f[1] |= (3u << 7);
        }
    }
    return r;
}
