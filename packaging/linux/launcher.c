/* Native Linux ELF launcher cho ChessVision (biên dịch qua Meson/GCC). */
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef CHESSVISION_PROJECT_DIR
#define CHESSVISION_PROJECT_DIR "."
#endif

static void resolve_project_root(char *buf, size_t size) {
    /* Nếu binary đặt ngay tại thư mục gốc dự án (cạnh chessvision/app.py), ưu tiên thư mục chứa binary */
    ssize_t len = readlink("/proc/self/exe", buf, size - 1);
    if (len > 0) {
        buf[len] = '\0';
        char *slash = strrchr(buf, '/');
        if (slash != NULL) {
            *slash = '\0';
            char probe[PATH_MAX + 64];
            snprintf(probe, sizeof(probe), "%s/chessvision/app.py", buf);
            if (access(probe, R_OK) == 0) {
                return;
            }
            /* Trường hợp chạy từ thư mục con build/ChessVision */
            snprintf(probe, sizeof(probe), "%s/../chessvision/app.py", buf);
            if (access(probe, R_OK) == 0) {
                char *parent_slash = strrchr(buf, '/');
                if (parent_slash != NULL) {
                    *parent_slash = '\0';
                    return;
                }
            }
        }
    }
    snprintf(buf, size, "%s", CHESSVISION_PROJECT_DIR);
}

int main(int argc, char **argv) {
    char root_dir[PATH_MAX];
    resolve_project_root(root_dir, sizeof(root_dir));

    if (chdir(root_dir) != 0) {
        fprintf(stderr, "ChessVision: không thể chuyển tới thư mục %s: %s\n", root_dir, strerror(errno));
        return 1;
    }

    /* Đảm bảo OpenCV hiển thị ổn định trên Linux Wayland / Hyprland */
    if (getenv("QT_QPA_PLATFORM") == NULL) {
        setenv("QT_QPA_PLATFORM", "xcb", 1);
    }

    char python_bin[PATH_MAX + 64];
    snprintf(python_bin, sizeof(python_bin), "%s/.venv/bin/python", root_dir);
    if (access(python_bin, X_OK) != 0) {
        snprintf(python_bin, sizeof(python_bin), "python3");
    }

    /* Ghép mảng tham số: python -m chessvision.app [tham số người dùng truyền thêm...] */
    char **exec_argv = calloc((size_t)argc + 4, sizeof(char *));
    if (exec_argv == NULL) {
        perror("calloc");
        return 1;
    }
    exec_argv[0] = python_bin;
    exec_argv[1] = "-m";
    exec_argv[2] = "chessvision.app";
    for (int i = 1; i < argc; ++i) {
        exec_argv[i + 2] = argv[i];
    }
    exec_argv[argc + 2] = NULL;

    execvp(python_bin, exec_argv);
    fprintf(stderr, "ChessVision: không thể khởi chạy %s: %s\n", python_bin, strerror(errno));
    free(exec_argv);
    return 1;
}
