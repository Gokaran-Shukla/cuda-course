/* ---------------- CUDA Mastery test harness ---------------- */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
static int cm_pass_, cm_fail_;
#define CM_REPORT_(ok, expr, fmt, ...) do { if (ok) { cm_pass_++; printf("\n@@CM:PASS@@%s\n", expr); } \
    else { cm_fail_++; printf("\n@@CM:FAIL@@%s@@" fmt "\n", expr, __VA_ARGS__); } fflush(stdout); } while (0)
#define CHECK(c) CM_REPORT_((c), #c, "%s", "condition is false")
#define CHECK_INT(a, b) do { long long a_ = (long long)(a), b_ = (long long)(b); \
    CM_REPORT_(a_ == b_, #a " == " #b, "got %lld, expected %lld", a_, b_); } while (0)
#define CHECK_DBL(a, b, tol) do { double a_ = (double)(a), b_ = (double)(b); \
    CM_REPORT_(fabs(a_ - b_) <= (tol), #a " == " #b, "got %.10g, expected %.10g", a_, b_); } while (0)
#define CHECK_CUDA(call) do { cudaError_t e_ = (call); \
    CM_REPORT_(e_ == cudaSuccess, #call, "CUDA error: %s", cudaGetErrorString(e_)); } while (0)
#define CM_DONE() (printf("\n@@CM:END@@%d/%d\n", cm_pass_, cm_pass_ + cm_fail_), cm_fail_ != 0)
/* ---------------- end of harness ---------------- */
