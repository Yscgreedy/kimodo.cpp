#include "diffusion.hpp"
#include "test_check.hpp"
#include <cmath>

int main() {
    auto schedule = kimodo::detail::make_cosine_schedule(1000, 100);
    KIMODO_CHECK(schedule && schedule->use_timesteps.front() == 0 && schedule->use_timesteps.back() == 999);
    float text[]{3.f, 5.f}, constraint[]{2.f, 9.f}, uncond[]{1.f, 1.f}, result[2]{};
    KIMODO_CHECK(kimodo::detail::separated_cfg(text, constraint, uncond, 2.f, .5f, result, 2));
    KIMODO_CHECK(result[0] == 5.5f && result[1] == 13.f);
    float x[]{.4f}, pred[]{.1f}, next[1]{};
    KIMODO_CHECK(kimodo::detail::ddim_step(*schedule, 1, x, pred, next, 1));
    KIMODO_CHECK(std::isfinite(next[0]));
}
