#include "../Scenes/Math/Beavers/BeaverTNF3DScene.h"
#include "../Scenes/Common/ThreeDimensionScene.h"
#include "../Scenes/Common/CompositeScene.h"
#include "../Core/State/StateTester.h"
#include "../Core/Smoketest.h"
#include <memory>
#include <string>

static void add_grid_lines(ThreeDimensionScene& ts, const std::vector<std::vector<double>> cuts, const std::vector<std::vector<double>> skip, int color, float opacity) {
    auto contains = [](const std::vector<double>& v, double x) {
        for (double y : v) if (y == x) return true;
        return false;
    };
    for (int axis = 0; axis < 3; axis++) {
        const int a1 = (axis + 1) % 3, a2 = (axis + 2) % 3;
        for (double c1 : cuts[a1]) for (double c2 : cuts[a2]) {
            if (contains(skip[a1], c1) && contains(skip[a2], c2)) continue;
            double s[3], e[3];
            s[axis] = 0; e[axis] = 1;
            s[a1] = e[a1] = c1;
            s[a2] = e[a2] = c2;
            ts.add_line(Line(vec3(s[0], s[1], s[2]), vec3(e[0], e[1], e[2]), color, opacity, false));
        }
    }
}

void render_video() {
    struct Target { std::string x, y, z, q1, qi, qj, qk; };
    const Target alternative = {"0.938773719835", "0.316870220152", "0.991666579364",
                                "0.252669356126", "0.568644342848", "-0.74655452518", "-0.235495538714"};
    const Target holes = {"0.46874844990786019", "0.2938005940420319", "0.75381024320993628",
                          "-0.295876521928", "0.632884003983", "-0.325099928934", "-0.637357793928"};
    const Target landing = {"0.49860385442080329", "0.55011790095910618", "0.82290701268908195",
                            "0.513073161894", "-0.485792735077", "-0.505950774775", "-0.494747574623"};

    const Target& target = holes;
    const std::string& x = target.x;
    const std::string& y = target.y;
    const std::string& z = target.z;
    const std::string& q1 = target.q1;
    const std::string& qi = target.qi;
    const std::string& qj = target.qj;
    const std::string& qk = target.qk;

    CompositeScene cs;
    auto bs = std::make_shared<BeaverTNF3DScene>();
    auto ts = std::make_shared<ThreeDimensionScene>();
    cs.add_scene(bs, "bs");
    cs.add_scene(ts, "ts");

    cs.manager.set({
        {"target_x", x},
        {"target_y", y},
        {"target_z", z},
        {"base_q1", "0"},
        {"base_qi", "1"},
        {"base_qj", "0"},
        {"base_qk", "0"},
        // the camera orientation: base_q* rolled by <roll> radians about the view axis
        {"roll", "0"},
        {"q1", "<base_q1> <roll> 2 / cos * <base_qk> <roll> 2 / sin * -"},
        {"qi", "<base_qi> <roll> 2 / cos * <base_qj> <roll> 2 / sin * +"},
        {"qj", "<base_qj> <roll> 2 / cos * <base_qi> <roll> 2 / sin * -"},
        {"qk", "<base_qk> <roll> 2 / cos * <base_q1> <roll> 2 / sin * +"},
        {"camera_distance_exp", ".5"},
        {"camera_distance", "<camera_distance_exp> exp"},
        {"fov", ".5"},
    });
    bs->manager.set({
        {"target_x", "[target_x]"},
        {"target_y", "[target_y]"},
        {"target_z", "[target_z]"},
        {"q1", "[q1]"},
        {"qi", "[qi]"},
        {"qj", "[qj]"},
        {"qk", "[qk]"},
        {"camera_distance", "[camera_distance]"},
        {"fov", "[fov]"},
        {"max_steps", "100"},
        {"max_tnf_depth", "28"},
    });
    ts->manager.set({
        {"x", "[target_x]"},
        {"y", "[target_y]"},
        {"z", "[target_z]"},
        {"q1", "[q1]"},
        {"qi", "[qi] -1 *"},
        {"qj", "[qj] -1 *"},
        {"qk", "[qk] -1 *"},
        {"d", "[camera_distance]"},
        {"fov", "[fov]"},
    });

    // root cube wireframe
    add_grid_lines(*ts, {{0, 1}, {0, 1}, {0, 1}}, {{}, {}, {}}, 0xffffffff, 1);

    stage_macroblock(SilenceBlock(4));
    cs.manager.transition(MICRO, {{"base_q1", "-.5"}, {"base_qi", "{t} cos"}, {"base_qj", "{t} sin"}});
    cs.render_microblock();

    // depth 1 wireframe
    add_grid_lines(*ts, {{0, .5, 1}, {0, .5, 1}, {0, 1. / 3, 2. / 3, 1}}, {{0, 1}, {0, 1}, {0, 1}}, 0xff888888, 1);

    stage_macroblock(SilenceBlock(1));
    cs.manager.transition(MICRO, {{"base_q1", q1}, {"base_qi", qi}, {"base_qj", qj}, {"base_qk", qk}});
    cs.render_microblock();

    cs.fade_subscene(MICRO, "ts", 0);
    stage_macroblock(SilenceBlock(.3));
    cs.render_microblock();
    cs.remove_subscene("ts");

    stage_macroblock(SilenceBlock(14));
    cs.manager.transition(MACRO, "camera_distance_exp", "-26");
    cs.manager.transition(MICRO, "roll", "6.283185307179586");
    cs.render_microblock();
}
