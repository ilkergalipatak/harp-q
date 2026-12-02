#pragma once
#include <string_view>

namespace granite_gap {
constexpr int layer(std::string_view arm) {
    return arm=="intact" ? -1 : arm=="early" ? 0 : arm=="late" ? 23 : -2;
}
constexpr bool refine(int target, int layer_id, int pos) {
    return layer_id!=target || pos<17 || pos>18;
}
}
