#pragma once

#include <string>

void initialize_timeline_plan(const std::string& path, bool record);
int begin_macroblock_plan_entry(const std::string& blurb);
void record_planned_microblock();
void finalize_timeline_plan();
