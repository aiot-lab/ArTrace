#pragma once
#include <indicators/progress_bar.hpp>
#include <indicators/cursor_control.hpp>
#include <spdlog/spdlog.h>
#include <string>

class ProgressManager{
public:
    ProgressManager(const std::string &task_name, size_t total_steps)
        : task_name_(task_name),
          total_steps_(total_steps),
          bar_(indicators::option::BarWidth{50},
               indicators::option::Start{"["},
               indicators::option::End{"]"},
               indicators::option::PrefixText{task_name + ": "},
               indicators::option::ShowElapsedTime{false},
               indicators::option::ShowRemainingTime{false},
               indicators::option::MaxProgress{total_steps})
    {
        spdlog::info("Starting task: {}, total steps: {}", task_name_, total_steps_);
    }

    void update(size_t step_increment = 1, const std::string &message = "")
    {
        current_step_ += step_increment;
        bar_.set_progress(current_step_);
        if (!message.empty()) {
            bar_.set_option(indicators::option::PrefixText{task_name_ + ": " + message});
        }
    }

    void complete()
    {
        bar_.set_progress(total_steps_);
        spdlog::info("Completed task: {}", task_name_);
    }
private:
    std::string task_name_;
    size_t total_steps_;
    size_t current_step_ = 0;
    indicators::ProgressBar bar_;
};